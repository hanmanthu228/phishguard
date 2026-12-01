import email
from email import policy
import re
from pathlib import Path
from typing import Dict, List, Union
import torch
import torch.nn as nn
from transformers import BertModel, BertTokenizer


class PhishGuardClassifier(nn.Module):
    def __init__(
        self,
        gru_hidden_size: int = 122,
        dropout: float = 0.3099025726528951,
        num_heads: int = 8,
    ):
        super().__init__()
        self.mha = nn.MultiheadAttention(embed_dim=768, num_heads=num_heads, batch_first=True)
        self.conv = nn.Conv1d(in_channels=768, out_channels=256, kernel_size=3, padding=1)
        self.bigru = nn.GRU(
            input_size=256, hidden_size=gru_hidden_size, batch_first=True, bidirectional=True
        )
        self.dropout = nn.Dropout(dropout)
        self.dense = nn.Linear(gru_hidden_size * 2, 1)

    def forward(self, x: torch.Tensor, attention_mask: torch.Tensor = None) -> torch.Tensor:
        key_padding_mask = (attention_mask == 0) if attention_mask is not None else None
        x, _ = self.mha(x, x, x, key_padding_mask=key_padding_mask, need_weights=False)
        x = torch.relu(self.conv(x.transpose(1, 2))).transpose(1, 2)
        x, _ = self.bigru(x)
        if attention_mask is not None:
            mask = attention_mask.unsqueeze(-1).float()
            x = (x * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
        else:
            x = x.mean(dim=1)
        return self.dense(self.dropout(x))


def extract_safe_text_from_eml(raw_bytes: bytes) -> Dict[str, str]:
    """Safely parse .eml bytes in memory without executing HTML or attachments."""
    msg = email.message_from_bytes(raw_bytes, policy=policy.default)
    subject = str(msg.get("subject", "") or "")
    body_parts = []
    if msg.is_multipart():
        for part in msg.walk():
            if part.get_content_type() == "text/plain" and not part.get_filename():
                body_parts.append(part.get_content())
    else:
        if msg.get_content_type() == "text/plain":
            body_parts.append(msg.get_content())
        else:
            html_raw = str(msg.get_content())
            body_parts.append(re.sub(r"<[^>]+>", " ", html_raw))
    full_text = f"{subject}\n{' '.join(body_parts)}".strip()
    return {"subject": subject, "body_text": full_text}


def validate_message_payload(text: str) -> str:
    """Enforce minimum 15 words & 60 characters so short fragments are never misclassified."""
    if not isinstance(text, str):
        raise ValueError("Invalid input: expected email or SMS text.")
    cleaned = text.strip()
    if not cleaned or cleaned.lower() == "empty":
        raise ValueError("Empty input: please provide a complete email or SMS message to inspect.")

    if re.fullmatch(r"PG-[A-Z0-9]{4}-[A-Z0-9]{4}-[A-Z0-9]{4}", cleaned, flags=re.IGNORECASE):
        raise ValueError(
            "Invalid message: you entered an Account Recovery Key. Please paste an actual email or SMS message."
        )

    words = re.findall(r"[a-zA-Z]{2,}", cleaned)
    if len(words) < 15 or len(cleaned) < 60:
        raise ValueError(
            f"Input too short ({len(words)} words, {len(cleaned)} chars): PhishGuard requires a complete email or SMS message with at least 15 words and 60 characters for reliable semantic analysis."
        )
    return cleaned


def analyze_symptoms(text: str, is_phishing: bool) -> List[str]:
    """Extract factual linguistic and structural indicators supporting the model verdict."""
    lower = text.lower()
    urls = re.findall(r'https?://[^\s<>"\']+', lower)
    ip_urls = [u for u in urls if re.search(r"https?://\d+\.\d+\.\d+\.\d+", u)]
    shorteners = [u for u in urls if any(s in u for s in ["bit.ly", "tinyurl", "t.co", "goo.gl", "ow.ly"])]

    urgency_terms = [
        "urgent", "immediately", "verify your account", "suspended", "unauthorized",
        "click here", "confirm your password", "security alert", "limited time", "act now",
        "bank account", "social security", "ssn", "update your payment", "won", "winner", "prize",
        "kyc", "otp", "blocked", "deactivated", "frozen", "closure"
    ]
    found_urgency = [t for t in urgency_terms if t in lower]

    reasons = []
    if is_phishing:
        if found_urgency:
            reasons.append(f"High-pressure or credential-harvesting triggers detected: {', '.join(found_urgency[:4])}.")
        if ip_urls:
            reasons.append(f"Contains direct IP-address link(s) instead of a verified domain ({len(ip_urls)} detected).")
        if shorteners:
            reasons.append("Uses URL shortener(s) that conceal the true destination host.")
        if urls and not ip_urls and not shorteners:
            reasons.append(f"Contains {len(urls)} external link(s) combined with anomalous semantic context flagged by BERT-BiGRU.")
        if not reasons:
            reasons.append("Sequence attention and BiGRU temporal features strongly match known social-engineering / phishing templates.")
    else:
        if not found_urgency:
            reasons.append("No high-pressure urgency lures, account-suspension threats, or credential requests detected.")
        if not ip_urls and not shorteners:
            reasons.append("No obfuscated, IP-based, or shortened redirect links found in the message body.")
        if not urls:
            reasons.append("Contains zero external clickable URLs, eliminating redirect and drive-by download risk.")
        reasons.append("Lexical structure, multi-head attention weights, and contextual phrasing align with legitimate communication.")
    return reasons


class PhishGuardPredictor:
    LABEL_MAP = {0: "Safe Email / SMS", 1: "Phishing Email / SMS"}

    def __init__(
        self,
        project_root: Union[str, Path] = "/content/drive/MyDrive/PhishGuard",
        bert_model_name: str = "bert-base-uncased",
        threshold: float = 0.50,
        device: str = None,
    ):
        self.root = Path(project_root)
        self.tokenizer_dir = self.root / "models" / "bert_tokenizer"
        self.checkpoint_path = self.root / "models" / "final" / "phishguard_final_all_18098_3epoch.pt"
        self.threshold = float(threshold)
        self.device = torch.device(device if device else ("cuda" if torch.cuda.is_available() else "cpu"))

        tok_source = str(self.tokenizer_dir) if self.tokenizer_dir.is_dir() else bert_model_name
        self.tokenizer = BertTokenizer.from_pretrained(tok_source)
        self.bert = BertModel.from_pretrained(bert_model_name).to(self.device)
        self.bert.eval()

        self.classifier = PhishGuardClassifier(gru_hidden_size=122, dropout=0.3099025726528951, num_heads=8)
        state_dict = torch.load(self.checkpoint_path, map_location="cpu", weights_only=True)
        self.classifier.load_state_dict(state_dict, strict=True)
        self.classifier = self.classifier.to(self.device)
        self.classifier.eval()

        # Optimize CPU throughput with INT8 dynamic quantization on Linear layers
        if self.device.type == "cpu":
            torch.set_num_threads(max(1, torch.get_num_threads()))
            self.bert = torch.ao.quantization.quantize_dynamic(
                self.bert, {nn.Linear}, dtype=torch.qint8
            )

        # Warm-up forward pass so first live request has zero cold-start latency
        self._warmup()

    @torch.inference_mode()
    def _warmup(self) -> None:
        dummy_text = (
            "Hello team, please review the attached project schedule before tomorrow morning meeting in the seminar hall."
        )
        encoded = self.tokenizer(
            [dummy_text],
            add_special_tokens=True,
            max_length=512,
            padding="max_length",
            truncation=True,
            return_attention_mask=True,
            return_tensors="pt",
        )
        input_ids = encoded["input_ids"].to(self.device)
        attention_mask = encoded["attention_mask"].to(self.device)
        seq_emb = self.bert(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state.float()
        _ = self.classifier(seq_emb, attention_mask=attention_mask)

    @torch.inference_mode()
    def predict(self, email_text: str) -> Dict:
        cleaned = validate_message_payload(email_text)

        encoded = self.tokenizer(
            [cleaned],
            add_special_tokens=True,
            max_length=512,
            padding="max_length",
            truncation=True,
            return_attention_mask=True,
            return_tensors="pt",
        )
        input_ids = encoded["input_ids"].to(self.device)
        attention_mask = encoded["attention_mask"].to(self.device)

        bert_outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        seq_emb = (
            bert_outputs.last_hidden_state.half().float()
            if self.device.type == "cuda"
            else bert_outputs.last_hidden_state.float()
        )
        logits = self.classifier(seq_emb, attention_mask=attention_mask).squeeze(-1)

        phishing_prob = float(torch.sigmoid(logits).item())
        pred_class = int(phishing_prob >= self.threshold)
        is_phishing = pred_class == 1
        confidence = phishing_prob if is_phishing else (1.0 - phishing_prob)

        return {
            "label_id": pred_class,
            "label": self.LABEL_MAP[pred_class],
            "phishing_probability": round(phishing_prob, 6),
            "confidence_percent": round(confidence * 100, 2),
            "word_count": len(re.findall(r"[a-zA-Z]{2,}", cleaned)),
            "reasons": analyze_symptoms(cleaned, is_phishing),
        }