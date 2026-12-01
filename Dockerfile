FROM python:3.11-slim

WORKDIR /app

RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu

COPY requirements.txt .
RUN pip install --no-cache-dir fastapi uvicorn python-multipart pydantic transformers

COPY models/ ./models/
COPY src/ ./src/
COPY app.py .
COPY index.html .

RUN python -c "from transformers import BertModel; BertModel.from_pretrained('bert-base-uncased')"

EXPOSE 8000

CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]