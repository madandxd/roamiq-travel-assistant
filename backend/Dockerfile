FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/models/huggingface \
    SENTENCE_TRANSFORMERS_HOME=/models/sentence-transformers \
    TOKENIZERS_PARALLELISM=false

# OpenMP runtime is required by CPU-based PyTorch / FAISS wheels.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements-docker.txt .

# Install CPU-only PyTorch first, then the rest of the application stack.
# Keeping PyTorch out of requirements-docker.txt prevents pip from replacing
# the CPU wheel with a CUDA-enabled build from the default package index.
RUN python -m pip install --upgrade pip \
    && python -m pip install --no-cache-dir \
       --index-url https://download.pytorch.org/whl/cpu \
       --extra-index-url https://pypi.org/simple \
       torch \
    && python -m pip install --no-cache-dir -r requirements-docker.txt

# .dockerignore excludes local secrets and Python cache files.
COPY . .

EXPOSE 8000

CMD ["uvicorn", "api:app", "--host", "0.0.0.0", "--port", "8000"]
