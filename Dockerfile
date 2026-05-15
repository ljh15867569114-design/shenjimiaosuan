FROM python:3.11-slim

# System libs required by RDKit
RUN apt-get update && apt-get install -y --no-install-recommends \
    libxrender1 libxext6 libx11-6 libxkbcommon0 \
    libsm6 libice6 libgl1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install CPU-only PyTorch first (avoids pulling the GPU wheel via requirements.txt)
RUN pip install --no-cache-dir \
    torch==2.2.2 --index-url https://download.pytorch.org/whl/cpu

COPY requirements.txt .
# Exclude torch from requirements since it was already installed above
RUN grep -v '^torch' requirements.txt | pip install --no-cache-dir -r /dev/stdin

COPY . .

EXPOSE 8080
CMD gunicorn app:app --bind 0.0.0.0:${PORT:-8080} --workers 1 --timeout 180
