FROM python:3.11-slim

# 安装 RDKit 所需的系统图形库
RUN apt-get update && apt-get install -y \
    libxrender1 \
    libxext6 \
    libx11-6 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

EXPOSE 8080
CMD gunicorn app:app --bind 0.0.0.0:$PORT --workers 1 --timeout 120
