FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

RUN pip install --upgrade pip && \
    pip install --index-url https://download.pytorch.org/whl/cpu torch torchvision && \
    pip install \
      "fastapi>=0.115.0,<1.0.0" \
      "uvicorn[standard]>=0.32.0,<1.0.0" \
      "python-multipart>=0.0.12" \
      "pydantic>=2.9.0,<3.0.0" \
      "pydantic-settings>=2.6.0,<3.0.0" \
      "numpy>=1.26.0,<3.0.0" \
      "pillow>=10.4.0" \
      "open-clip-torch>=2.26.0" \
      "faiss-cpu>=1.9.0" \
      "requests>=2.32.0"

COPY app ./app
COPY vercel_build.py ./vercel_build.py

RUN python vercel_build.py

EXPOSE 8080
CMD ["sh", "-c", "exec uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8080}"]
