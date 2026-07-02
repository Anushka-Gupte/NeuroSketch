FROM python:3.10-slim

RUN useradd -m -u 1000 user
USER user
ENV PATH="/home/user/.local/bin:$PATH"

WORKDIR /app

COPY --chown=user requirements.txt requirements.txt

# Install CPU-only torch first, then the rest
RUN pip install --no-cache-dir torch==2.0.1+cpu torchvision==0.15.2+cpu --extra-index-url https://download.pytorch.org/whl/cpu

RUN pip install --no-cache-dir fastapi==0.100.0 uvicorn==0.23.0 pillow==10.0.0 python-multipart==0.0.6 numpy==1.24.0

COPY --chown=user . /app

CMD ["uvicorn", "server:app", "--host", "0.0.0.0", "--port", "7860"]
 