# Dockerfile for Hugging Face Spaces
# HF Spaces requires port 7860
 
FROM python:3.10-slim
 
# Create a non-root user (required by Hugging Face)
RUN useradd -m -u 1000 user
USER user
ENV PATH="/home/user/.local/bin:$PATH"
 
WORKDIR /app
 
# Install dependencies first (cached layer)
COPY --chown=user requirements.txt requirements.txt
RUN pip install --no-cache-dir --upgrade -r requirements.txt
 
# Copy all project files
COPY --chown=user . /app
 
# HF Spaces MUST run on port 7860
CMD ["uvicorn", "server:app", "--host", "0.0.0.0", "--port", "7860"]
 