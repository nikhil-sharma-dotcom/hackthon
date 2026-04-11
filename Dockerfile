FROM python:3.11-slim

WORKDIR /app

# Install dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy all source files
COPY . .

# Expose port for HF Spaces
EXPOSE 7860

# Environment variables (overridden at runtime)
ENV API_BASE_URL=""
ENV MODEL_NAME=""
ENV HF_TOKEN=""

# Run FastAPI server (required for OpenEnv HTTP checks)
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "7860"]
