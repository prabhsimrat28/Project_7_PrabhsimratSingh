# Render Free Tier optimized Dockerfile for Incedo Enterprise Assistant
FROM python:3.12-slim

# Prevent Python from writing .pyc files and ensure logs flush immediately to Render
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

# Install minimal system dependencies needed for wheels / healthchecks
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Install Python dependencies first to leverage Docker layer caching
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application source
COPY app.py .
COPY src/ ./src/

# Expose default Streamlit port (Render overrides via $PORT at runtime)
EXPOSE 8501

# Render injects $PORT dynamically; bind to 0.0.0.0 so Render's proxy can reach Streamlit
CMD ["sh", "-c", "streamlit run app.py --server.port=${PORT:-8501} --server.address=0.0.0.0 --server.headless=true --browser.gatherUsageStats=false"]
