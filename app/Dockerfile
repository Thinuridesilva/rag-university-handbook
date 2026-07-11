# Use a slim Python base image to keep the final image smaller
FROM python:3.11-slim

WORKDIR /app

# Install system dependencies needed by some packages (e.g. for building wheels)
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Copy only requirements first - this lets Docker cache the pip install layer
# so it doesn't reinstall every dependency every time you change your code
COPY requirements.txt .
RUN pip install --no-cache-dir --default-timeout=120 --retries 5 -r requirements.txt

# Now copy the rest of the app
COPY . .

# The embedding model + vector DB build happens on first startup (see
# rag_pipeline.py) and gets cached in /app/data/chroma_db, which we mount
# as a volume in docker-compose so it persists across container restarts.

EXPOSE 8000

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
