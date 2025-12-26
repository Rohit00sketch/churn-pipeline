# Base Image
FROM python:3.9-slim

# Working Directory
WORKDIR /app

# Copy requirements first (for caching)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy source code
COPY . .

# Default command: Run the batch inference
CMD ["python", "src/batch_inference.py"]