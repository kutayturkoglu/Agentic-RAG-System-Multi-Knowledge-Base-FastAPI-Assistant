# ---- Base image ----
FROM python:3.11-slim

# ---- Working dir ----
WORKDIR /app

# ---- Install system dependencies ----
RUN apt-get update && apt-get install -y git && rm -rf /var/lib/apt/lists/*

# ---- Copy dependency list and install ----
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# ---- Copy project files ----
COPY . .

# ---- Set environment variables ----
ENV PYTHONUNBUFFERED=1
ENV PYTHONDONTWRITEBYTECODE=1

# ---- Expose both FastAPI and Gradio ports ----
EXPOSE 8000

# ---- Start both servers via main.py ----
CMD ["python", "main.py"]
