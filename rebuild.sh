docker stop rag-container || true
docker rm rag-container || true

docker build -t rag-multiui .

docker run -d \
  --name rag-container \
  -p 8000:8000 \
  -p 7860:7860 \
  --env-file .env \
  -v $(pwd)/data:/app/data \
  rag-multiui