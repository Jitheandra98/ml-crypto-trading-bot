FROM python:3.11-slim
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY trading_bot trading_bot
COPY configs configs
# Mount a registry with an approved model:  docker run -p 8100:8100 -v $PWD/model_registry:/app/model_registry bot-model
ENV MODEL_REGISTRY=/app/model_registry
EXPOSE 8100
CMD ["uvicorn", "trading_bot.serve.api:app", "--host", "0.0.0.0", "--port", "8100"]
