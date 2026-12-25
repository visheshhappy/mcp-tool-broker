# One image for the MCP servers, the catalogue loader and the chat API.
# docker-compose.yml gives each its command and settings.
FROM python:3.12-slim
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY config config
COPY scripts scripts
COPY src src
RUN useradd --system --uid 10001 app
USER app
WORKDIR /app/src
CMD ["uvicorn", "mcp_broker.api:app", "--host", "0.0.0.0", "--port", "8100"]
