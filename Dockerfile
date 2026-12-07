# VoiceDesk agent worker. At the repo root because LiveKit Cloud (`lk agent deploy`) builds ./Dockerfile.
FROM python:3.12-slim
WORKDIR /app
COPY agent/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY graph/ graph/
COPY agent/ agent/
# Bake the Silero VAD, turn detector and RAG models (dense, BM25, reranker) into the image.
RUN python -m agent.main download-files && python -c "from graph.rag import _m; [_m(k) for k in ('dense', 'sparse', 'rerank')]"
CMD ["python", "-m", "agent.main", "start"]
