# CPU image: VAD, ASR, TTS and the web client run here; the vision-language model
# is any OpenAI-compatible server (see docker-compose.yml). Not tested on the
# author's machine (no Docker available there).
FROM python:3.11-slim
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt && pip install --no-cache-dir --no-deps silero-vad
COPY voxsight voxsight
COPY web web
RUN mkdir models && cp "$(python -c 'import silero_vad,os;print(os.path.join(os.path.dirname(silero_vad.__file__),"data","silero_vad.onnx"))')" models/
RUN python - <<'PY'
from huggingface_hub import snapshot_download
for r in ("csukuangfj/sherpa-onnx-moonshine-base-en-int8", "csukuangfj/vits-piper-en_US-amy-low"):
    snapshot_download(r, ignore_patterns=["test_wavs/*"])
PY
ENV VOX_HOST=0.0.0.0 VOX_LLM_BACKEND=openai VOX_OPENAI_URL=http://vlm:8080/v1
EXPOSE 8000
CMD ["python", "-m", "voxsight.server"]
