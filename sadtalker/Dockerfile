FROM pytorch/pytorch:2.1.0-cuda12.1-cudnn8-runtime

ENV DEBIAN_FRONTEND=noninteractive
ENV TZ=Europe/Bucharest

RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg git wget libgl1-mesa-glx libglib2.0-0 && \
    rm -rf /var/lib/apt/lists/*

RUN git clone --depth 1 https://github.com/OpenTalker/SadTalker.git /opt/sadtalker
WORKDIR /opt/sadtalker
RUN pip install --no-cache-dir -r requirements.txt && \
    pip install --no-cache-dir fastapi uvicorn python-multipart

RUN bash scripts/download_models.sh

# Pre-download face detection model to avoid first-run delay
RUN python -c "import face_alignment; fa = face_alignment.FaceAlignment(face_alignment.LandmarksType.TWO_D, device='cpu')" 2>/dev/null || true

COPY api.py /opt/sadtalker/api.py
EXPOSE 7860
CMD ["uvicorn", "api:app", "--host", "0.0.0.0", "--port", "7860"]
