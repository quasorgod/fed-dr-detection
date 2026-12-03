# RetinaNode screening app: trained global model on onnxruntime, CPU only, no PyTorch (~240 MB RAM).
FROM python:3.11-slim
RUN apt-get update && apt-get install -y --no-install-recommends libglib2.0-0 && rm -rf /var/lib/apt/lists/*
COPY requirements-deploy.txt /tmp/
RUN pip install --no-cache-dir -r /tmp/requirements-deploy.txt

RUN useradd -m -u 1000 user
USER user
WORKDIR /home/user/app
COPY --chown=user app/ app/
COPY --chown=user common/__init__.py common/preprocess.py common/
COPY --chown=user checkpoints/global_final.onnx checkpoints/global_final_fc.npy checkpoints/

ENV FEDDR_HOST=0.0.0.0 FEDDR_PORT=7860 FEDDR_DATA=/home/user/app_data \
    FEDDR_CHECKPOINT=checkpoints/global_final.onnx PYTHONUNBUFFERED=1
RUN mkdir -p /home/user/app_data
EXPOSE 7860
CMD ["python", "-m", "app.server"]
