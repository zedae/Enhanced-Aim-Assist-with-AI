#official Ultralytics YOLO image with PyTorch and CUDA (GPU) support
FROM ultralytics/ultralytics:latest
WORKDIR /usr/src/app


#COPY requirements.txt .
#RUN pip install --no-cache-dir -r requirements.txt


COPY . .
CMD ["yolo", "task=detect", "mode=train", "model=yolov8n.pt", "data=coco128.yaml", "epochs=100"]