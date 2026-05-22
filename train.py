from ultralytics import YOLO

model = YOLO("yolov8n.pt")   # nano model, fast

model.train(
    data="License Plate Recognition.v1i.yolov8/data.yaml",
    epochs=50,
    imgsz=640,
    batch=8
)