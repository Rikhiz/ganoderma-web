from ultralytics import YOLO

model = YOLO("model/best.pt")

result = model.predict(
    source="input",
    save=True
)