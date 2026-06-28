from ultralytics import YOLO


def main():
    model = YOLO("yolo11n-seg.pt")

    model.train(
        data="data/yolo/data.yaml",
        task="segment",
        imgsz=640,
        epochs=1,
        batch=2,
        device=0,
        workers=0,
        project="outputs/training",
        name="smoke_yolo11n_seg",
        pretrained=True,
        plots=True,
    )


if __name__ == "__main__":
    main()
