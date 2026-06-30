from ultralytics import YOLO


def main():
    model = YOLO("yolo11m-seg.pt")

    model.train(
        data="data/yolo_with_proximal_sides/data.yaml",
        task="segment",
        imgsz=1024,
        epochs=1,
        batch=4,
        device=0,
        workers=2,
        project="runs/segment/outputs/training_proximal",
        name="smoke_yolo11m_1024_b4_proximal_corrected_e1",
        pretrained=True,
        plots=True,
        save=True,
        val=True,
        verbose=True,
    )


if __name__ == "__main__":
    main()
