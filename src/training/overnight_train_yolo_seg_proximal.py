from ultralytics import YOLO


COMMON = dict(
    data="data/yolo_with_proximal_sides/data.yaml",
    task="segment",
    epochs=500,
    device=0,
    workers=2,
    project="runs/segment/outputs/training_proximal",
    patience=25,
    pretrained=True,
    plots=True,
    save=True,
    save_period=10,
    val=True,
    verbose=True,
)

EXPERIMENTS = [
    dict(weights="yolo11m-seg.pt", name="yolo11m_1024_b16_lightaug_proximal_e500", imgsz=1024, batch=16,
         mosaic=0.5, mixup=0.0, copy_paste=0.0, degrees=2.0, translate=0.05, scale=0.25,
         fliplr=0.5, hsv_h=0.0, hsv_s=0.05, hsv_v=0.15),

    dict(weights="yolo11m-seg.pt", name="yolo11m_1280_b8_lightaug_proximal_e500", imgsz=1280, batch=8,
         mosaic=0.5, mixup=0.0, copy_paste=0.0, degrees=2.0, translate=0.05, scale=0.25,
         fliplr=0.5, hsv_h=0.0, hsv_s=0.05, hsv_v=0.15),

    dict(weights="yolo11s-seg.pt", name="yolo11s_1280_b16_lightaug_proximal_e500", imgsz=1280, batch=16,
         mosaic=0.5, mixup=0.0, copy_paste=0.0, degrees=2.0, translate=0.05, scale=0.25,
         fliplr=0.5, hsv_h=0.0, hsv_s=0.05, hsv_v=0.15),

    dict(weights="yolo11s-seg.pt", name="yolo11s_1536_b8_verylightaug_proximal_e500", imgsz=1536, batch=8,
         mosaic=0.2, mixup=0.0, copy_paste=0.0, degrees=1.0, translate=0.03, scale=0.15,
         fliplr=0.5, hsv_h=0.0, hsv_s=0.03, hsv_v=0.10),

    dict(weights="yolo11n-seg.pt", name="yolo11n_1536_b16_verylightaug_proximal_e500", imgsz=1536, batch=16,
         mosaic=0.2, mixup=0.0, copy_paste=0.0, degrees=1.0, translate=0.03, scale=0.15,
         fliplr=0.5, hsv_h=0.0, hsv_s=0.03, hsv_v=0.10),
]


def main():
    for exp in EXPERIMENTS:
        exp = exp.copy()
        weights = exp.pop("weights")
        print("=" * 80, flush=True)
        print(f"Starting experiment: {exp['name']}", flush=True)
        print("=" * 80, flush=True)
        model = YOLO(weights)
        model.train(**COMMON, **exp)


if __name__ == "__main__":
    main()
