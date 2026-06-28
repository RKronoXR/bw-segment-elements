from ultralytics import YOLO


COMMON = dict(
    data="data/yolo/data.yaml",
    task="segment",
    epochs=500,
    device=0,
    workers=2,
    project="outputs/training",
    patience=25,
    pretrained=True,
    plots=True,
    save=True,
    save_period=10,
    val=True,
    verbose=True,
)

EXPERIMENTS = [
    dict(
        weights="yolo11n-seg.pt",
        name="yolo11n_1024_b4_defaultaug_e500",
        imgsz=1024,
        batch=4,
        mosaic=1.0,
        mixup=0.0,
        copy_paste=0.0,
        degrees=0.0,
        translate=0.10,
        scale=0.50,
        fliplr=0.5,
        hsv_h=0.0,
        hsv_s=0.10,
        hsv_v=0.20,
    ),
    dict(
        weights="yolo11s-seg.pt",
        name="yolo11s_1024_b4_defaultaug_e500",
        imgsz=1024,
        batch=4,
        mosaic=1.0,
        mixup=0.0,
        copy_paste=0.0,
        degrees=0.0,
        translate=0.10,
        scale=0.50,
        fliplr=0.5,
        hsv_h=0.0,
        hsv_s=0.10,
        hsv_v=0.20,
    ),
    dict(
        weights="yolo11n-seg.pt",
        name="yolo11n_1280_b2_lightaug_e500",
        imgsz=1280,
        batch=2,
        mosaic=0.5,
        mixup=0.0,
        copy_paste=0.0,
        degrees=2.0,
        translate=0.05,
        scale=0.25,
        fliplr=0.5,
        hsv_h=0.0,
        hsv_s=0.05,
        hsv_v=0.15,
    ),
    dict(
        weights="yolo11s-seg.pt",
        name="yolo11s_1280_b2_lightaug_e500",
        imgsz=1280,
        batch=2,
        mosaic=0.5,
        mixup=0.0,
        copy_paste=0.0,
        degrees=2.0,
        translate=0.05,
        scale=0.25,
        fliplr=0.5,
        hsv_h=0.0,
        hsv_s=0.05,
        hsv_v=0.15,
    ),
]


def run_experiment(exp):
    weights = exp.pop("weights")
    model = YOLO(weights)
    model.train(**COMMON, **exp)


def main():
    for exp in EXPERIMENTS:
        exp = exp.copy()
        print("=" * 80)
        print(f"Starting experiment: {exp['name']}")
        print("=" * 80)
        run_experiment(exp)


if __name__ == "__main__":
    main()
