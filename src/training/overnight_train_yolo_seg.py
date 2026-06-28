from ultralytics import YOLO


EXPERIMENTS = [
    {
        "weights": "yolo11n-seg.pt",
        "name": "yolo11n_seg_1024_b4_e500",
        "imgsz": 1024,
        "batch": 4,
        "epochs": 500,
    },
    {
        "weights": "yolo11s-seg.pt",
        "name": "yolo11s_seg_1024_b4_e500",
        "imgsz": 1024,
        "batch": 4,
        "epochs": 500,
    },
]


def run_experiment(exp):
    model = YOLO(exp["weights"])

    model.train(
        data="data/yolo/data.yaml",
        task="segment",
        imgsz=exp["imgsz"],
        epochs=exp["epochs"],
        batch=exp["batch"],
        device=0,
        workers=2,
        project="outputs/training",
        name=exp["name"],
        patience=25,
        pretrained=True,
        plots=True,
        save=True,
        save_period=10,
        val=True,
    )


def main():
    for exp in EXPERIMENTS:
        print("=" * 80)
        print(f"Starting experiment: {exp['name']}")
        print("=" * 80)
        run_experiment(exp)


if __name__ == "__main__":
    main()
