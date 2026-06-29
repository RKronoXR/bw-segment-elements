from pathlib import Path
import cv2
from ultralytics import YOLO


MODEL_PATH = "runs/segment/runs/segment/outputs/training_round3/yolo11m_1024_b16_lightaug_e500/weights/best.pt"
SOURCE_DIR = Path("data/yolo/images/test")
OUT_DIR = Path("runs/segment/outputs/predict_contours_clean/yolo11m_1024_b16_test")
OUT_DIR.mkdir(parents=True, exist_ok=True)

CONF = 0.40
IMG_SIZE = 1024
SHOW_TEXT = False
THICKNESS = 2

CLASS_COLORS = {
    "Caries": (0, 0, 255),
    "Dental Pulp": (255, 128, 0),
    "Enamel": (0, 255, 0),
    "Dentine": (255, 0, 255),
    "Horizontal Bone Loss": (128, 64, 0),
    "Alveolar Bone Level": (255, 255, 0),
    "Filling-Normal Margin": (255, 0, 255),
    "Overhanging Normal Margin": (0, 255, 255),
    "Root Canal Filling": (0, 215, 255),
    "Pulp Stone": (128, 0, 128),
    "other": (200, 200, 200),
}


def main():
    model = YOLO(MODEL_PATH)

    results = model.predict(
        source=str(SOURCE_DIR),
        imgsz=IMG_SIZE,
        conf=CONF,
        device=0,
        save=False,
        verbose=True,
    )

    names = model.names

    for result in results:
        image = cv2.imread(result.path, cv2.IMREAD_COLOR)
        if image is None:
            continue

        if result.masks is not None:
            for mask_xy, cls_id, conf in zip(
                result.masks.xy,
                result.boxes.cls.cpu().numpy(),
                result.boxes.conf.cpu().numpy(),
            ):
                class_name = names[int(cls_id)]
                color = CLASS_COLORS.get(class_name, (0, 255, 0))

                pts = mask_xy.astype("int32")
                cv2.polylines(image, [pts], isClosed=True, color=color, thickness=THICKNESS)

                if SHOW_TEXT:
                    x, y = pts[0]
                    label = f"{class_name} {conf:.2f}"
                    cv2.putText(
                        image,
                        label,
                        (int(x), int(y)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.45,
                        color,
                        1,
                        cv2.LINE_AA,
                    )

        out_path = OUT_DIR / Path(result.path).name
        cv2.imwrite(str(out_path), image)

    print(f"Saved clean contour predictions to: {OUT_DIR}")


if __name__ == "__main__":
    main()
