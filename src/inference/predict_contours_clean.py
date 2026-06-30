import argparse
from pathlib import Path

import cv2
from ultralytics import YOLO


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
    "proximal_side": (255, 255, 255),
}


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", required=True)
    parser.add_argument("--source", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--imgsz", type=int, default=1280)
    parser.add_argument("--conf", type=float, default=0.40)
    parser.add_argument("--device", default="0")
    parser.add_argument("--show_text", action="store_true")
    parser.add_argument("--only_class", default=None)
    parser.add_argument("--thickness", type=int, default=2)
    return parser.parse_args()


def main():
    args = parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    model = YOLO(args.weights)

    results = model.predict(
        source=args.source,
        imgsz=args.imgsz,
        conf=args.conf,
        device=args.device,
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
                if args.only_class is not None and class_name != args.only_class:
                    continue
                color = CLASS_COLORS.get(class_name, (0, 255, 0))

                pts = mask_xy.astype("int32")
                cv2.polylines(image, [pts], isClosed=True, color=color, thickness=args.thickness)

                if args.show_text:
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

        out_path = out_dir / Path(result.path).name
        cv2.imwrite(str(out_path), image)

    print(f"Saved clean contour predictions to: {out_dir}")


if __name__ == "__main__":
    main()
