import argparse
import random
from pathlib import Path

import cv2
import numpy as np


def parse_bool(value: str) -> bool:
    return value.lower() in {"1", "true", "yes", "y"}


def label_contains_class(label_path: Path, class_id: int | None) -> bool:
    if class_id is None:
        return True

    if not label_path.exists():
        return False

    for line in label_path.read_text().strip().splitlines():
        parts = line.split()
        if parts and int(parts[0]) == class_id:
            return True

    return False


def draw_label(image_path, label_path, output_path, class_id_filter=None, draw_text=True):
    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Could not read image: {image_path}")

    h, w = image.shape[:2]

    if label_path.exists():
        for line in label_path.read_text().strip().splitlines():
            parts = line.split()
            if len(parts) < 7:
                continue

            class_id = int(parts[0])
            if class_id_filter is not None and class_id != class_id_filter:
                continue

            coords = list(map(float, parts[1:]))
            points = []

            for x, y in zip(coords[0::2], coords[1::2]):
                points.append([int(x * w), int(y * h)])

            pts = np.array(points, dtype=np.int32)
            cv2.polylines(image, [pts], isClosed=True, color=(0, 255, 0), thickness=2)

            if draw_text:
                cv2.putText(
                    image,
                    str(class_id),
                    tuple(pts[0]),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 0),
                    2,
                )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_path), image)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", default="train", choices=["train", "val", "test"])
    parser.add_argument("--n", type=int, default=5)
    parser.add_argument("--yolo_dir", default="data/yolo")
    parser.add_argument("--out_dir", default="outputs/label_checks")
    parser.add_argument("--class_id", type=int, default=None)
    parser.add_argument("--draw_text", default="true")
    args = parser.parse_args()

    yolo_dir = Path(args.yolo_dir)
    image_dir = yolo_dir / "images" / args.split
    label_dir = yolo_dir / "labels" / args.split
    output_dir = Path(args.out_dir) / args.split

    images = sorted(list(image_dir.glob("*")))
    images = [
        image_path
        for image_path in images
        if label_contains_class(label_dir / f"{image_path.stem}.txt", args.class_id)
    ]

    selected = random.sample(images, min(args.n, len(images)))

    for image_path in selected:
        label_path = label_dir / f"{image_path.stem}.txt"
        output_path = output_dir / f"{image_path.stem}_check.png"
        draw_label(
            image_path=image_path,
            label_path=label_path,
            output_path=output_path,
            class_id_filter=args.class_id,
            draw_text=parse_bool(args.draw_text),
        )

    print(f"Saved {len(selected)} visual checks to {output_dir}")


if __name__ == "__main__":
    main()
