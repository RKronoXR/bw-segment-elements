import argparse
import random
from pathlib import Path

import cv2
import numpy as np


def draw_label(image_path, label_path, output_path):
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
            coords = list(map(float, parts[1:]))
            points = []

            for x, y in zip(coords[0::2], coords[1::2]):
                points.append([int(x * w), int(y * h)])

            pts = np.array(points, dtype=np.int32)
            cv2.polylines(image, [pts], isClosed=True, color=(0, 255, 0), thickness=2)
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
    args = parser.parse_args()

    image_dir = Path(f"data/yolo/images/{args.split}")
    label_dir = Path(f"data/yolo/labels/{args.split}")
    output_dir = Path(f"outputs/label_checks/{args.split}")

    images = sorted(list(image_dir.glob("*")))
    selected = random.sample(images, min(args.n, len(images)))

    for image_path in selected:
        label_path = label_dir / f"{image_path.stem}.txt"
        output_path = output_dir / f"{image_path.stem}_check.png"
        draw_label(image_path, label_path, output_path)

    print(f"Saved {len(selected)} visual checks to {output_dir}")


if __name__ == "__main__":
    main()
