import ast
import argparse
import random
import shutil
from pathlib import Path

import cv2
import pandas as pd


RARE_TO_OTHER = {
    "Crown",
    "Implant Supported Crown",
    "Post",
}

CLASSES = [
    "Caries",
    "Dental Pulp",
    "Enamel",
    "Dentine",
    "Horizontal Bone Loss",
    "Alveolar Bone Level",
    "Filling-Normal Margin",
    "Overhanging Normal Margin",
    "Root Canal Filling",
    "Pulp Stone",
    "other",
]

CLASS_TO_ID = {name: idx for idx, name in enumerate(CLASSES)}


def find_image(image_dir: Path, bitewing_id):
    candidates = [
        str(bitewing_id),
        str(bitewing_id).zfill(2),
        str(bitewing_id).zfill(3),
    ]
    exts = [".png", ".PNG", ".tif", ".tiff", ".TIF", ".TIFF", ".jpg", ".jpeg"]

    for stem in candidates:
        for ext in exts:
            path = image_dir / f"{stem}{ext}"
            if path.exists():
                return path

    raise FileNotFoundError(f"No image found for bitewing {bitewing_id} in {image_dir}")


def normalize_contour(contour, width, height):
    points = []
    for x, y in contour:
        x = max(0, min(float(x), width - 1))
        y = max(0, min(float(y), height - 1))
        points.extend([x / width, y / height])
    return points


def write_yolo_label(rows, image_path, label_path):
    image = cv2.imread(str(image_path), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise ValueError(f"Could not read image: {image_path}")

    height, width = image.shape[:2]
    lines = []

    for _, row in rows.iterrows():
        element = row["element"]
        element = "other" if element in RARE_TO_OTHER else element

        if element not in CLASS_TO_ID:
            print(f"Skipping unknown class: {element}")
            continue

        contour = ast.literal_eval(row["contour"])

        if len(contour) < 3:
            continue

        points = normalize_contour(contour, width, height)

        if len(points) < 6:
            continue

        class_id = CLASS_TO_ID[element]
        line = str(class_id) + " " + " ".join(f"{p:.6f}" for p in points)
        lines.append(line)

    label_path.parent.mkdir(parents=True, exist_ok=True)
    label_path.write_text("\n".join(lines))


def convert_group(csv_path, image_dir, out_dir, split_name, image_ids):
    df = pd.read_csv(csv_path)

    for bitewing_id in image_ids:
        image_path = find_image(image_dir, bitewing_id)
        rows = df[df["bitewing"] == bitewing_id]

        out_image = out_dir / "images" / split_name / image_path.name
        out_label = out_dir / "labels" / split_name / f"{image_path.stem}.txt"

        out_image.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(image_path, out_image)

        write_yolo_label(rows, image_path, out_label)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv100", required=True)
    parser.add_argument("--images100", required=True)
    parser.add_argument("--csv25", required=True)
    parser.add_argument("--images25", required=True)
    parser.add_argument("--out", default="data/yolo")
    parser.add_argument("--val_fraction", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    csv100 = Path(args.csv100)
    images100 = Path(args.images100)
    csv25 = Path(args.csv25)
    images25 = Path(args.images25)
    out_dir = Path(args.out)

    df100 = pd.read_csv(csv100)
    df25 = pd.read_csv(csv25)

    ids100 = sorted(df100["bitewing"].unique().tolist())
    ids25 = sorted(df25["bitewing"].unique().tolist())

    random.seed(args.seed)
    random.shuffle(ids100)

    n_val = max(1, int(len(ids100) * args.val_fraction))
    val_ids = sorted(ids100[:n_val])
    train_ids = sorted(ids100[n_val:])

    convert_group(csv100, images100, out_dir, "train", train_ids)
    convert_group(csv100, images100, out_dir, "val", val_ids)
    convert_group(csv25, images25, out_dir, "test", ids25)

    data_yaml = out_dir / "data.yaml"
    data_yaml.write_text(
        "path: data/yolo\n"
        "train: images/train\n"
        "val: images/val\n"
        "test: images/test\n\n"
        "names:\n"
        + "\n".join([f"  {i}: {name}" for i, name in enumerate(CLASSES)])
        + "\n"
    )

    print("Conversion complete")
    print(f"Train images: {len(train_ids)}")
    print(f"Val images: {len(val_ids)}")
    print(f"Test images: {len(ids25)}")
    print(f"Classes: {CLASSES}")


if __name__ == "__main__":
    main()
