from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any


REQUIRED_COLUMNS = {
    "bitewing",
    "region",
    "label",
    "proximal_side",
    "x1",
    "y1",
    "x2",
    "y2",
}


def bbox_to_polygon(x1: float, y1: float, x2: float, y2: float) -> list[list[float]]:
    """Convert a bounding box into a rectangular polygon."""
    return [
        [float(x1), float(y1)],
        [float(x2), float(y1)],
        [float(x2), float(y2)],
        [float(x1), float(y2)],
    ]


def validate_columns(fieldnames: list[str] | None, input_csv: Path) -> None:
    """Validate that the CSV contains all required columns."""
    if fieldnames is None:
        raise ValueError(f"CSV has no header: {input_csv}")

    missing = REQUIRED_COLUMNS - set(fieldnames)
    if missing:
        raise ValueError(f"Missing columns in {input_csv}: {sorted(missing)}")


def row_to_annotation(row: dict[str, Any]) -> dict[str, Any]:
    """Convert one proximal-side CSV row into one polygon annotation."""
    return {
        "bitewing": row["bitewing"],
        "element": "proximal_side",
        "polygon": bbox_to_polygon(
            float(row["x1"]),
            float(row["y1"]),
            float(row["x2"]),
            float(row["y2"]),
        ),
        "source_format": "bbox",
        "metadata": {
            "region": row["region"],
            "label": row["label"],
            "proximal_side": row["proximal_side"],
        },
    }


def convert_csv(input_csv: Path, output_jsonl: Path) -> int:
    """Convert proximal-side bounding boxes into JSONL polygon annotations."""
    output_jsonl.parent.mkdir(parents=True, exist_ok=True)

    count = 0
    with input_csv.open("r", encoding="utf-8", newline="") as src:
        reader = csv.DictReader(src)
        validate_columns(reader.fieldnames, input_csv)

        with output_jsonl.open("w", encoding="utf-8") as dst:
            for row in reader:
                annotation = row_to_annotation(row)
                dst.write(json.dumps(annotation, ensure_ascii=False) + "\n")
                count += 1

    return count


def main() -> None:
    input_dir = Path("data/external/proximal_sides")
    output_dir = Path("data/processed/proximal_sides")

    conversions = {
        "Proximal_Sides_25.csv": "proximal_sides_25.jsonl",
        "Proximal_Sides_100.csv": "proximal_sides_100.jsonl",
    }

    for input_name, output_name in conversions.items():
        input_csv = input_dir / input_name
        output_jsonl = output_dir / output_name
        count = convert_csv(input_csv, output_jsonl)
        print(f"Created: {output_jsonl} ({count} annotations)")


if __name__ == "__main__":
    main()
