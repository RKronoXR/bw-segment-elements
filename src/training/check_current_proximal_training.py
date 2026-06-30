from pathlib import Path
import pandas as pd


ROOT = Path("runs/segment/outputs/training_proximal")


def main():
    runs = sorted([p for p in ROOT.glob("*proximal*") if p.is_dir()], key=lambda p: p.stat().st_mtime)

    if not runs:
        print("No proximal training runs found.")
        return

    current = runs[-1]
    results_csv = current / "results.csv"

    print(f"Current/latest run: {current}")

    if not results_csv.exists():
        print("results.csv not found yet.")
        return

    df = pd.read_csv(results_csv)
    df.columns = [c.strip() for c in df.columns]

    last = df.iloc[-1]
    print(f"Last recorded epoch row: {len(df)}")
    print(last.to_string())

    weights_dir = current / "weights"
    print(f"\nWeights:")
    print(f"best.pt exists: {(weights_dir / 'best.pt').exists()}")
    print(f"last.pt exists: {(weights_dir / 'last.pt').exists()}")


if __name__ == "__main__":
    main()
