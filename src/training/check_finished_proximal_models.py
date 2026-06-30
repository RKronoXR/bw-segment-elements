from pathlib import Path
import pandas as pd


ROOT_CANDIDATES = [
    Path("runs/segment/runs/segment/outputs/training_proximal"),
    Path("runs/segment/outputs/training_proximal"),
]

EXPECTED = [
    "yolo11m_1024_b16_lightaug_proximal_e500",
    "yolo11m_1280_b8_lightaug_proximal_e500",
    "yolo11s_1280_b16_lightaug_proximal_e500",
    "yolo11s_1536_b8_verylightaug_proximal_e500",
    "yolo11n_1536_b16_verylightaug_proximal_e500",
]


def find_existing_run(name: str) -> Path:
    for root in ROOT_CANDIDATES:
        run_dir = root / name
        if run_dir.exists():
            return run_dir
    return ROOT_CANDIDATES[0] / name


def summarize_run(run_dir: Path) -> dict:
    results_csv = run_dir / "results.csv"
    weights_best = run_dir / "weights" / "best.pt"

    if not results_csv.exists():
        return {
            "model": run_dir.name,
            "status": "not_started_or_no_results",
            "epochs_recorded": 0,
            "best_pt": str(weights_best),
            "best_pt_exists": weights_best.exists(),
        }

    df = pd.read_csv(results_csv)
    df.columns = [c.strip() for c in df.columns]

    return {
        "model": run_dir.name,
        "status": "finished_or_stopped" if weights_best.exists() else "running_or_incomplete",
        "epochs_recorded": len(df),
        "best_pt": str(weights_best),
        "best_pt_exists": weights_best.exists(),
    }


def main():
    rows = [summarize_run(find_existing_run(name)) for name in EXPECTED]
    df = pd.DataFrame(rows)
    finished = int(df["best_pt_exists"].sum())

    print(df.to_string(index=False))
    print(f"\nFinished models with best.pt: {finished}/{len(EXPECTED)}")


if __name__ == "__main__":
    main()
