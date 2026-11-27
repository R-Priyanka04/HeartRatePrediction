import sys
import numpy as np
import pandas as pd
from pathlib import Path

sys.path.insert(0, str(Path.cwd()))

from src.experimental_rppg import estimate_experimental, analyze_spectrum
from research_rppg.experiments.pos_rppg import extract_pos_signal

files = sorted(Path(".").glob("validation_rgb_live_roi*.csv"))

rows = []

for file in files:
    df = pd.read_csv(file)

    fps = 1.0 / df["time_seconds"].diff().median()
    reference = float(df["reference_bpm"].dropna().iloc[0])

    rgb = {
        "red": df["red"].to_numpy(),
        "green": df["green"].to_numpy(),
        "blue": df["blue"].to_numpy()
    }

    result = estimate_experimental(
        green=rgb["green"],
        rgb=rgb,
        fps=fps
    )

    pos_signal = extract_pos_signal(rgb, fps)
    pos_candidates = analyze_spectrum(pos_signal, fps) if pos_signal is not None else []

    methods = {
        "Green": result["green_candidates"],
        "CHROM": result["chrom_candidates"],
        "POS": pos_candidates
    }

    print("\n" + "=" * 65)
    print(file.name, "| Reference:", reference, "BPM")

    for method, candidates in methods.items():
        if not candidates:
            print(f"{method}: No valid candidates")
            continue

        top = candidates[0]
        error = abs(top["bpm"] - reference)

        print(
            f"{method:6s} | "
            f"Top BPM: {top['bpm']:.2f} | "
            f"Absolute error: {error:.2f} BPM | "
            f"Top 5: {[round(x['bpm'], 1) for x in candidates]}"
        )

        rows.append({
            "recording": file.name,
            "reference_bpm": reference,
            "method": method,
            "estimated_bpm": top["bpm"],
            "absolute_error_bpm": error,
            "within_2_bpm": error <= 2
        })

if rows:
    summary = pd.DataFrame(rows)

    print("\n\n" + "=" * 65)
    print("INITIAL FULL-RECORDING COMPARISON")
    print("=" * 65)

    report = summary.groupby("method").agg(
        recordings=("absolute_error_bpm", "count"),
        MAE=("absolute_error_bpm", "mean"),
        RMSE=("absolute_error_bpm", lambda x: np.sqrt(np.mean(x**2))),
        within_2_BPM=("within_2_bpm", "sum")
    )

    print(report.round(2))

    output = Path("research_rppg/results/initial_comparison.csv")
    summary.to_csv(output, index=False)
    print("\nSaved results to:", output)
else:
    print("No valid results generated.")
