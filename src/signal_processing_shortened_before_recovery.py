
def resample_rppg_window(signal, timestamps, rgb_samples=None, max_gap_factor=2.5):
    """
    Resample ROI measurements onto a uniform time grid before spectral analysis.

    Returns:
        uniform_signal, uniform_rgb_samples, sampling_fps

    Returns (None, None, None) if the window is invalid.
    """

    if signal is None or timestamps is None:
        return None, None, None

    values = np.asarray(signal, dtype=np.float64)
    times = np.asarray(timestamps, dtype=np.float64)

    if len(values) != len(times) or len(values) < 120:
        return None, None, None

    if not np.all(np.isfinite(values)) or not np.all(np.isfinite(times)):
        return None, None, None

    # Sort samples by timestamp.
    order = np.argsort(times)
    times = times[order]
    values = values[order]

    # Remove duplicate timestamps.
    keep = np.concatenate(([True], np.diff(times) > 1e-6))

    times = times[keep]
    values = values[keep]

    if len(times) < 120:
        return None, None, None

    # Calculate time intervals.
    intervals = np.diff(times)
    positive = intervals[intervals > 0]

    if len(positive) < 10:
        return None, None, None

    # Median sampling interval.
    dt = float(np.median(positive))

    if not np.isfinite(dt) or dt <= 0:
        return None, None, None

    # Actual sampling frequency.
    fps = 1.0 / dt

    if not 5.0 <= fps <= 120.0:
        return None, None, None

    # Timestamp gap diagnostics.
    max_gap = float(np.max(positive))
    gap_ratio = max_gap / dt

    print(
        f"TIMESTAMP DEBUG | "
        f"Median interval={dt:.4f}s | "
        f"Max gap={max_gap:.4f}s | "
        f"Gap ratio={gap_ratio:.2f} | "
        f"Sampling FPS={fps:.2f}"
    )

    # Reject windows containing excessively large gaps.
    if gap_ratio > max_gap_factor:
        print("TIMESTAMP WINDOW REJECTED | Excessive gap")
        return None, None, None

    # Create uniform timestamp grid.
    uniform_times = np.arange(
        times[0],
        times[-1],
        dt,
        dtype=np.float64
    )

    if len(uniform_times) < 120:
        return None, None, None

    # Interpolate Green signal.
    uniform_signal = np.interp(
        uniform_times,
        times,
        values
    )

    # Interpolate RGB signals.
    uniform_rgb = None

    if rgb_samples is not None:

        if len(rgb_samples) != len(order):
            return None, None, None

        try:
            rgb = np.asarray(
                [
                    [
                        sample["red"],
                        sample["green"],
                        sample["blue"]
                    ]
                    for sample in rgb_samples
                ],
                dtype=np.float64
            )[order][keep]

            if not np.all(np.isfinite(rgb)):
                return None, None, None

            rgb_uniform = np.column_stack(
                [
                    np.interp(
                        uniform_times,
                        times,
                        rgb[:, channel]
                    )
                    for channel in range(3)
                ]
            )

            uniform_rgb = [
                {
                    "red": float(row[0]),
                    "green": float(row[1]),
                    "blue": float(row[2])
                }
                for row in rgb_uniform
            ]

        except (KeyError, TypeError, ValueError, IndexError):
            return None, None, None

    print(
        f"RESAMPLING SUCCESS | "
        f"Samples={len(uniform_signal)} | "
        f"FPS={fps:.2f}"
    )

    return uniform_signal, uniform_rgb, float(fps)




