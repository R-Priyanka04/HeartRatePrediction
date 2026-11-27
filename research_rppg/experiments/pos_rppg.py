import numpy as np


def extract_pos_signal(rgb, fps, window_seconds=1.6, overlap=0.5):
    """
    Extract an experimental POS rPPG signal from RGB traces.

    Returns an unfiltered reconstructed pulse signal.
    """

    if fps <= 0 or not 0 <= overlap < 1:
        return None

    try:
        red = np.asarray(rgb["red"], dtype=np.float64)
        green = np.asarray(rgb["green"], dtype=np.float64)
        blue = np.asarray(rgb["blue"], dtype=np.float64)
    except (KeyError, TypeError):
        return None

    if not (len(red) == len(green) == len(blue)):
        return None

    if len(red) < 120:
        return None

    if not all(np.all(np.isfinite(x)) for x in (red, green, blue)):
        return None

    window = int(round(window_seconds * fps))
    step = max(1, int(round(window * (1 - overlap))))

    if window < 2 or len(red) < window:
        return None

    output = np.zeros(len(red), dtype=np.float64)
    weights = np.zeros(len(red), dtype=np.float64)

    # Hann weighting reduces discontinuities between adjacent windows.
    taper = np.hanning(window)

    for start in range(0, len(red) - window + 1, step):
        end = start + window

        channels = np.column_stack((
            red[start:end],
            green[start:end],
            blue[start:end]
        ))

        means = np.mean(channels, axis=0)

        if np.any(means <= 1e-8):
            continue

        normalized = channels / means - 1.0

        r = normalized[:, 0]
        g = normalized[:, 1]
        b = normalized[:, 2]

        s1 = g - b
        s2 = -2.0 * r + g + b

        std2 = np.std(s2)

        if std2 < 1e-8:
            continue

        alpha = np.std(s1) / std2
        pulse = s1 + alpha * s2

        output[start:end] += pulse * taper
        weights[start:end] += taper

    valid = weights > 1e-8

    if np.count_nonzero(valid) < 120:
        return None

    reconstructed = np.zeros_like(output)
    reconstructed[valid] = output[valid] / weights[valid]

    # Fill uncovered boundary samples using nearest valid samples.
    first = np.flatnonzero(valid)[0]
    last = np.flatnonzero(valid)[-1]

    reconstructed[:first] = reconstructed[first]
    reconstructed[last + 1:] = reconstructed[last]

    if np.std(reconstructed) < 1e-8:
        return None

    return reconstructed
