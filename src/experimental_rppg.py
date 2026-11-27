"""
Experimental rPPG estimator.
Separate from the live application.
"""

import numpy as np
from scipy.signal import butter, sosfiltfilt, detrend, welch, find_peaks


MIN_BPM = 45.0
MAX_BPM = 180.0


def prepare_signal(signal):
    signal = np.asarray(signal, dtype=np.float64)

    if len(signal) < 120 or not np.all(np.isfinite(signal)):
        return None

    signal = detrend(signal)

    std = np.std(signal)
    if std < 1e-8:
        return None

    return signal / std


def filter_signal(signal, fps):
    if fps is None or fps <= 0:
        return None

    low = MIN_BPM / 60.0
    high = MAX_BPM / 60.0

    if high >= fps / 2:
        return None

    try:
        sos = butter(
            3,
            [low, high],
            btype="bandpass",
            fs=fps,
            output="sos"
        )
        return sosfiltfilt(sos, signal)
    except Exception:
        return None


def analyze_spectrum(signal, fps):
    prepared = prepare_signal(signal)

    if prepared is None:
        return None

    filtered = filter_signal(prepared, fps)

    if filtered is None:
        return None

    # Use the entire available window rather than a fixed 256 samples.
    nperseg = len(filtered)

    frequencies, power = welch(
        filtered,
        fs=fps,
        window="hann",
        nperseg=nperseg,
        noverlap=nperseg // 2,
        nfft=max(8192, 2 ** int(np.ceil(np.log2(nperseg * 8)))),
        detrend=False,
        scaling="spectrum"
    )

    valid = (
        (frequencies >= MIN_BPM / 60.0) &
        (frequencies <= MAX_BPM / 60.0)
    )

    frequencies = frequencies[valid]
    power = power[valid]

    if len(power) < 3 or np.sum(power) <= 0:
        return None

    peaks, _ = find_peaks(power)

    if len(peaks) == 0:
        peaks = np.array([int(np.argmax(power))])

    ranked = peaks[np.argsort(power[peaks])[::-1]]

    results = []
    total_power = np.sum(power)

    for index in ranked[:5]:
        bpm = frequencies[index] * 60.0

        results.append({
            "bpm": float(bpm),
            "power": float(power[index]),
            "relative_power": float(power[index] / total_power)
        })

    return results


def estimate_experimental(green, rgb, fps):
    """
    Compare Green and CHROM candidates.
    Does not claim medical accuracy.
    """

    green_candidates = analyze_spectrum(green, fps)

    if green_candidates is None:
        return {
            "green_candidates": [],
            "chrom_candidates": [],
            "status": "insufficient_green_signal"
        }

    red = np.asarray(rgb["red"], dtype=np.float64)
    green_rgb = np.asarray(rgb["green"], dtype=np.float64)
    blue = np.asarray(rgb["blue"], dtype=np.float64)

    if not (len(red) == len(green_rgb) == len(blue)):
        return {
            "green_candidates": green_candidates,
            "chrom_candidates": [],
            "status": "rgb_length_mismatch"
        }

    means = [
        np.mean(red),
        np.mean(green_rgb),
        np.mean(blue)
    ]

    if min(means) <= 1e-8:
        return {
            "green_candidates": green_candidates,
            "chrom_candidates": [],
            "status": "invalid_rgb_signal"
        }

    r = red / means[0] - 1
    g = green_rgb / means[1] - 1
    b = blue / means[2] - 1

    x = 3 * r - 2 * g
    y = 1.5 * r + g - 1.5 * b

    x_filtered = filter_signal(detrend(x), fps)
    y_filtered = filter_signal(detrend(y), fps)

    chrom_candidates = None

    if x_filtered is not None and y_filtered is not None:
        y_std = np.std(y_filtered)

        if y_std > 1e-8:
            alpha = np.std(x_filtered) / y_std
            chrom = x_filtered - alpha * y_filtered
            chrom_candidates = analyze_spectrum(chrom, fps)

    return {
        "green_candidates": green_candidates,
        "chrom_candidates": chrom_candidates or [],
        "status": "experimental_candidates_only"
    }
