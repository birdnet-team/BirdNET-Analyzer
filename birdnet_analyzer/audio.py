"""Module containing audio helper functions."""

from math import ceil, isclose

import numpy as np
import soundfile as sf

import birdnet_analyzer.config as cfg

RANDOM = np.random.RandomState(cfg.RANDOM_SEED)


def open_recording(path: str) -> sf.SoundFile:
    # libsndfile does not tell a missing file from one that may not be read.
    with open(path, "rb"):
        return sf.SoundFile(path)


def check_finite(sig):
    """Raises a ValueError if a sample is NaN or infinite."""
    if not np.isfinite(sig).all():
        raise ValueError("The audio contains samples that are not finite numbers.")


def resample(sig, rate, target_rate):
    """Resamples a mono signal to ``ceil(len(sig) * target_rate / rate)`` samples.

    Raises:
        ValueError: If a sample is NaN or infinite.
    """
    check_finite(sig)

    if rate == target_rate:
        return sig

    import soxr

    length = ceil(len(sig) * (target_rate / rate))
    resampled = soxr.resample(sig, rate, target_rate, quality="HQ")[:length]
    # soxr rounds the length to the nearest whole number.
    missing = length - len(resampled)

    return np.pad(resampled, (0, missing)) if missing else resampled


# Right after a seek an mp3 decodes wrong, for up to 1.9 s in the encodings measured
# (libsndfile 1.2.2).
_LEAD_IN_S = 2.5


def read_part(
    file: sf.SoundFile, first: int, frames: int, always_2d: bool = False
) -> np.ndarray:
    """Reads ``frames`` frames, or all if negative, from frame ``first`` on."""
    first = min(first, file.frames)
    lead_in = max(0, min(first, int(_LEAD_IN_S * file.samplerate)))
    file.seek(first - lead_in)

    if frames >= 0:
        frames += lead_in

    # In one read: soundfile seeks after each.
    return file.read(frames, dtype="float32", always_2d=always_2d)[lead_in:]


def open_audio_file(
    path: str,
    sample_rate=48000,
    offset=0.0,
    duration=None,
    fmin=None,
    fmax=None,
    speed=1.0,
    sig_fmin=0,
    sig_fmax=15000,
):
    """Open an audio file.

    Opens an audio file with the given settings.

    Args:
        path: Path to the audio file.
        sample_rate: The sample rate at which the file should be processed. None keeps
            the samples of the file, so that only the speed changes their rate.
        offset: The starting offset.
        duration: Maximum duration of the loaded content.
        fmin: Minimum frequency for bandpass filter.
        fmax: Maximum frequency for bandpass filter.
        sig_fmin: Minimum frequency of the original signal.
        sig_fmax: Maximum frequency of the original signal.
        speed: Speed factor for audio playback.

    Returns:
        Returns the audio time series and the sampling rate.
    """
    with open_recording(path) as file:
        rate = file.samplerate
        frames = -1 if duration is None else int(duration * rate)

        if offset:
            sig = read_part(file, int(offset * rate), frames)
        else:
            sig = file.read(frames, dtype="float32")

    if sig.ndim > 1:
        sig = sig.mean(axis=1)

    # Resample with "fake" sample rate
    rate = int(rate * speed)
    target_rate = rate if sample_rate is None else sample_rate
    sig = resample(sig, rate, target_rate)

    if fmin is not None and fmax is not None:
        sig = bandpass(
            sig, target_rate, fmin, fmax, sig_fmin=sig_fmin, sig_fmax=sig_fmax
        )

    return sig, target_rate


def get_audio_info(path):
    """
    Get basic information about an audio file.

    Args:
        path (str): The file path to the audio file.

    Returns:
        dict: A dictionary containing audio file information such as sample rate and
        duration.
    """
    info = sf.info(path)

    return {
        "samplerate": info.samplerate,
        "duration": info.duration,
    }


def save_signal(sig, fname: str, rate=48000):
    """Saves a signal to file.

    Args:
        sig: The signal to be saved.
        fname: The file path.

    Returns:
        None
    """

    sf.write(fname, sig, rate, "PCM_16")


def pad(sig, seconds, srate, amount=None, use_noise=False):
    """Creates a noise vector with the given shape.

    Args:
        sig: The original audio signal.
        shape: Shape of the noise.
        amount: The noise intensity.
        use_noise: Whether to use noise or zeros for padding.

    Returns:
        An numpy array of noise with the given shape.
    """

    target_len = int(srate * seconds)

    if len(sig) < target_len:
        noise_shape = target_len - len(sig)

        if use_noise:
            if amount is None:
                amount = RANDOM.uniform(0.1, 0.5)

            try:
                noise = RANDOM.normal(
                    min(sig) * amount, max(sig) * amount, noise_shape
                ).astype(sig.dtype)
            except:
                noise = np.zeros(noise_shape, dtype=sig.dtype)
        else:
            noise = np.zeros(noise_shape, dtype=sig.dtype)

        return np.concatenate((sig, noise))

    return sig


def split_signal(
    sig,
    rate,
    seconds=3.0,
    overlap=0.0,
    minlen=1.0,
    amount=None,
    use_noise_for_padding=False,
):
    """Split signal with overlap.

    Args:
        sig: The original signal to be split.
        rate: The sampling rate.
        seconds: The duration of a segment.
        overlap: The overlapping seconds of segments.
        minlen: Minimum length of the signal left for the last split. A shorter rest
            is dropped, unless it is the whole signal.
        use_noise_for_padding: Whether to use noise for padding.
    Returns:
        A list of splits.
    """

    if rate is None or rate <= 0:
        raise ValueError("Invalid sample rate")
    if seconds is None or seconds <= 0:
        raise ValueError("Invalid segment duration")
    if overlap is None or overlap < 0:
        raise ValueError("Invalid overlap duration")
    if minlen is None or minlen <= 0 or minlen > seconds:
        raise ValueError("Invalid minimum segment length")
    if overlap >= seconds:
        raise ValueError("Overlap must be smaller than segment duration")

    if isclose(overlap, seconds):
        overlap = seconds - 0.01

    if sig.size == 0:
        return []

    chunksize = int(rate * seconds)
    stepsize = int(rate * (seconds - overlap))
    minsize = int(rate * minlen)

    lastchunkpos = max(
        0, int((sig.size - chunksize + stepsize - 1) / stepsize) * stepsize
    )
    if lastchunkpos > 0 and sig.size - lastchunkpos < minsize:
        lastchunkpos -= stepsize

    # Append noise or empty signal of chunk duration, so all splits have desired length
    if use_noise_for_padding:
        if amount is None:
            amount = RANDOM.uniform(0.1, 0.5)
        try:
            noise = RANDOM.normal(
                loc=min(sig) * amount, scale=max(sig) * amount, size=chunksize
            ).astype(sig.dtype)
        except:
            noise = np.zeros(shape=chunksize, dtype=sig.dtype)
    else:
        noise = np.zeros(shape=chunksize, dtype=sig.dtype)

    data = np.concatenate((sig, noise))

    sig_splits = []
    sig_splits.extend(
        data[i : i + chunksize] for i in range(0, lastchunkpos + 1, stepsize)
    )

    return sig_splits


def crop_center(sig, rate, seconds):
    """Crop signal to center.

    Args:
        sig: The original signal.
        rate: The sampling rate.
        seconds: The length of the signal.

    Returns:
        The cropped signal.
    """
    if len(sig) > int(seconds * rate):
        start = int((len(sig) - int(seconds * rate)) / 2)
        end = start + int(seconds * rate)
        sig = sig[start:end]
    else:
        sig = pad(sig, seconds, rate, 0.5)

    return sig


def smart_crop_signal(sig, rate, sig_length, sig_overlap, sig_minlen):
    """Smart crop audio signal based on peak detection.

    This function analyzes the audio signal to find peaks in energy/amplitude,
    which are more likely to contain relevant target signals (e.g., bird calls).
    Only the audio segments with the highest energy peaks are returned.

    Args:
        sig: The audio signal.
        rate: The sample rate of the audio signal.
        sig_length: The desired length of each snippet in seconds.
        sig_overlap: The overlap between snippets in seconds.
        sig_minlen: The minimum length of a snippet in seconds.

    Returns:
        A list of audio snippets with the highest energy/peaks.
    """

    if len(sig) / rate <= sig_length:
        return [sig]

    splits = split_signal(sig, rate, sig_length, sig_overlap, sig_minlen)

    if len(splits) <= 1:
        return splits

    from scipy.signal import find_peaks

    energies = []
    for split in splits:
        energy = np.sqrt(np.mean(split**2))
        peak = np.max(np.abs(split))
        # TODO: Hardcoded weights, could be optimized or made configurable
        energies.append(energy * 0.7 + peak * 0.3)

    # Smooth energies first to avoid small fluctuations
    # TODO: kernel size is hardcoded, make it configurable?
    smoothed_energies = np.convolve(energies, np.ones(3) / 3, mode="same")
    peaks, _ = find_peaks(
        smoothed_energies, height=np.mean(smoothed_energies), distance=2
    )

    if len(peaks) < 2:
        num_segments = max(3, len(splits) // 3)
        indices = np.argsort(energies)[-num_segments:]
        return [splits[i] for i in sorted(indices)]

    peak_splits = [splits[i] for i in peaks]

    if len(peak_splits) > 5:
        peak_energies = [energies[i] for i in peaks]
        sorted_indices = np.argsort(peak_energies)[::-1]
        peak_splits = [peak_splits[i] for i in sorted_indices[:5]]

    return peak_splits


def bandpass(sig, rate, fmin, fmax, order=5, sig_fmin=0, sig_fmax=15000):
    """
    Apply a bandpass filter to the input signal.

    Args:
        sig (numpy.ndarray): The input signal to be filtered.
        rate (int): The sampling rate of the input signal.
        fmin (float): The minimum frequency for the bandpass filter.
        fmax (float): The maximum frequency for the bandpass filter.
        order (int, optional): The order of the filter. Default is 5.
        sig_fmin (float, optional): The minimum frequency of the original signal.
            Default is 0.
        sig_fmax (float, optional): The maximum frequency of the original signal.
            Default is 15000.

    Returns:
        numpy.ndarray: The filtered signal as a float32 array.
    """
    if (fmin == sig_fmin and fmax == sig_fmax) or fmin > fmax:
        return sig

    from scipy.signal import butter, lfilter

    nyquist = 0.5 * rate

    # Highpass?
    if fmin > sig_fmin and fmax == sig_fmax:
        low = fmin / nyquist
        b, a = butter(order, low, btype="high")
        sig = lfilter(b, a, sig)

    # Lowpass?
    elif fmin == sig_fmin and fmax < sig_fmax:
        high = fmax / nyquist
        b, a = butter(order, high, btype="low")
        sig = lfilter(b, a, sig)

    # Bandpass?
    elif fmin > sig_fmin and fmax < sig_fmax:
        low = fmin / nyquist
        high = fmax / nyquist
        b, a = butter(order, [low, high], btype="band")
        sig = lfilter(b, a, sig)

    return sig.astype("float32")
