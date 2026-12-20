"""Pitch features from a voice recording, in the same units as the training data (kHz)."""
import librosa
import numpy as np


def pitch_features(path):
    """Return {'meanfun': ...} for one audio file.

    The training data (Kaggle "Gender Recognition by Voice") stores frequencies in kHz,
    while librosa returns Hz, so values are divided by 1000.
    """
    y, sr = librosa.load(path, sr=16000, mono=True)
    y, _ = librosa.effects.trim(y, top_db=30)
    if y.size == 0:
        raise ValueError(f"{path}: no audio after trimming silence")
    f0, voiced, _ = librosa.pyin(y, fmin=50, fmax=300, sr=sr)
    f0 = f0[voiced & ~np.isnan(f0)]
    if f0.size == 0:
        raise ValueError(f"{path}: no voiced speech found")
    return {"meanfun": float(np.mean(f0)) / 1000.0}
