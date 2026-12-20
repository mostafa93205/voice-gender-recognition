"""Predict speaker gender for one or more audio files.

    python predict.py samples/female.wav [more.wav ...]

Uses models/pitch_model.joblib, which the notebook trains and saves.
"""
import sys
from pathlib import Path

import joblib
import pandas as pd

from voice_features import pitch_features

MODEL = Path(__file__).parent / "models" / "pitch_model.joblib"


def main(paths):
    if not paths:
        sys.exit(__doc__)
    model = joblib.load(MODEL)
    for p in paths:
        feats = pd.DataFrame([pitch_features(p)])
        proba = model.predict_proba(feats)[0]
        label = model.classes_[proba.argmax()]
        hz = feats["meanfun"][0] * 1000
        print(f"{p}: {label} ({proba.max():.0%} confident, mean pitch {hz:.0f} Hz)")


if __name__ == "__main__":
    main(sys.argv[1:])
