# Voice Gender Recognition

Classify a speaker as **male** or **female** from acoustic features of their voice, then run the model on real `.wav` recordings.

![Python](https://img.shields.io/badge/Python-071D59?style=flat-square&logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-079E4A?style=flat-square&logo=scikitlearn&logoColor=white)
![librosa](https://img.shields.io/badge/librosa-audio-071D59?style=flat-square)

## Results

| Model (20 acoustic features) | 5-fold CV accuracy | Test accuracy |
|---|---|---|
| Logistic Regression | 97.4% ± 0.6 | 97.5% |
| SVM (RBF) | 97.8% ± 0.4 | 98.3% |
| **Random Forest** | **97.8% ± 0.3** | **98.4%** |
| Pitch only (`meanfun`), used for `.wav` files | 95.2% ± 0.9 | 95.7% |

Test set: 634 recordings (20%), stratified. K-Means with 2 clusters on `meanfreq` + `meanfun`, with no labels, matches the real labels for **84.8%** of samples.

<p align="center">
  <img src="images/meanfun.png" width="62%" alt="Mean pitch by gender" />
  <img src="images/confusion_matrix.png" width="33%" alt="Confusion matrix" />
</p>

Mean pitch (`meanfun`) is the strongest single feature (|r| = 0.83 with the label). The pitch-only model puts the boundary near **142 Hz**.

## Try it on your own recording

```bash
pip install -r requirements.txt
python predict.py path/to/recording.wav
# recording.wav: female (100% confident, mean pitch 236 Hz)
```

`predict.py` trims silence, measures pitch with `librosa.pyin`, and uses the saved pitch model in `models/`.

## How it works

1. **Data:** [Gender Recognition by Voice](https://www.kaggle.com/datasets/primaryobjects/voicegender), 3,168 recordings (1,584 per class) with 20 acoustic features. It downloads automatically on first run.
2. **Explore:** feature correlation with the label and pitch distributions.
3. **Compare models** with stratified 5-fold cross-validation, then check them on a held-out test set.
4. **Unsupervised check:** K-Means on two features.
5. **Real audio:** the dataset's 20 features came from a specific R pipeline and are hard to reproduce exactly from a raw file. Pitch can be measured reliably, so the deployable model uses mean pitch only.

> **Units matter.** The dataset stores frequencies in **kHz**, while `librosa` returns **Hz**. Feeding Hz values to a model trained on kHz silently breaks every prediction, so `voice_features.py` converts them.

## Files

| File | What it does |
|---|---|
| `voice_gender_recognition.ipynb` | Full analysis, with outputs |
| `voice_features.py` | Pitch feature extraction from audio |
| `predict.py` | Command-line prediction for `.wav` files |
| `models/pitch_model.joblib` | Trained pitch model |

## Limits

Binary labels from one dataset, mostly adult speakers recorded in good conditions. Pitch overlaps between ~135 and 150 Hz, so low-pitched female and high-pitched male voices are the usual errors. This is a learning project, not a tool for identifying people.

---

Made by **[Mostafa Emad](https://github.com/mostafa93205)** · Health Informatics Management @ MUST · [drhout.blog](https://drhout.blog/)
