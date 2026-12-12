# Sign Language Translator (ASL Alphabet → Text)

A computer vision project that recognizes the **American Sign Language (ASL) alphabet** from a webcam in real time and writes the result as text on screen.

![Demo](gorseller/demo.png)

## How It Works

1. **OpenCV** captures video from the webcam.
2. **MediaPipe Hands** detects 21 landmarks on the hand (joints and fingertips).
3. **212 features** are extracted from these landmarks:
   - Distances between all 210 landmark pairs (normalized by hand size)
   - 2 orientation values
4. An **SVM (Support Vector Machine)** model predicts the letter from these features.
5. If the same letter is held steady for a short time, it is added to the text.

The model is trained on distances derived from hand landmarks rather than raw images, so the system is largely independent of lighting, background, and distance from the camera.

## Features

- Real-time letter recognition (A–Z, including J and Z)
- Confidence threshold that filters out uncertain predictions
- Voting over the last 7 predictions to prevent flickering
- Shortcuts for space, delete, and clear
- Dataset + personal fine-tuning: you can add your own samples for letters that are misread

## Technologies

Python, OpenCV, MediaPipe, scikit-learn, NumPy, joblib

## Installation

```bash
git clone [https://github.com/bulutoglu/asl-sign-language-translator.git](https://github.com/bulutoglu/asl-sign-language-translator.git)
cd asl-sign-language-translator
python -m venv venv
venv\Scripts\activate        # Mac/Linux: source venv/bin/activate
pip install -r requirements.txt
```

> **Note:** `mediapipe==0.10.21` is used because the legacy `mp.solutions` API was removed in newer versions. Tested with Python 3.12.

## Dataset

Training uses the **ASL Alphabet** dataset from Kaggle. It is not included in this repository because of its size. Download it and extract it into the `dataset/` folder:

- Kaggle: *ASL Alphabet* (by grassknoted)

## Usage

```bash
# 1. Extract hand features from the dataset (run once)
python 0_veri_hazirla.py

# 2. Train the model
python 2_modeli_egit.py

# 3. Start live recognition
python 3_canli_tahmin.py
```

### Improving misread letters (optional)

If some letters are not recognized well with your hand, show only those letters to the camera:

```bash
python 1_veri_topla.py     # e.g. type MNST, then show each letter
python 2_modeli_egit.py    # retrain the model
```

Your own samples are combined with the dataset during training.

### Keyboard Shortcuts

| Key | Action |
|---|---|
| `SPACE` | Add a space |
| `BACKSPACE` | Delete the last character |
| `C` | Clear the text |
| `Q` | Quit |

## Project Structure

```
asl-sign-language-translator/
├── ortak.py               # Feature extraction
├── 0_veri_hazirla.py      # Extracts features from the dataset
├── 1_veri_topla.py        # Collects personal samples from the webcam
├── 2_modeli_egit.py       # Trains the SVM model
├── 3_canli_tahmin.py      # Live recognition interface
├── gorseller/demo.png
└── requirements.txt
```

## Known Limitations

- The model is trained on **ASL**, not Turkish Sign Language (TİD).
- **J and Z** are motion-based signs in real ASL. Since the system looks at a single frame, they are recognized as static poses.
- Visually similar letters (A, E, M, N, S, T) are the most commonly confused.
- Only one hand is supported.
- Recognition works at the letter level only, not words or sentences.

## Future Work

- Turkish Sign Language (TİD) support
- Sequence recognition for motion-based signs using an LSTM
- Text-to-speech output (`pyttsx3`)
- Web interface with Streamlit

## License

MIT