# Lung Cancer Detection from Histopathology Images (EfficientNetB0)

A deep learning classifier that identifies **lung adenocarcinoma**, **lung squamous cell carcinoma** and **benign lung tissue** from H&E-stained histopathology images, with a Streamlit web app for single-image prediction.

**Result:** **98.6% validation accuracy** (3,000 held-out images) with EfficientNetB0 trained from scratch.

---

## Dataset
- **Source:** [Multi Cancer dataset (Kaggle)](https://www.kaggle.com/datasets/obulisainaren/multi-cancer), *Lung and Colon Cancer* subset
- **Used:** the 3 lung classes only (colon classes removed), **15,000 images**, 5,000 per class

| Folder | Class |
|---|---|
| `lung_aca` | Lung adenocarcinoma |
| `lung_bnt` | Benign lung tissue |
| `lung_scc` | Lung squamous cell carcinoma |

- **Split:** 80% training (12,000) / 20% validation (3,000), seed 42

## Method
- **Model:** EfficientNetB0 (4.0M parameters), trained from scratch (`weights=None`), 3-class softmax output
- **Input:** 224 × 224 RGB, pixel values scaled to [0, 1]
- **Augmentation (training only):** random rotation, horizontal/vertical flip, zoom and contrast
- **Training:** Adam optimizer, categorical cross-entropy, 30 epochs, batch size 32 (Kaggle GPU)

## Results
| Metric | Value |
|---|---|
| Final validation accuracy (epoch 30) | **98.6%** |
| Best validation accuracy | 98.8% |
| Final training accuracy | ~99% |

Validation accuracy stayed at 97–99% in most late epochs, with occasional one-epoch dips (to ~92%) that recovered on the next epoch.

## Project structure
```
lung-cancer-detection-efficientnet.ipynb   data preparation, training, evaluation, sample prediction
app.py                                     Streamlit app: upload an image, get the predicted class + confidence
requirements.txt                           app dependencies
```

## Run the web app
Requires Python 3.10+.
```bash
git clone https://github.com/boopal2003/Lung-Cancer-Detection-using-EfficientNet.git
cd Lung-Cancer-Detection-using-EfficientNet
pip install -r requirements.txt
streamlit run app.py
```
On first run the app downloads the trained model (`EffNet_lung_cancer.h5`) from [Google Drive](https://drive.google.com/file/d/10MSXkQzSOShPfPllGcMxT90aSTc9db54/view?usp=sharing).

To retrain, run the notebook on Kaggle with the Multi Cancer dataset attached.

## Tech stack
Python · TensorFlow / Keras · EfficientNet · Streamlit · NumPy · Matplotlib · Kaggle

## Disclaimer
This is a research and learning project. It is not a medical device and must not be used for diagnosis.

## License
[MIT](LICENSE)
