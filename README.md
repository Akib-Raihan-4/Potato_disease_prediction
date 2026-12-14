# Potato Leaf Disease Classification

Classifies potato leaf images as **early blight**, **late blight** or **healthy**. The repository compares a compact CNN trained from scratch with MobileNetV2 transfer learning, and serves the model through a FastAPI back end and a React front end.

Paper: *Compact vs. Transfer-Learned CNNs for Potato Leaf Disease Classification: A Cross-Validated Benchmark with Robustness Analysis* ([PDF](paper/potato_leaf_disease.pdf)).

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Akib-Raihan-4/Potato_disease_prediction/blob/main/Potato_Disease_Classification.ipynb)

## Results

Stratified five-fold cross-validation on the 2,152 PlantVillage potato images (1,000 early blight, 1,000 late blight, 152 healthy), so every image is tested exactly once. "Corrupted" is the mean accuracy under six synthetic corruptions (noise, blur, darkening, low contrast, JPEG, occlusion). Trained on a Tesla T4 GPU; CPU latency is per image.

| Model | Size | Accuracy | Macro-F1 | Corrupted | CPU latency |
|---|---|---|---|---|---|
| Compact CNN (from scratch) | 0.8 MB | 96.89 ± 0.84 % | 95.58 % | 80.2 % | 43 ms |
| MobileNetV2, frozen | 9.2 MB | 98.47 ± 0.73 % | 97.15 % | **91.3 %** | 218 ms |
| MobileNetV2, fine-tuned | 9.2 MB | 96.98 ± 0.94 % | 94.28 % | 88.4 % | 235 ms |
| EfficientNet-B0, fine-tuned | 16.3 MB | 98.74 ± 0.78 % | 97.46 % | 80.6 % | 392 ms |
| ResNet-50, fine-tuned | 90.7 MB | **99.63 ± 0.21 %** | **99.09 %** | 80.7 % | 442 ms |

ResNet-50 is significantly more accurate than every other model (McNemar tests, Holm-corrected) but nearly fails on dark or low-contrast images; the frozen MobileNetV2 is the most robust. With 10 % of the training data, fine-tuned MobileNetV2 beats the compact CNN by 6.7 points. Full numbers are in [`results/summary.json`](results/summary.json); `paper/make_tables.py` builds the paper's tables from it.

## Run

```bash
pip install -r requirements.txt
python benchmark.py --data PlantVillage --out results                  # the benchmark (GPU, about 4 h on a T4)
python train.py --runs 1 --models compact_cnn --save potato_cnn.keras  # model for the web app
```

Or open the Colab notebook, which runs both steps.

## Web app

```bash
python main.py                       # FastAPI on http://127.0.0.1:8000, needs potato_cnn.keras
cd potato-disease-frontend-react && npm install && npm start
```

`POST /predict` with an image returns the predicted class, its confidence and the probability of each class. `webcam.py` runs the model on a live webcam feed.

![Web app](SS_Frontend-with-prediction.png)

## Data

The `PlantVillage/` folder holds the potato images from the [PlantVillage dataset](https://www.kaggle.com/datasets/arjuntejaswi/plant-village) (Hughes & Salathé, 2015).
