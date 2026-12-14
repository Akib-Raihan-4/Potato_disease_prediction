# Potato Leaf Disease Classification

Classifies potato leaf images as **early blight**, **late blight** or **healthy**. The repository compares a compact CNN trained from scratch with MobileNetV2 transfer learning, and serves the model through a FastAPI back end and a React front end.

Paper: *Potato Leaf Disease Classification with a Compact CNN and MobileNetV2 Transfer Learning: A Repeated Hold-Out Evaluation and a Web-Based Diagnosis Tool* ([PDF](paper/potato_leaf_disease.pdf)).

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Akib-Raihan-4/Potato_disease_prediction/blob/main/Potato_Disease_Classification.ipynb)

## Results

Five stratified 70/15/15 train/validation/test splits of the 2,152 PlantVillage potato images (1,000 early blight, 1,000 late blight, 152 healthy). Every figure is measured on test images the model never saw. Trained on a Tesla T4 GPU.

| Model | Parameters | Test accuracy | Macro-F1 | Inference / image |
|---|---|---|---|---|
| Compact CNN (from scratch) | 184k | 96.72 ± 2.89 % | 94.46 ± 3.93 % | 1.8 ms |
| MobileNetV2 (frozen, ImageNet) | 2.26M (3.8k trainable) | 98.39 ± 0.96 % | 97.18 ± 1.78 % | 9.9 ms |

MobileNetV2 is at least as accurate on every split and three times more stable; the compact CNN is twelve times smaller and five times faster. With five splits the difference in means is not statistically significant (paired t-test, p = 0.17). Most errors involve late blight. Full per-run numbers are in [`results/results.json`](results/results.json).

## Run

```bash
pip install -r requirements.txt
python train.py --data PlantVillage --runs 5 --out results          # the experiment (GPU recommended)
python train.py --runs 1 --models compact_cnn --save potato_cnn.keras   # model for the web app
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
