"""FastAPI service: POST an image of a potato leaf to /predict to get the disease class."""
from io import BytesIO

import keras
import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image, UnidentifiedImageError

CLASSES = ["Early blight", "Late blight", "Healthy"]
MAX_BYTES = 10 * 1024 * 1024

app = FastAPI(title="Potato leaf disease detection")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["POST", "GET"], allow_headers=["*"])
model = keras.models.load_model("potato_cnn.keras")


@app.get("/ping")
def ping():
    return {"status": "ok"}


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    data = await file.read()
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "Image is larger than 10 MB.")
    try:
        img = Image.open(BytesIO(data)).convert("RGB").resize((256, 256))
    except UnidentifiedImageError:
        raise HTTPException(400, "Please upload a JPEG or PNG image.")
    prob = model.predict(np.asarray(img, dtype="float32")[None], verbose=0)[0]
    i = int(prob.argmax())
    return {"predicted_class": CLASSES[i], "confidence": round(float(prob[i]) * 100, 2),
            "probabilities": {c: round(float(p) * 100, 2) for c, p in zip(CLASSES, prob)}}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)
