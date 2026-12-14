"""Live webcam demo: press q to quit. Needs opencv-python."""
import cv2
import keras
import numpy as np

CLASSES = ["Early blight", "Late blight", "Healthy"]
model = keras.models.load_model("potato_cnn.keras")
cap = cv2.VideoCapture(0)
while True:
    ok, frame = cap.read()
    if not ok:
        break
    # OpenCV gives BGR 0-255; the model expects RGB 0-255 and rescales internally.
    x = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), (256, 256)).astype("float32")[None]
    prob = model.predict(x, verbose=0)[0]
    label = f"{CLASSES[prob.argmax()]} ({100 * prob.max():.1f}%)"
    cv2.putText(frame, label, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    cv2.imshow("Potato leaf disease", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break
cap.release()
cv2.destroyAllWindows()
