import os
import sys
import joblib
import numpy as np

# Suppress TensorFlow logs
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

from tensorflow.keras.applications import MobileNetV3Small
from tensorflow.keras.applications.mobilenet_v3 import preprocess_input
from tensorflow.keras.preprocessing import image

# --------------------------------------------------
# Load MobileNetV3 Feature Extractor
# --------------------------------------------------

cnn = MobileNetV3Small(
    weights="imagenet",
    include_top=False,
    pooling="avg"
)

# --------------------------------------------------
# Load Trained Classifier
# --------------------------------------------------

model = joblib.load("model_dl.pkl")


# --------------------------------------------------
# Extract MobileNet Embedding
# --------------------------------------------------

def embedding(image_path: str) -> np.ndarray:
    img = image.load_img(
        image_path,
        target_size=(224, 224)
    )

    x = image.img_to_array(img)
    x = np.expand_dims(x, axis=0)
    x = preprocess_input(x)

    features = cnn.predict(
        x,
        verbose=0
    )

    return features.flatten()


# --------------------------------------------------
# Predict Probability
# --------------------------------------------------

def predict(image_path: str) -> float:
    features = embedding(image_path).reshape(1, -1)

    probability = model.predict_proba(features)[0][1]

    return float(probability)


# --------------------------------------------------
# Command Line Interface
# --------------------------------------------------

if __name__ == "__main__":

    if len(sys.argv) != 2:
        print("Usage: python predict.py <image_path>")
        sys.exit(1)

    image_path = sys.argv[1]

    if not os.path.isfile(image_path):
        print("Error: Image file not found.")
        sys.exit(1)

    try:
        score = predict(image_path)
        print(f"{score:.4f}")

    except Exception as e:
        print(f"Error: {e}")
        sys.exit(1)