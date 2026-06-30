import os
import joblib
import numpy as np

from tensorflow.keras.applications import MobileNetV3Small
from tensorflow.keras.applications.mobilenet_v3 import preprocess_input
from tensorflow.keras.preprocessing import image

# Load pretrained MobileNetV3
cnn = MobileNetV3Small(
    weights="imagenet",
    include_top=False,
    pooling="avg"
)

DATA_PATH = "data"

X = []
y = []

labels = {
    "real": 0,
    "screen": 1
}


def extract_embedding(path):
    img = image.load_img(path, target_size=(224, 224))
    x = image.img_to_array(img)
    x = np.expand_dims(x, axis=0)
    x = preprocess_input(x)

    features = cnn.predict(x, verbose=0)

    return features.flatten()


print("Extracting embeddings...\n")

for folder in labels:

    folder_path = os.path.join(DATA_PATH, folder)

    for file in os.listdir(folder_path):

        path = os.path.join(folder_path, file)

        try:

            emb = extract_embedding(path)

            X.append(emb)

            y.append(labels[folder])

            print("Processed:", file)

        except Exception as e:

            print("Skipped:", file)

X = np.array(X)
y = np.array(y)

print("\nImages Processed:", len(X))

joblib.dump((X, y), "embeddings.pkl")

print("Saved embeddings.pkl")