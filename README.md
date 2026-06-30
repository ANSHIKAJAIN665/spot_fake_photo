# Spot Fake Photo

## Approach

This solution uses MobileNetV3Small pretrained on ImageNet as a feature extractor.
A Logistic Regression classifier is trained on the extracted embeddings.

## Dataset

- 167 images
- Real photos
- Photos of screens captured using a phone

## Installation

pip install -r requirements.txt

## Run

python predict.py image.jpg

Output:
0.0008 -> Real photo
0.9982 -> Screen photo