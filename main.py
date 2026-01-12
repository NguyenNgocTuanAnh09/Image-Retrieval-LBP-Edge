import os
import numpy as np
from src.sv1_extraction import SV1_Extractor

DATA_ROOT = "data/raw"
MODEL_DIR = "models"

def build_feature_database():
    extractor = SV1_Extractor()
    features = []
    labels = []

    print("=== SV1: Building feature database ===")

    for folder in os.listdir(DATA_ROOT):
        folder_path = os.path.join(DATA_ROOT, folder)
        if not os.path.isdir(folder_path):
            continue

        for img_name in os.listdir(folder_path):
            img_path = os.path.join(folder_path, img_name)
            feat = extractor.extract_all(img_path)

            if feat is not None:
                features.append(feat)
                labels.append(img_path)

    features = np.array(features)
    labels = np.array(labels)

    os.makedirs(MODEL_DIR, exist_ok=True)
    np.save(os.path.join(MODEL_DIR, "features.npy"), features)
    np.save(os.path.join(MODEL_DIR, "labels.npy"), labels)

    print("Done!")
    print("features shape:", features.shape)
    print("labels shape:", labels.shape)

if __name__ == "__main__":
    build_feature_database()
