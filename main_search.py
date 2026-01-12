import os
import numpy as np
from src.sv1_extraction import SV1_Extractor
from src.sv2_comparison import SV2_Comparator

MODEL_DIR = "models"
QUERY_IMAGE = "data/query/test.jpg"   # ảnh truy vấn
TOP_K = 5

def search_similar_images(metric="cosine"):
    print("=== SV2: Image Retrieval ===")

    # Load database
    features = np.load(os.path.join(MODEL_DIR, "features.npy"))
    labels = np.load(os.path.join(MODEL_DIR, "labels.npy"))

    # Trích đặc trưng ảnh query
    extractor = SV1_Extractor()
    query_feature = extractor.extract_all(QUERY_IMAGE)

    if query_feature is None:
        print("Không trích được đặc trưng ảnh query")
        return

    # Khởi tạo comparator
    comparator = SV2_Comparator(features, labels)

    # Tìm Top-K
    results = comparator.search(
        query_feature,
        top_k=TOP_K,
        metric=metric
    )

    # In kết quả
    print(f"\n Top-{TOP_K} ảnh giống nhất ({metric.upper()}):")
    for i, r in enumerate(results):
        print(f"{i+1}. {r['path']} | score = {r['score']:.4f}")


if __name__ == "__main__":
    # Test Cosine
    search_similar_images(metric="cosine")

    # Test Euclidean (để so sánh)
    search_similar_images(metric="euclidean")
