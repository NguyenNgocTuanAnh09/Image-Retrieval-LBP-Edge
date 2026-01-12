import numpy as np


class SV2_Comparator:
    """
    SV2: So sánh và truy vấn ảnh dựa trên vector đặc trưng
    Hỗ trợ nhiều độ đo và chuẩn hoá dữ liệu
    """

    def __init__(self, database_features, labels, normalize=True):
        self.database_features = database_features
        self.labels = labels
        self.normalize = normalize

        if self.normalize:
            self.database_features = self._normalize(self.database_features)

    # ======================
    #  Distance / Similarity
    # ======================
    def euclidean_distance(self, v1, v2):
        """
        Khoảng cách Euclidean (càng nhỏ càng giống)
        """
        return np.sqrt(np.sum((v1 - v2) ** 2))

    def cosine_similarity(self, v1, v2):
        """
        Độ tương đồng Cosine (càng lớn càng giống)
        """
        dot = np.dot(v1, v2)
        norm = np.linalg.norm(v1) * np.linalg.norm(v2)
        return dot / (norm + 1e-7)

    def manhattan_distance(self, v1, v2):
        """
        Khoảng cách Manhattan
        """
        return np.sum(np.abs(v1 - v2))

    # ======================
    #  Utility
    # ======================
    def _normalize(self, X):
        """
        Chuẩn hoá L2 cho vector đặc trưng
        """
        norms = np.linalg.norm(X, axis=1, keepdims=True)
        return X / (norms + 1e-7)

    # ======================
    #  Search
    # ======================
    def search(self, query_feature, top_k=5, metric="cosine"):
        """
        Truy vấn ảnh tương tự từ database
        """
        if self.normalize:
            query_feature = query_feature / (np.linalg.norm(query_feature) + 1e-7)

        scores = []

        for feat in self.database_features:
            if metric == "cosine":
                score = self.cosine_similarity(query_feature, feat)
            elif metric == "euclidean":
                score = self.euclidean_distance(query_feature, feat)
            elif metric == "manhattan":
                score = self.manhattan_distance(query_feature, feat)
            else:
                raise ValueError("Metric không hợp lệ")

            scores.append(score)

        scores = np.array(scores)

        # Sắp xếp
        if metric == "cosine":
            sorted_idx = np.argsort(scores)[::-1]
        else:
            sorted_idx = np.argsort(scores)

        return [
            {
                "path": self.labels[i],
                "score": float(scores[i])
            }
            for i in sorted_idx[:top_k]
        ]
