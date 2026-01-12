import matplotlib.pyplot as plt
import cv2


class SV3_Display:
    # ===== HIỂN THỊ ĐƠN LẺ =====
    def show_results(self, query_path, results, metric="cosine"):
        total = len(results) + 1
        plt.figure(figsize=(3 * total, 4))

        # Query image
        q_img = cv2.imread(query_path)
        plt.subplot(1, total, 1)
        if q_img is not None:
            plt.imshow(cv2.cvtColor(q_img, cv2.COLOR_BGR2RGB))
        else:
            plt.text(0.5, 0.5, "Query not found", ha="center")
        plt.title("Query")
        plt.axis("off")

        # Result images
        for i, r in enumerate(results):
            path = r["path"]
            score = r["score"]

            plt.subplot(1, total, i + 2)
            img = cv2.imread(path)

            if img is not None:
                plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
            else:
                plt.text(0.5, 0.5, "Image not found", ha="center")

            plt.title(f"Top {i+1}\nScore: {score:.3f}")
            plt.axis("off")

        plt.suptitle(
            f"Image Retrieval using LBP + Edge + HSV ({metric})",
            fontsize=14
        )
        plt.tight_layout()
        plt.show()

    # ===== SO SÁNH COSINE vs EUCLIDEAN SONG SONG =====
    def show_compare_results(self, query_path, results_cosine, results_euclidean):
        k = max(len(results_cosine), len(results_euclidean))
        cols = k + 1

        plt.figure(figsize=(4 * cols, 8))

        # ===== QUERY IMAGE =====
        q_img = cv2.imread(query_path)

        # Query - Cosine
        plt.subplot(2, cols, 1)
        if q_img is not None:
            plt.imshow(cv2.cvtColor(q_img, cv2.COLOR_BGR2RGB))
        else:
            plt.text(0.5, 0.5, "Query not found", ha="center")
        plt.title("Query")
        plt.axis("off")

        # Query - Euclidean
        plt.subplot(2, cols, cols + 1)
        if q_img is not None:
            plt.imshow(cv2.cvtColor(q_img, cv2.COLOR_BGR2RGB))
        else:
            plt.text(0.5, 0.5, "Query not found", ha="center")
        plt.title("Query")
        plt.axis("off")

        # ===== COSINE RESULTS (ROW 1) =====
        for i, r in enumerate(results_cosine):
            img = cv2.imread(r["path"])
            score = r["score"]

            plt.subplot(2, cols, i + 2)
            if img is not None:
                plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
            else:
                plt.text(0.5, 0.5, "Image not found", ha="center")

            plt.title(f"Top {i+1}\nScore: {score:.3f}")
            plt.axis("off")

        # ===== EUCLIDEAN RESULTS (ROW 2) =====
        for i, r in enumerate(results_euclidean):
            img = cv2.imread(r["path"])
            score = r["score"]

            plt.subplot(2, cols, cols + i + 2)
            if img is not None:
                plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
            else:
                plt.text(0.5, 0.5, "Image not found", ha="center")

            plt.title(f"Top {i+1}\nScore: {score:.3f}")
            plt.axis("off")

        plt.suptitle(
            "Image Retrieval using LBP + Edge + HSV\nCosine (Top) vs Euclidean (Bottom)",
            fontsize=14
        )
        plt.tight_layout()
        plt.show()
