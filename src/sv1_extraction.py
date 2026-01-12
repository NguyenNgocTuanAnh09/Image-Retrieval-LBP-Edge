import cv2
import numpy as np

class SV1_Extractor:
    def __init__(self, size=(128, 128)):
        self.size = size

    def preprocess(self, img_path):
        img = cv2.imread(img_path)
        if img is None:
            return None
        img = cv2.resize(img, self.size)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        return gray

    def compute_lbp(self, gray_img):
        h, w = gray_img.shape
        lbp_img = np.zeros((h-2, w-2), dtype=np.uint8)

        for i in range(1, h-1):
            for j in range(1, w-1):
                center = gray_img[i, j]
                code = 0
                code |= (gray_img[i-1, j-1] >= center) << 7
                code |= (gray_img[i-1, j]   >= center) << 6
                code |= (gray_img[i-1, j+1] >= center) << 5
                code |= (gray_img[i, j+1]   >= center) << 4
                code |= (gray_img[i+1, j+1] >= center) << 3
                code |= (gray_img[i+1, j]   >= center) << 2
                code |= (gray_img[i+1, j-1] >= center) << 1
                code |= (gray_img[i, j-1]   >= center) << 0
                lbp_img[i-1, j-1] = code

        hist, _ = np.histogram(lbp_img.flatten(), bins=256, range=(0, 256))
        hist = hist.astype("float")
        hist /= (hist.sum() + 1e-7)
        return hist

    def compute_edge_hist(self, gray_img):
        edges = cv2.Canny(gray_img, 100, 200)
        hist, _ = np.histogram(edges.flatten(), bins=256, range=(0, 256))
        hist = hist.astype("float")
        hist /= (hist.sum() + 1e-7)
        return hist

    def extract_all(self, img_path):
        """
        OUTPUT:
        numpy.ndarray shape (8192,)
        """
        gray = self.preprocess(img_path)
        if gray is None:
            return None

        grid = 4
        h, w = gray.shape
        h_step, w_step = h // grid, w // grid

        features = []

        for i in range(grid):
            for j in range(grid):
                roi = gray[
                    i*h_step:(i+1)*h_step,
                    j*w_step:(j+1)*w_step
                ]
                lbp_f = self.compute_lbp(roi)
                edge_f = self.compute_edge_hist(roi)
                features.append(np.hstack([lbp_f, edge_f]))

        return np.concatenate(features)  
