import tkinter as tk
from tkinter import filedialog, messagebox
import numpy as np
import os

from src.sv1_extraction import SV1_Extractor
from src.sv2_comparison import SV2_Comparator
from src.sv3_app import SV3_Display


class ImageRetrievalApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Image Retrieval System")
        self.root.geometry("520x420")
        self.root.resizable(False, False)
        self.use_edge = tk.BooleanVar(value=True)

        # ===== THEME COLORS =====
        self.bg_color = "#f5f7fa"
        self.header_color = "#1f2933"
        self.btn_main = "#2563eb"      # Cosine
        self.btn_sub = "#6b7280"       # Euclidean
        self.btn_compare = "#d97706"   # Compare
        self.text_color = "#111827"

        self.root.configure(bg=self.bg_color)

        # ===== LOAD DATA =====
        self.model_dir = "models"
        self.features = np.load(os.path.join(self.model_dir, "features.npy"))
        self.labels = np.load(os.path.join(self.model_dir, "labels.npy"))

        self.extractor = SV1_Extractor()
        self.comparator = SV2_Comparator(self.features, self.labels)
        self.display = SV3_Display()

        self.query_path = None

        self._build_ui()

    # =====================================================
    # UI LAYOUT
    # =====================================================
    def _build_ui(self):
        self._build_header()
        self._build_query_section()
        self._build_action_section()
        self._build_footer()

    def _build_header(self):
        header = tk.Frame(self.root, bg=self.header_color, height=60)
        header.pack(fill="x")

        tk.Label(
            header,
            text="IMAGE RETRIEVAL SYSTEM",
            font=("Arial", 18, "bold"),
            fg="white",
            bg=self.header_color
        ).pack(pady=15)

    def _build_query_section(self):
        frame = tk.Frame(self.root, bg=self.bg_color)
        frame.pack(pady=15)

        tk.Button(
            frame,
            text="📂 Chọn ảnh truy vấn",
            command=self.select_image,
            width=30,
            bg="#e5e7eb",
            fg=self.text_color
        ).pack(pady=5)

        self.label_path = tk.Label(
            frame,
            text="Chưa chọn ảnh",
            fg="gray",
            bg=self.bg_color,
            font=("Arial", 10)
        )
        self.label_path.pack()

    def _build_action_section(self):
        frame = tk.Frame(self.root, bg=self.bg_color)
        frame.pack(pady=10)

        tk.Checkbutton(
            frame,
            text="Sử dụng đặc trưng Edge",
            variable=self.use_edge,
            bg=self.bg_color,
            fg=self.text_color,
            activebackground=self.bg_color,
            font=("Arial", 10)
        ).pack(pady=6)  

        # ===== COSINE =====
        tk.Button(
            frame,
            text="🔍 Tìm ảnh giống (Cosine)",
            command=lambda: self.search("cosine"),
            width=35,
            bg=self.btn_main,
            fg="white",
            activebackground="#1d4ed8"
        ).pack(pady=4)

        # ===== EUCLIDEAN =====
        tk.Button(
            frame,
            text="🔍 Tìm ảnh giống (Euclidean)",
            command=lambda: self.search("euclidean"),
            width=35,
            bg=self.btn_sub,
            fg="white",
            activebackground="#4b5563"
        ).pack(pady=4)

        # ===== COMPARE =====
        tk.Button(
            frame,
            text="📊 So sánh Cosine vs Euclidean",
            command=self.compare_metrics,
            width=35,
            bg=self.btn_compare,
            fg="white",
            activebackground="#b45309"
        ).pack(pady=8)

    def _build_footer(self):
        footer = tk.Frame(self.root, bg=self.bg_color)
        footer.pack(pady=5)

        tk.Label(
            footer,
            text="LBP + Edge + HSV Features | Multimedia Retrieval",
            font=("Arial", 9),
            fg="#6b7280",
            bg=self.bg_color
        ).pack()

    # =====================================================
    # CÁC HÀM LOGIC
    # =====================================================
    def select_image(self):
        path = filedialog.askopenfilename(
            filetypes=[("Image files", "*.jpg *.png *.jpeg")]
        )
        if path:
            self.query_path = path
            self.label_path.config(
                text=os.path.basename(path),
                fg=self.text_color
            )

    def search(self, metric):
        if self.query_path is None:
            messagebox.showwarning("Lỗi", "Vui lòng chọn ảnh trước")
            return

        query_feat = self.extractor.extract_all(self.query_path)
        if query_feat is None:
            messagebox.showerror("Lỗi", "Không trích được đặc trưng ảnh")
            return
        if not self.use_edge.get():
        # Giả lập tắt Edge
            query_feat = query_feat[:len(query_feat)//2]

        results = self.comparator.search(
            query_feat,
            top_k=5,
            metric=metric
        )
        if metric == "euclidean":
            results = self._normalize_euclidean(results)
        

        self.display.show_results(
            self.query_path,
            results,
            metric=metric
        )

    def _normalize_euclidean(self, results):
        # Chuyển Euclidean distance -> similarity
        # similarity = 1 / (1 + distance)

        norm_results = []

        for r in results:
            dist = r["score"]
            sim = 1.0 / (1.0 + dist)

            norm_results.append({
                "path": r["path"],
                "score": sim
            })

        # Sắp xếp theo similarity giảm dần
        norm_results.sort(key=lambda x: x["score"], reverse=True)
        return norm_results

    def compare_metrics(self):
        if self.query_path is None:
            messagebox.showwarning("Lỗi", "Vui lòng chọn ảnh trước")
            return

        query_feat = self.extractor.extract_all(self.query_path)
        if query_feat is None:
            messagebox.showerror("Lỗi", "Không trích được đặc trưng ảnh")
            return

        if not self.use_edge.get():
            query_feat = query_feat[:len(query_feat)//2]

        results_cos = self.comparator.search(
            query_feat,
            top_k=5,
            metric="cosine"
        )

        results_euc_raw = self.comparator.search(
            query_feat,
            top_k=5,
            metric="euclidean"
        )

        results_euc = self._normalize_euclidean(results_euc_raw)

        self.display.show_compare_results(
            self.query_path,
            results_cos,
            results_euc
        )

        messagebox.showinfo(
            "Nhận xét",
            "Cosine similarity ít bị ảnh hưởng bởi độ lớn vector,\n"
            "phù hợp với histogram LBP + Edge.\n\n"
            "Euclidean distance nhạy cảm hơn với độ lớn đặc trưng."
        )

        
