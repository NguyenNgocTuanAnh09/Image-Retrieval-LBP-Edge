# Image Retrieval System using LBP, Edge Detection and Cosine Similarity

# Giới thiệu
Dự án xây dựng hệ thống tìm kiếm ảnh tương tự (Content-Based Image Retrieval – CBIR) dựa trên đặc trưng ảnh và độ đo tương đồng.  
Mỗi ảnh được biểu diễn bằng vector đặc trưng kết hợp giữa:
- Local Binary Pattern (LBP) – mô tả kết cấu (texture)
- Edge Detection – mô tả biên và hình dạng

Các ảnh được so sánh bằng:
- Cosine Similarity (độ đo chính)
- Euclidean Distance (để so sánh và đánh giá)

Hệ thống cho phép người dùng chọn ảnh truy vấn và trả về Top-K ảnh tương tự nhất trong tập dữ liệu.

---

# Mục tiêu
- Xây dựng hệ thống CBIR hoàn chỉnh từ tiền xử lý đến hiển thị kết quả
- Nghiên cứu hiệu quả của đặc trưng LBP + Edge trong tìm kiếm ảnh
- So sánh hiệu quả giữa Cosine Similarity và Euclidean Distance
- Làm nền tảng để phát triển lên các phương pháp Deep Learning sau này

---

# Phương pháp

# Tiền xử lý & trích xuất đặc trưng
- Resize ảnh về kích thước chuẩn (128x128)
- Chuyển ảnh sang grayscale
- Trích xuất:
  - Histogram LBP (256 chiều)
  - Histogram Edge (256 chiều)
- Chia ảnh thành lưới 4x4 vùng (ROI)
- Ghép đặc trưng từng vùng → vector đặc trưng cuối cùng 8192 chiều

# So sánh ảnh
- Chuẩn hóa vector bằng L2 normalization
- Tính độ tương đồng bằng:
  - Cosine Similarity
  - Euclidean Distance (chuyển về similarity để so sánh)

# Quy trình tìm kiếm
1. Trích xuất đặc trưng ảnh truy vấn
2. So sánh với toàn bộ ảnh trong database
3. Sắp xếp theo độ tương đồng
4. Trả về Top-K ảnh giống nhất

---

# Dataset
Sử dụng tập con của **Caltech Image Dataset**, gồm 5 lớp:
- Airplanes
- Bonsai
- Faces_easy
- Leopards
- Motorbikes

Tổng số ảnh: **2361 ảnh**

Link dataset:  
https://data.caltech.edu/records/mzrjq-6wc02

---

# Công nghệ sử dụng
- Python
- OpenCV (cv2)
- NumPy
- Matplotlib
- Tkinter (GUI)

---

# Cấu trúc thư mục

=======
# Image-Retrieval-LBP-Edge
