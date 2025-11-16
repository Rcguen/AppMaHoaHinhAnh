🛡️ Ứng Dụng Bảo Vệ Ảnh Chống AI (PyTorch - FGSM Patch Processing)

Đây là một công cụ ứng dụng phương pháp Tấn công Đối kháng Mục tiêu (Adversarial Attack) FGSM, sử dụng thư viện PyTorch để tạo ra các lớp nhiễu vô hình, giúp bảo vệ tác phẩm nghệ thuật khỏi việc bị các mô hình AI tạo ảnh (như Stable Diffusion, Midjourney) học lén phong cách của tác giả.

Thuật toán sử dụng Patch Processing (xử lý theo khối) để đảm bảo có thể xử lý ổn định các bức ảnh có độ phân giải cực cao mà không gây lỗi tràn bộ nhớ.

⚙️ Yêu Cầu Hệ Thống

Để chạy được file pytorch_gui_app.py, bạn cần:

Python (3.7+)

Thư viện: PyTorch, Torchvision, và Pillow.

Cài đặt:

pip install torch torchvision pillow


(Lưu ý: Lần chạy đầu tiên sẽ cần kết nối Internet để tải mô hình VGG16.)

🚀 Hướng Dẫn Sử Dụng

Chạy ứng dụng:

python pytorch_gui_app.py


Chọn File Ảnh: Tải lên bức tranh gốc của bạn (PNG hoặc JPG).

Điều chỉnh Epsilon (Cường độ Nhiễu):

0.001 - 0.005: Bảo vệ nhẹ nhàng, hầu như không nhận thấy nhiễu.

0.007 - 0.020 (Khuyến nghị): Cân bằng giữa hiệu quả bảo vệ và chất lượng ảnh.

0.020 - 0.050: Bảo vệ mạnh mẽ, chấp nhận một số thay đổi nhỏ về hình ảnh.

Bắt Đầu Xử Lý: Ứng dụng sẽ tính toán FGSM trên từng khối ảnh và cập nhật thanh tiến trình.

Lưu File: Chọn vị trí và tên để lưu file đã được bảo vệ (định dạng PNG).

👨‍💻 Tác Giả & Đóng Gói

Code made by Ritchi

Để tạo file chạy độc lập (.exe trên Windows) để chia sẻ, sử dụng PyInstaller:

pip install pyinstaller
pyinstaller --onedir --windowed --add-data "croco.ico:." --name "AppBaoVeAnhAI" pytorch_gui_app.py
