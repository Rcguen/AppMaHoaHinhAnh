# -*- coding: utf-8 -*-
# Tên File: pytorch_gui_app.py
# Mô tả: Ứng dụng GUI (Tkinter) kết hợp phương pháp bảo vệ ảnh FGSM 
#        sử dụng PyTorch. Áp dụng phương pháp XỬ LÝ THEO KHỐI (Patch Processing)
#        để xử lý ổn định các ảnh có kích thước rất lớn. Đã chuyển sang mô hình VGG16 để tăng tính ổn định.
#        Đã thêm LOGO (croco.ico) cho cửa sổ ứng dụng.
#
# Code made by Ritchi
#
# YÊU CẦU: pip install torch torchvision pillow

import tkinter as tk
from tkinter import filedialog, ttk, messagebox
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import os
import sys

# --- 1. CORE PYTORCH FGSM LOGIC (Logic Lõi Tấn công Đối kháng) ---

# Kích thước cố định của mô hình AI (VGG16)
MODEL_INPUT_SIZE = 224
# Kích thước của các khối sẽ được xử lý (Patch Size)
PATCH_SIZE = 512 

# Tải mô hình AI (Giả lập AI đích) - Sử dụng VGG16 thay vì AlexNet để ổn định hơn
try:
    VGG16_MODEL = models.vgg16(weights=models.VGG16_Weights.IMAGENET1K_V1)
    VGG16_MODEL.eval()
except Exception as e:
    # Nếu lỗi xảy ra khi tải mô hình (ví dụ: không có mạng), sẽ tải lại khi cần
    VGG16_MODEL = None
    print(f"Lỗi khởi tạo VGG16: {e}. Sẽ thử tải lại khi xử lý.")

# Bộ chuyển đổi ảnh sang Tensor cho Mô hình (cố định 224x224)
MODEL_TRANSFORM = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(MODEL_INPUT_SIZE),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

# Bộ chuyển đổi ảnh sang Tensor chưa chuẩn hóa (sử dụng cho khối)
UNNORM_TRANSFORM = transforms.Compose([
    transforms.ToTensor()
])

def fgsm_attack(image_tensor_for_model, image_tensor_unnorm, epsilon, data_grad):
    """Thực hiện Tấn công Đối kháng FGSM và áp dụng nhiễu lên tensor chưa chuẩn hóa"""
    
    # 1. Tính toán hướng tấn công (sign) từ tensor đã chuẩn hóa (kích thước 224x224)
    # Gradient đã được tính toán đúng (224x224)
    sign_data_grad = data_grad.sign()
    
    # 2. Phóng to gradient trở lại kích thước của khối (PATCH_SIZE x PATCH_SIZE)
    # Phóng to từ 224x224 lên 512x512
    upsampled_sign_grad = torch.nn.functional.interpolate(
        sign_data_grad, 
        size=image_tensor_unnorm.shape[2:], 
        mode='bilinear', 
        align_corners=False
    )
    
    # 3. Áp dụng nhiễu lên tensor chưa chuẩn hóa
    perturbed_image = image_tensor_unnorm + epsilon * upsampled_sign_grad.cpu()

    # 4. Giới hạn giá trị trong khoảng [0, 1]
    perturbed_image = torch.clamp(perturbed_image, 0, 1)
    return perturbed_image

def process_patch(patch_img, epsilon):
    """Xử lý FGSM trên một khối ảnh nhỏ (patch)"""
    global VGG16_MODEL
    
    # 1. Chuẩn bị tensor cho Mô hình (224x224)
    img_for_model = MODEL_TRANSFORM(patch_img).unsqueeze(0).requires_grad_(True)
    
    # 2. Chuẩn bị tensor khối chưa chuẩn hóa (PATCH_SIZE x PATCH_SIZE)
    img_tensor_unnorm = UNNORM_TRANSFORM(patch_img).unsqueeze(0).requires_grad_(True)

    if VGG16_MODEL is None:
         # Tải lại nếu chưa tải thành công
         VGG16_MODEL = models.vgg16(weights=models.VGG16_Weights.IMAGENET1K_V1)
         VGG16_MODEL.eval()

    # Giả sử target class là 0 (để tối đa hóa sự hiểu lầm của AI)
    target_class = torch.tensor([0]) 
    
    # Tính toán loss và gradient
    output = VGG16_MODEL(img_for_model)
    loss = nn.CrossEntropyLoss()(output, target_class)
    
    VGG16_MODEL.zero_grad()
    loss.backward()
    data_grad = img_for_model.grad.data

    # Áp dụng tấn công FGSM
    perturbed_patch_tensor = fgsm_attack(img_for_model, img_tensor_unnorm, epsilon, data_grad)
    
    return perturbed_patch_tensor.squeeze(0).cpu() # Trả về tensor 3D (C, H, W)

def protect_image_with_pytorch(input_path, output_path, epsilon, root_window, progress_bar):
    """Quy trình bảo vệ tổng thể bằng phương pháp Xử lý theo Khối (Patch Processing)"""
    if not os.path.exists(input_path):
        return False, "Không tìm thấy file ảnh."

    try:
        original_img = Image.open(input_path).convert('RGB')
        width, height = original_img.size
        
        # Tạo Tensor rỗng cho ảnh đầu ra (để chứa các khối đã xử lý)
        protected_tensor = torch.empty(3, height, width) 

        # Tính toán số lượng khối cần xử lý
        num_patches_x = (width + PATCH_SIZE - 1) // PATCH_SIZE
        num_patches_y = (height + PATCH_SIZE - 1) // PATCH_SIZE
        total_patches = num_patches_x * num_patches_y
        
        processed_count = 0
        
        # --- Lặp qua từng khối ---
        for i in range(num_patches_y):
            for j in range(num_patches_x):
                # Tính tọa độ cắt (crop)
                left = j * PATCH_SIZE
                top = i * PATCH_SIZE
                right = min((j + 1) * PATCH_SIZE, width)
                bottom = min((i + 1) * PATCH_SIZE, height)
                
                # Cắt khối ảnh
                patch_img = original_img.crop((left, top, right, bottom))
                
                # --- Xử lý padding nếu khối là khối biên ---
                if patch_img.size != (PATCH_SIZE, PATCH_SIZE):
                    temp_patch = Image.new('RGB', (PATCH_SIZE, PATCH_SIZE))
                    temp_patch.paste(patch_img, (0, 0))
                    patch_img = temp_patch # Sử dụng khối có đệm 512x512
                
                # Xử lý FGSM trên khối (trả về tensor 3x512x512)
                perturbed_patch_tensor = process_patch(patch_img, epsilon)
                
                # --- Ghép khối đã xử lý vào ảnh đầu ra ---
                # Chỉ lấy phần không bị đệm (phần ảnh gốc)
                out_w = right - left
                out_h = bottom - top
                
                protected_tensor[:, top:bottom, left:right] = perturbed_patch_tensor[:, 0:out_h, 0:out_w]
                
                # --- CẬP NHẬT THANH LOADING ---
                processed_count += 1
                progress = (processed_count / total_patches) * 100
                progress_bar['value'] = progress
                root_window.update_idletasks() # Cập nhật giao diện ngay lập tức
                # ------------------------------
                
        # --- Hoàn thành và Lưu ảnh ---
        protected_img = transforms.ToPILImage()(protected_tensor)
        protected_img.save(output_path, "PNG")
        
        return True, output_path

    except Exception as e:
        # Reset progress bar on error
        progress_bar['value'] = 0 
        root_window.update_idletasks()
        return False, f"Xử lý PyTorch thất bại. Lỗi: {e}. Vui lòng kiểm tra cài đặt PyTorch và Torchvision."

# --- 2. TKINTER GUI (Giao diện Người dùng) ---

class ProtectionApp:
    def __init__(self, master):
        self.master = master
        master.title("Công Cụ Bảo Vệ Ảnh Chống AI (PyTorch/FGSM)")
        master.geometry("600x500") # Tăng chiều cao để chứa Progress Bar
        
        # --- LOGIC ĐỊNH VỊ FILE LOGO ---
        if getattr(sys, 'frozen', False):
            # Nếu đang chạy từ file thực thi đóng gói (PyInstaller)
            base_path = sys._MEIPASS
        else:
            # Nếu đang chạy từ file Python script
            base_path = os.path.dirname(__file__)

        # Đặt biểu tượng ứng dụng (Phải có file croco.ico trong thư mục gốc)
        icon_path = os.path.join(base_path, "croco.ico")
        if os.path.exists(icon_path):
             master.iconbitmap(icon_path)
        # ---------------------------------
        
        self.current_image_path = None
        self.epsilon_value = tk.DoubleVar(value=0.007) 
        
        # Cấu hình giao diện (Sử dụng ttk cho giao diện đẹp hơn)
        style = ttk.Style()
        style.configure("TFrame", background="#f0f0f0")
        style.configure("TLabel", background="#f0f0f0", font=('Arial', 10))
        style.configure("TButton", font=('Arial', 10, 'bold'))

        # Khung chính
        main_frame = ttk.Frame(master, padding="15")
        main_frame.pack(expand=True, fill='both')

        # Tiêu đề
        ttk.Label(main_frame, text="🛡️ Bảo Vệ Ảnh Nghệ Thuật Chống AI (PyTorch)", font=('Arial', 14, 'bold'), anchor='center').pack(pady=10)
        
        # Khung cho Chọn File
        file_frame = ttk.Frame(main_frame)
        file_frame.pack(fill='x', pady=5)
        
        ttk.Label(file_frame, text="Đường dẫn file:").pack(side='left', padx=(0, 10))
        self.path_label = ttk.Label(file_frame, text="Chưa chọn file...", background='#ffffff', relief='sunken', padding=5)
        self.path_label.pack(side='left', fill='x', expand=True, padx=(0, 10))
        ttk.Button(file_frame, text="Chọn File Ảnh", command=self.select_file).pack(side='right')

        # Khung cho Thanh trượt Epsilon
        epsilon_frame = ttk.Frame(main_frame)
        epsilon_frame.pack(fill='x', pady=10)

        ttk.Label(epsilon_frame, text="Cường độ Nhiễu Epsilon (Hiệu quả):").pack(side='left')
        
        self.epsilon_label = ttk.Label(epsilon_frame, textvariable=self.epsilon_value, width=6, anchor='e', font=('Arial', 10, 'bold'))
        self.epsilon_label.pack(side='right', padx=10)

        # Thanh trượt (Scale) - Giảm Max xuống 0.050
        self.epsilon_slider = ttk.Scale(
            epsilon_frame,
            from_=0.001, to=0.050, # Phạm vi hiệu quả
            orient='horizontal',
            variable=self.epsilon_value,
            command=self.update_epsilon_label
        )
        self.epsilon_slider.pack(fill='x', expand=True, padx=(10, 0))

        # Nút Xử lý
        self.process_button = ttk.Button(main_frame, text="🚀 Bắt Đầu Bảo Vệ và Lưu File", command=self.start_protection, state='disabled')
        self.process_button.pack(fill='x', pady=20)
        
        # Thanh Loading (Progress Bar) Mới
        self.progress_bar = ttk.Progressbar(main_frame, orient='horizontal', mode='determinate')
        self.progress_bar['maximum'] = 100
        self.progress_bar['value'] = 0 
        self.progress_bar.pack(fill='x', pady=10)
        
        # Status Label
        self.status_label = ttk.Label(main_frame, text=f"Sẵn sàng (Phương pháp Xử lý Khối {PATCH_SIZE}px - Ổn định tối đa)...", foreground='blue')
        self.status_label.pack(fill='x', pady=5)

    def select_file(self):
        """Mở hộp thoại chọn file và cập nhật UI"""
        f_types = [('Tất cả file ảnh', '*.jpg *.jpeg *.png'), ('JPEG files', '*.jpg'), ('PNG files', '*.png')]
        path = filedialog.askopenfilename(filetypes=f_types)
        if path:
            self.current_image_path = path
            self.path_label.config(text=os.path.basename(path))
            self.process_button.config(state='normal')
            self.status_label.config(text=f"Đã chọn file. Điều chỉnh Epsilon và nhấn Bắt Đầu (Ổn định với ảnh rất lớn).")
            self.progress_bar['value'] = 0
        else:
            self.process_button.config(state='disabled')
            self.status_label.config(text="Chưa chọn file...")
            self.progress_bar['value'] = 0

    def update_epsilon_label(self, event=None):
        """Cập nhật nhãn khi thanh trượt thay đổi"""
        self.epsilon_value.set(f"{self.epsilon_slider.get():.3f}")

    def start_protection(self):
        """Khởi động quá trình bảo vệ ảnh bằng PyTorch"""
        if not self.current_image_path:
            messagebox.showerror("Lỗi", "Vui lòng chọn file ảnh trước.")
            return

        epsilon = self.epsilon_value.get()
        
        base_name = os.path.splitext(os.path.basename(self.current_image_path))[0]
        suggested_name = f"protected_{base_name}_eps{epsilon:.3f}_patch.png"

        output_path = filedialog.asksaveasfilename(
            defaultextension=".png",
            initialfile=suggested_name,
            filetypes=[("PNG files", "*.png")],
            title="Chọn vị trí và tên cho file đã bảo vệ"
        )
        
        if not output_path:
            self.status_label.config(text="Quá trình lưu đã bị hủy.", foreground='orange')
            return


        self.status_label.config(text="Đang xử lý ảnh theo khối... Vui lòng chờ (Có thể lâu với ảnh lớn) ⏳")
        self.progress_bar['value'] = 0 # Reset thanh loading
        self.master.update() # Buộc cập nhật UI

        # Chạy logic PyTorch và truyền đối tượng GUI để cập nhật tiến trình
        success, result = protect_image_with_pytorch(
            self.current_image_path, 
            output_path, 
            epsilon,
            self.master,
            self.progress_bar
        )

        if success:
            self.progress_bar['value'] = 100 # Đảm bảo thanh loading full 100% khi thành công
            messagebox.showinfo("Hoàn tất", f"Đã bảo vệ file thành công!\nFile lưu tại: {result}")
            self.status_label.config(text=f"✅ THÀNH CÔNG! File đã bảo vệ lưu tại: {result}", foreground='green')

        else:
            self.progress_bar['value'] = 0 # Reset thanh loading khi lỗi
            self.status_label.config(text=f"❌ LỖI XỬ LÝ: {result}", foreground='red')
            messagebox.showerror("Lỗi PyTorch", result)


if __name__ == "__main__":
    try:
        root = tk.Tk()
        app = ProtectionApp(root)
        root.mainloop()
    except Exception as e:
        print(f"Lỗi khởi động ứng dụng: {e}")
        print("Vui lòng kiểm tra xem bạn đã cài đặt PyTorch, Torchvision và Pillow chưa.")
