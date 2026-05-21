import sys
import cv2
import numpy as np
import os
from PyQt5.QtWidgets import QApplication, QMainWindow, QLabel, QPushButton, QVBoxLayout, QHBoxLayout, QWidget, QFileDialog
from PyQt5.QtGui import QImage, QPixmap
from PyQt5.QtCore import Qt

class PlateGuardianApp(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("PlateGuardian - Template Matching PCD Dashboard")
        self.setGeometry(50, 50, 1000, 850) # Ukuran window diperbesar agar muat banyak panel

        self.templates = self.load_dataset("dataset_template")

        self.central_widget = QWidget()
        self.setCentralWidget(self.central_widget)
        self.layout = QVBoxLayout(self.central_widget)

        # --- 1. BARIS TOMBOL ---
        self.btn_layout = QHBoxLayout()
        self.btn_buka = QPushButton("Buka Gambar")
        self.btn_buka.clicked.connect(self.buka_gambar)
        self.btn_layout.addWidget(self.btn_buka)

        self.btn_proses = QPushButton("Proses Deteksi & Baca Plat")
        self.btn_proses.clicked.connect(self.proses_gambar)
        self.btn_layout.addWidget(self.btn_proses)
        self.layout.addLayout(self.btn_layout)

        # --- 2. BARIS PRE-PROCESSING (4 Tahap) ---
        self.lbl_prep_title = QLabel("<b>Tahap Pre-processing Citra:</b>")
        self.layout.addWidget(self.lbl_prep_title)

        self.prep_layout = QHBoxLayout()
        self.lbl_gray = self.buat_label_kosong("1. Grayscale")
        self.lbl_blur = self.buat_label_kosong("2. Gaussian Blur")
        self.lbl_edge = self.buat_label_kosong("3. Robert Edge Detection")
        self.lbl_morph = self.buat_label_kosong("4. Morphology Closing")

        self.prep_layout.addWidget(self.lbl_gray)
        self.prep_layout.addWidget(self.lbl_blur)
        self.prep_layout.addWidget(self.lbl_edge)
        self.prep_layout.addWidget(self.lbl_morph)
        self.layout.addLayout(self.prep_layout)

        # --- 3. LAYAR UTAMA (Hasil Deteksi Kotak Hijau) ---
        self.lbl_main_title = QLabel("<b>Hasil Deteksi Lokasi Plat:</b>")
        self.layout.addWidget(self.lbl_main_title)

        self.lbl_gambar = self.buat_label_kosong("Pilih gambar kendaraan terlebih dahulu")
        self.lbl_gambar.setFixedHeight(350)
        self.layout.addWidget(self.lbl_gambar)

        # --- 4. LAYAR BAWAH (Hasil Segmentasi & Baca) ---
        self.lbl_plat_title = QLabel("<b>Hasil Segmentasi & Template Matching:</b>")
        self.layout.addWidget(self.lbl_plat_title)

        self.lbl_plat = self.buat_label_kosong("Hasil Pembacaan Karakter")
        self.lbl_plat.setFixedHeight(120)
        self.layout.addWidget(self.lbl_plat)

        self.image_path = None

    def buat_label_kosong(self, teks):
        lbl = QLabel(teks)
        lbl.setAlignment(Qt.AlignCenter)
        lbl.setStyleSheet("border: 1px solid gray; background-color: #e0e0e0;")
        lbl.setFixedHeight(150)
        return lbl

    def load_dataset(self, folder_path):
        templates = {}
        if os.path.exists(folder_path):
            for file_name in os.listdir(folder_path):
                if file_name.endswith(('.png', '.jpg', '.jpeg')):
                    label = os.path.splitext(file_name)[0] 
                    path = os.path.join(folder_path, file_name)
                    tmpl_img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
                    _, tmpl_bw = cv2.threshold(tmpl_img, 127, 255, cv2.THRESH_BINARY)
                    templates[label] = tmpl_bw
            print(f"Berhasil memuat {len(templates)} template karakter.")
        else:
            print("Folder dataset_template tidak ditemukan!")
        return templates

    def buka_gambar(self):
        options = QFileDialog.Options()
        file_name, _ = QFileDialog.getOpenFileName(self, "Buka Gambar", "", "Images (*.png *.jpg *.jpeg)", options=options)
        if file_name:
            self.image_path = file_name
            img = cv2.imread(self.image_path)
            self.tampilkan_ke_label(img, self.lbl_gambar, 800, 350)
            
            # Reset label lainnya
            for lbl in [self.lbl_gray, self.lbl_blur, self.lbl_edge, self.lbl_morph, self.lbl_plat]:
                lbl.clear()
                lbl.setText("Menunggu Proses...")

    def tampilkan_ke_label(self, cv_img, label_widget, max_width, max_height):
        # Fungsi bantuan otomatis untuk mengubah format cv2 menjadi format GUI PyQt5
        if len(cv_img.shape) == 2: # Jika gambar biner/grayscale (1 channel)
            cv_img = cv2.cvtColor(cv_img, cv2.COLOR_GRAY2RGB)
        else: # Jika gambar berwarna (3 channel)
            cv_img = cv2.cvtColor(cv_img, cv2.COLOR_BGR2RGB)
            
        h, w, ch = cv_img.shape
        bytes_per_line = ch * w
        q_img = QImage(cv_img.data, w, h, bytes_per_line, QImage.Format_RGB888)
        label_widget.setPixmap(QPixmap.fromImage(q_img).scaled(max_width, max_height, Qt.KeepAspectRatio))

    def proses_gambar(self):
        if not self.image_path:
            return

        # 1. Baca Citra & Pre-processing
        img = cv2.imread(self.image_path)
        img_result = img.copy()
        
        # Tahap 1: Grayscale
        img_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        self.tampilkan_ke_label(img_gray, self.lbl_gray, 220, 150)
        
        # Tahap 2: Blur
        img_blur = cv2.GaussianBlur(img_gray, (5, 5), 0)
        self.tampilkan_ke_label(img_blur, self.lbl_blur, 220, 150)

        # Tahap 3: Edge Detection menggunakan Robert Filter
        kernel_x = np.array([[1, 0], [0, -1]], dtype=int)
        kernel_y = np.array([[0, 1], [-1, 0]], dtype=int)
        x = cv2.filter2D(img_blur, cv2.CV_16S, kernel_x)
        y = cv2.filter2D(img_blur, cv2.CV_16S, kernel_y)
        absX = cv2.convertScaleAbs(x)
        absY = cv2.convertScaleAbs(y)
        edges = cv2.addWeighted(absX, 0.5, absY, 0.5, 0)
        
        _, edges_thresh = cv2.threshold(edges, 30, 255, cv2.THRESH_BINARY)
        self.tampilkan_ke_label(edges_thresh, self.lbl_edge, 220, 150)

        # Tahap 4: Operasi Morfologi (Closing)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 5))
        img_morph = cv2.morphologyEx(edges_thresh, cv2.MORPH_CLOSE, kernel)
        self.tampilkan_ke_label(img_morph, self.lbl_morph, 220, 150)

        # --- PENCARIAN & MATCHING KOTAK PLAT ---
        tinggi_gambar, _ = img_result.shape[:2]
        contours, _ = cv2.findContours(img_morph, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        for cnt in contours:
            x_box, y_box, w, h = cv2.boundingRect(cnt)
            rasio = w / float(h)
            luas = cv2.contourArea(cnt)
            
            if 2.5 <= rasio <= 4.5 and 2000 < luas < 25000:
                if y_box > (tinggi_gambar * 0.4):
                    cv2.rectangle(img_result, (x_box, y_box), (x_box+w, y_box+h), (0, 255, 0), 3)
                    
                    plat_crop = img[y_box:y_box+h, x_box:x_box+w]
                    padding_atas = 40
                    plat_crop_result = cv2.copyMakeBorder(plat_crop, padding_atas, 0, 0, 0, cv2.BORDER_CONSTANT, value=[220, 220, 220])
                    
                    plat_gray_crop = cv2.cvtColor(plat_crop, cv2.COLOR_BGR2GRAY)
                    _, plat_bw = cv2.threshold(plat_gray_crop, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
                    
                    char_contours, _ = cv2.findContours(plat_bw, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                    char_contours = sorted(char_contours, key=lambda ctr: cv2.boundingRect(ctr)[0])
                    
                    teks_plat = ""

                    for char_cnt in char_contours:
                        cx, cy, cw, ch = cv2.boundingRect(char_cnt)
                        
                        if 5 < cw < 60 and 25 < ch < 80:
                            cv2.rectangle(plat_crop_result, (cx, cy + padding_atas), (cx+cw, cy+ch + padding_atas), (0, 0, 255), 2)
                            
                            char_crop = plat_bw[cy:cy+ch, cx:cx+cw]
                            char_resized = cv2.resize(char_crop, (30, 60))
                            
                            best_match_label = "?"
                            lowest_error = float('inf')
                            
                            _, char_bin = cv2.threshold(char_resized, 127, 255, cv2.THRESH_BINARY)
                            
                            for label, tmpl_img in self.templates.items():
                                tmpl_resized = cv2.resize(tmpl_img, (30, 60))
                                _, tmpl_bin = cv2.threshold(tmpl_resized, 127, 255, cv2.THRESH_BINARY)
                                
                                diff = cv2.bitwise_xor(char_bin, tmpl_bin)
                                error_score = cv2.countNonZero(diff)
                                
                                if error_score < lowest_error:
                                    lowest_error = error_score
                                    best_match_label = label
                            
                            teks_plat += best_match_label
                            cv2.putText(plat_crop_result, best_match_label, (cx, cy + padding_atas - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)

                    print(f"Plat Terbaca: {teks_plat}")
                    self.tampilkan_ke_label(plat_crop_result, self.lbl_plat, 400, 120)

        self.tampilkan_ke_label(img_result, self.lbl_gambar, 800, 350)

if __name__ == '__main__':
    app = QApplication(sys.argv)
    window = PlateGuardianApp()
    window.show()
    sys.exit(app.exec_())