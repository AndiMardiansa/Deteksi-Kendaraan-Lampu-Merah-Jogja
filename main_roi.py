from ultralytics import YOLO
import cv2
from datetime import datetime
import os
import glob
from PIL import ImageFont, ImageDraw, Image
import numpy as np
import csv  # Tambahan untuk simpan CSV

# Load YOLOv8 model
model = YOLO("yolov8s.pt")  # diganti dari yolov8n: lebih akurat buat motor kecil/gelap (uji 31 Des 2026)

# ROI jalan (frame 800x450): hanya hitung kendaraan di jalan.
# Motor parkir di bawah kanopi kanan (x>430, y<240) tidak dihitung — itu bukan lalu lintas.
ROI_JALAN = [(0, 280), (140, 60), (140, 0), (430, 0), (430, 240), (800, 240), (800, 450), (0, 450)]

def di_dalam_roi(x, y, poly):
    """Ray casting: True kalau titik (x, y) ada di dalam poligon."""
    n = len(poly)
    j = n - 1
    dalam = False
    for i in range(n):
        xi, yi = poly[i]
        xj, yj = poly[j]
        if ((yi > y) != (yj > y)) and (x < (xj - xi) * (y - yi) / (yj - yi) + xi):
            dalam = not dalam
        j = i
    return dalam

# URL CCTV Jogja
url = "https://cctvjss.jogjakota.go.id/atcs/ATCS_Simpang_Wirosaban_View_Timur.stream/playlist.m3u8"

# Buka stream
cap = cv2.VideoCapture(url)

# Konfigurasi perekaman video
fourcc = cv2.VideoWriter_fourcc(*'mp4v')
out = None
recording = False

# Font digital
font_path = r"D:\Semester 4\Projek\Computer_Vision\ds-digital\DS-DIGIB.TTF"
font_size = 32
font = ImageFont.truetype(font_path, size=font_size)

# Path CSV
csv_file = "log_deteksi.csv"
# Buat header jika file belum ada
if not os.path.exists(csv_file):
    with open(csv_file, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["Timestamp", "Mobil", "Motor"])

print("Tekan 'q' untuk keluar")

while True:
    ret, frame = cap.read()
    if not ret:
        print("Gagal membaca frame. Periksa URL atau koneksi internet.")
        break

    # Deteksi objek
    results = model(frame, imgsz=1280)  # imgsz 1280: lebih akurat buat objek kecil/jauh
    boxes = results[0].boxes
    found_person = False
    jumlah_mobil = 0
    jumlah_motor = 0

    for box in boxes:
        cls_id = int(box.cls[0])
        label = model.names[cls_id]
        if label == "person":
            found_person = True
        elif label in ("car", "motorcycle"):
            # hanya hitung kendaraan di jalan (ROI); motor parkir di kanopi dilewati
            x1, y1, x2, y2 = [float(v) for v in box.xyxy[0]]
            cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
            if not di_dalam_roi(cx, cy, ROI_JALAN):
                continue
            if label == "car":
                jumlah_mobil += 1
            else:
                jumlah_motor += 1

    # Gambar hasil deteksi
    annotated_frame = results[0].plot()

    # Waktu sekarang
    now = datetime.now()
    timestamp = now.strftime("%d-%m-%Y %H:%M:%S")

    # Tambahkan teks
    pil_img = Image.fromarray(cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(pil_img)
    draw.text((30, 50), f"Mobil: {jumlah_mobil}", font=font, fill=(255, 255, 0))
    draw.text((30, 90), f"Motor: {jumlah_motor}", font=font, fill=(0, 255, 255))
    annotated_frame = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)

    # Simpan data ke CSV
    with open(csv_file, mode="a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([timestamp, jumlah_mobil, jumlah_motor])

    # Rekam jika ada orang
    if found_person and not recording:
        folder_path = os.path.join("rekaman", str(now.year), f"{now.month:02d}", f"{now.day:02d}")
        os.makedirs(folder_path, exist_ok=True)
        existing_files = glob.glob(os.path.join(folder_path, "rekaman_*.mp4"))
        video_number = len(existing_files) + 1
        full_path = os.path.join(folder_path, f"rekaman_{video_number}.mp4")
        out = cv2.VideoWriter(full_path, fourcc, 20.0, (frame.shape[1], frame.shape[0]))
        recording = True
        print(f"🔴 Merekam: {full_path}")

    if not found_person and recording:
        recording = False
        out.release()
        out = None
        print("🟢 Tidak ada orang — rekaman dihentikan.")

    if recording and out is not None:
        out.write(annotated_frame)

    # Tampilkan hasil
    cv2.imshow("YOLOv8 - Deteksi Person, Mobil, Motor (CCTV Jogja)", annotated_frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        print("Keluar dari program.")
        break

# Bersih-bersih
cap.release()
if out:
    out.release()
cv2.destroyAllWindows()
