# Deteksi Kendaraan Lampu Merah Jogja

Program deteksi kendaraan dari CCTV lampu merah Jogja (cctv.jogjakota.go.id) memakai YOLOv8.

## Cara kerja

- Mengambil stream HLS CCTV ATCS Simpang Wirosaban arah Timur.
- YOLOv8n (`yolov8n.pt`) mendeteksi `person`, `car` (mobil), dan `motorcycle` (motor) di setiap frame.
- Jumlah mobil dan motor ditampilkan di layar dengan font digital (DS-DIGIB) dan dicatat ke `log_deteksi.csv` (kolom Timestamp, Mobil, Motor).
- Kalau ada orang terdeteksi, perekaman video otomatis mulai dan disimpan ke `rekaman/<tahun>/<bulan>/<tanggal>/rekaman_*.mp4`; rekaman berhenti saat orang sudah tidak terdeteksi lagi.

## Menjalankan

```bash
pip install ultralytics opencv-python pillow numpy
python main.py
```

Tekan `q` untuk keluar.

## Struktur

- `main.py` — program utama
- `yolov8n.pt` — model YOLOv8 nano
- `log_deteksi.csv` — log hasil deteksi
- `ds-digital/` — font digital DS-DIGIB.TTF
- `led-lcd-123/`
- `output/`
- `rekaman/` — hasil rekaman otomatis

## Catatan

`font_path` di `main.py` masih berupa path absolut Windows (`D:\Semester 4\...`), jadi perlu disesuaikan kalau program dijalankan di komputer lain.
