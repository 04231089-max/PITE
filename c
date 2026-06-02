import cv2
import serial
import numpy as np
import time
import requests
import threading
from ultralytics import YOLO  # <<< Ditambahkan untuk load AI YOLO

# --- KONFIGURASI ---
COM_PORT = 'COM4'  # Sudah disesuaikan ke port ESP32 Anda
BAUD_RATE = 115200
CAM_INDEX = 2
COOLDOWN = 3.0  # Jeda waktu antar pengiriman notifikasi (detik)

# --- KONFIGURASI YOLO ---
# Gunakan 'best.pt' untuk uji coba awal.
# Jika sudah punya model custom lubang jalan, ganti menjadi 'best.pt'
MODEL_PATH = 'best.pt'
CONFIDENCE_THRESHOLD = 0.5  # Batas akurasi deteksi AI (50%)

# --- BOT TELEGRAM ---
BOT_TOKEN = 'ISI_TOKEN_BOT_KAMU'
CHAT_ID = 'ISI_CHAT_ID_KAMU'


def kirim_telegram_async(pesan):
    """Mengirim telegram di background thread agar video tidak lag"""

    def run():
        try:
            url = f"https://api.telegram.org/bot{BOT_TOKEN}/sendMessage"
            data = {"chat_id": CHAT_ID, "text": pesan, "parse_mode": "HTML"}
            requests.post(url, data=data, timeout=4)
        except:
            pass

    threading.Thread(target=run).start()


def proses_serial_dan_alert(ser, pothole_count):
    """Mengurus komunikasi ESP32 dan Telegram secara paralel"""

    def run():
        try:
            # Kirim perintah ke ESP32
            ser.write(b'POTHOLE\n')
            time.sleep(0.3)  # Beri jeda agar ESP32 sempat memproses GPS

            response = ser.readline().decode('utf-8').strip()
            print(f"DEBUG ESP32: {response}")

            lat, lng = None, None
            if "LAT:" in response and "LNG:" in response:
                parts = response.split(",")
                lat = float(parts[0].replace("LAT:", ""))
                lng = float(parts[1].replace("LNG:", ""))

            waktu = time.strftime('%d-%m-%Y %H:%M:%S')

            # Pembuatan link google maps yang valid
            if lat and lng and (lat != 0.0 or lng != 0.0):
                maps_link = f"https://www.google.com/maps?q={lat},{lng}"
            else:
                maps_link = "<i>GPS belum fix / mencari satelit (Bawa ke luar ruangan)</i>"

            print(f"[{waktu}] LUBANG #{pothole_count} TERDETEKSI AI! GPS: {lat},{lng}")

            pesan = (
                f"⚠️ <b>PERINGATAN JALAN BERLUBANG (AI DETECTED)</b>\n\n"
                f"🕐 <b>Waktu:</b> {waktu}\n"
                f"🔢 <b>Lubang ke:</b> {pothole_count}\n"
                f"📍 <b>Lokasi:</b> {maps_link}"
            )
            kirim_telegram_async(pesan)
        except Exception as e:
            print(f"Error di background thread: {e}")

    threading.Thread(target=run).start()


# --- INISIALISASI KONEKSI ---
print(f"Menghubungkan ke ESP32 di {COM_PORT}...")
try:
    ser = serial.Serial(COM_PORT, BAUD_RATE, timeout=0.1)
    time.sleep(2)
    print("ESP32 terhubung.")
except Exception as e:
    print(f"Gagal membuka serial port: {e}")
    exit()

# --- LOAD MODEL AI YOLO ---
print("Memuat model AI YOLO...")
model = YOLO(MODEL_PATH)
print("Model AI siap digunakan.")

cam = cv2.VideoCapture(CAM_INDEX)
if not cam.isOpened():
    print(f"ERROR: Kamera index {CAM_INDEX} tidak ditemukan.")
    ser.close()
    exit()

# Optimasi Resolusi ke 480p agar pemrosesan AI YOLO lebih ringan
cam.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cam.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

print("Kamera aktif. Tekan Q untuk keluar.")
last_alert = 0
pothole_count = 0
frame_count = 0

while True:
    ret, frame = cam.read()
    if not ret:
        print("Kamera terputus.")
        break

    frame_count += 1
    h, w = frame.shape[:2]

    # ROI: Ambil 40% area bawah saja (Fokus ke aspal jalan raya)
    roi_start_y = int(h * 0.6)
    roi = frame[roi_start_y:, :]

    detected = False

    # OPTIMASI: Deteksi AI dilakukan setiap 3 frame sekali agar tidak patah-patah (Frame Skipping)
    if frame_count % 3 == 0:
        # Jalankan prediksi YOLO pada area ROI saja
        # verbose=False digunakan agar terminal tidak penuh dengan log bawaan YOLO
        results = model(roi, conf=CONFIDENCE_THRESHOLD, verbose=False)

        # Ambil hasil deteksi dari frame pertama yang diproses
        result = results[0]

        # Jika terdeteksi adanya objek (Bounding box > 0)
        if len(result.boxes) > 0:
            detected = True

            # Gambar bounding box hasil deteksi YOLO ke dalam koordinat ROI
            for box in result.boxes:
                # Ambil koordinat kotak pembatas
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                conf = float(box.conf[0])
                cls = int(box.cls[0])
                nama_objek = model.names[cls]  # Mengambil nama kelas objek

                # Gambar kotak di frame asli (tambahkan koordinat y awal ROI)
                cv2.rectangle(frame, (x1, y1 + roi_start_y), (x2, y2 + roi_start_y), (0, 0, 255), 2)
                cv2.putText(frame, f"{nama_objek} {conf:.2f}", (x1, y1 + roi_start_y - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)

    # --- LOGIKA COOLDOWN & SERIAl ALERT ---
    now = time.time()
    if detected and (now - last_alert) > COOLDOWN:
        pothole_count += 1
        last_alert = now
        # Kirim sinyal ke ESP32 dan Telegram secara Async
        proses_serial_dan_alert(ser, pothole_count)

    elif not detected and frame_count % 5 == 0:
        try:
            ser.write(b'CLEAR\n')
        except:
            pass

    # --- USER INTERFACE (UI) ---
    label = "LUBANG TERDETEKSI (AI)" if detected else "Jalan Aman"
    color = (0, 0, 255) if detected else (0, 200, 0)
    cv2.putText(frame, label, (12, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
    cv2.putText(frame, f"Total Lubang: {pothole_count}", (12, 62), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    cv2.line(frame, (0, roi_start_y), (w, roi_start_y), (255, 255, 0), 1)

    cv2.imshow("AI Pothole Detector (YOLO)", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cam.release()
ser.close()
cv2.destroyAllWindows()
print(f"Program selesai. Total lubang terdeteksi: {pothole_count}")
