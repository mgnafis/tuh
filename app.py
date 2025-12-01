import streamlit as st
import os

# --- FIX MEMORY LIMIT & TENSORFLOW WARNINGS ---
# Letakkan ini paling atas sebelum import tensorflow/deepface
os.environ["CUDA_VISIBLE_DEVICES"] = "-1" # Matikan GPU (Force CPU only)
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'  # Sembunyikan warning tensorflow

import cv2
import numpy as np
import pickle
from deepface import DeepFace
from streamlit_webrtc import webrtc_streamer, VideoTransformerBase

# --- SETUP DATABASE ---
DB_FILE = 'database_wajah.pkl'
THRESHOLD = 0.50 

def load_database():
    """Memuat database wajah yang sudah terdaftar."""
    if not os.path.exists(DB_FILE):
        return {}
    with open(DB_FILE, 'rb') as f:
        try:
            return pickle.load(f)
        except:
            return {}

def save_database(db_data):
    """Menyimpan database wajah ke file."""
    with open(DB_FILE, 'wb') as f:
        pickle.dump(db_data, f)

def get_embedding(img_array):
    try:
        # Gunakan VGG-Face yang ringan dan stabil
        # enforce_detection=False mencegah error jika wajah kurang jelas sebentar
        results = DeepFace.represent(
            img_array, 
            model_name="VGG-Face", 
            enforce_detection=True, 
            detector_backend="opencv" 
        )
        if len(results) > 0:
            return results[0]["embedding"]
    except:
        return None
    return None

def find_match(target_embedding, database):
    if not database:
        return "Unknown"
    
    min_dist = 100
    identity = "Unknown"
    from scipy.spatial.distance import cosine

    for name, db_embedding in database.items():
        dist = cosine(target_embedding, db_embedding)
        if dist < min_dist:
            min_dist = dist
            if dist <= THRESHOLD:
                identity = name
    return identity

# --- PROCESSOR CLASS ---
class FaceRecProcessor(VideoTransformerBase):
    def __init__(self):
        self.database = load_database()
        self.frame_count = 0 
        self.process_every_n_frames = 10  # DIPERLAMBAT: Proses tiap 10 frame (biar gak berat)
        self.last_results = [] 

    def transform(self, frame):
        img = frame.to_ndarray(format="bgr24")
        self.frame_count += 1
        
        # PROSES HANYA DILAKUKAN BEBERAPA FRAME SEKALI
        if self.frame_count % self.process_every_n_frames == 0:
            
            # Perkecil gambar dulu biar deteksi cepat (Optimasi RAM)
            small_frame = cv2.resize(img, (0, 0), fx=0.5, fy=0.5)
            
            gray = cv2.cvtColor(small_frame, cv2.COLOR_BGR2GRAY)
            face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
            
            # Deteksi di gambar kecil
            faces = face_cascade.detectMultiScale(gray, 1.1, 4)
            
            new_results = []
            
            for (x, y, w, h) in faces:
                # Skalakan balik kordinat ke ukuran asli (dikali 2 karena resize 0.5)
                big_x, big_y, big_w, big_h = x*2, y*2, w*2, h*2
                
                # Potong wajah dari gambar asli
                face_img = img[big_y:big_y+big_h, big_x:big_x+big_w]
                
                name = "Unknown"
                try:
                    # DeepFace processing
                    embedding = get_embedding(face_img)
                    if embedding:
                        name = find_match(embedding, self.database)
                except:
                    pass
                
                new_results.append((big_x, big_y, big_w, big_h, name))
                
            self.last_results = new_results
        
        # VISUALISASI HASIL (Pakai hasil cache agar FPS tinggi)
        for (x, y, w, h, name) in self.last_results:
            color = (0, 255, 0) if name != "Unknown" else (0, 0, 255)
            cv2.rectangle(img, (x, y), (x+w, y+h), color, 2)
            cv2.rectangle(img, (x, y-30), (x+w, y), color, cv2.FILLED)
            cv2.putText(img, name, (x+5, y-10), cv2.FONT_HERSHEY_DUPLEX, 0.7, (255, 255, 255), 1)

        return img

# --- HALAMAN UTAMA ---
st.title("👤 Absensi Realtime (Lite Mode)")

# MENU SIDEBAR
menu = ["Daftar Wajah", "Absensi Kamera"]
choice = st.sidebar.selectbox("Menu", menu)

if choice == "Daftar Wajah":
    st.header("Pendaftaran")
    name_input = st.text_input("Nama:")
    uploaded_file = st.file_uploader("Upload Foto", type=['jpg','png'])

    if st.button("Simpan") and uploaded_file and name_input:
        with st.spinner("Memproses..."):
            bytes_data = uploaded_file.getvalue()
            img_arr = cv2.imdecode(np.frombuffer(bytes_data, np.uint8), cv2.IMREAD_COLOR)
            
            emb = get_embedding(img_arr)
            if emb:
                db = load_database()
                db[name_input] = emb
                save_database(db)
                st.success(f"Disimpan: {name_input}")
            else:
                st.error("Wajah tidak jelas.")

elif choice == "Absensi Kamera":
    st.header("Mode Absensi")
    db = load_database()
    if not db:
        st.warning("Data kosong. Daftar dulu.")
    else:
        webrtc_streamer(key="cam", video_transformer_factory=FaceRecProcessor,
            media_stream_constraints={"video": True, "audio": False},
            rtc_configuration={"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]}
        )
