import streamlit as st
import cv2
import numpy as np
import pickle
import os
from deepface import DeepFace
from streamlit_webrtc import webrtc_streamer, VideoTransformerBase

# --- SETUP AWAL ---
# Path file database
DB_FILE = 'database_wajah.pkl'
# Ambang batas kemiripan (makin kecil makin ketat/akurat). 
# Untuk model VGG-Face (default deepface), 0.40 - 0.50 adalah angka bagus.
THRESHOLD = 0.50 

# --- FUNGSI UTILITY ---
def load_database():
    """Memuat database wajah yang sudah terdaftar."""
    if not os.path.exists(DB_FILE):
        return {}
    with open(DB_FILE, 'rb') as f:
        try:
            data = pickle.load(f)
            return data
        except:
            return {}

def save_database(db_data):
    """Menyimpan database wajah ke file."""
    with open(DB_FILE, 'wb') as f:
        pickle.dump(db_data, f)

# Fungsi untuk mendapatkan embedding wajah (vector angka unik)
def get_embedding(img_array):
    """
    Mengubah gambar wajah menjadi kode angka unik (embedding).
    Menggunakan DeepFace (Model VGG-Face) yang robust.
    """
    try:
        # DeepFace.represent mengembalikan list. Kita ambil embedding pertama.
        # enforce_detection=True memastikan hanya memproses jika ada wajah
        results = DeepFace.represent(img_array, model_name="VGG-Face", enforce_detection=True)
        if len(results) > 0:
            return results[0]["embedding"]
    except Exception as e:
        # Jika wajah tidak terdeteksi
        return None
    return None

def find_match(target_embedding, database):
    """
    Mencari pemilik embedding di database menggunakan Cosine Similarity.
    """
    if not database:
        return "Unknown"
    
    min_dist = 100 # Inisialisasi jarak max
    identity = "Unknown"
    
    from scipy.spatial.distance import cosine

    for name, db_embedding in database.items():
        # Hitung jarak cosinus (makin dekat 0, makin mirip)
        dist = cosine(target_embedding, db_embedding)
        
        if dist < min_dist:
            min_dist = dist
            if dist <= THRESHOLD:
                identity = name
    
    return identity

# --- PROCESSOR REALTIME (WEBTRC) ---
class FaceRecProcessor(VideoTransformerBase):
    def __init__(self):
        self.database = load_database()
        # Variabel untuk frame skipping agar video tidak patah-patah
        self.frame_count = 0 
        self.process_every_n_frames = 5  # Hanya proses 1 dari 5 frame
        self.last_results = [] # Menyimpan hasil deteksi terakhir

    def transform(self, frame):
        # Convert format gambar dari WebRTC ke OpenCV
        img = frame.to_ndarray(format="bgr24")
        
        self.frame_count += 1
        
        # PROSES DETEKSI HANYA DILAKUKAN BEBERAPA FRAME SEKALI
        if self.frame_count % self.process_every_n_frames == 0:
            
            # Kita gunakan haar cascade dari opencv untuk deteksi area wajah
            # agar video REALTIME lancar. DeepFace deteksinya berat kalau per frame.
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
            
            # Deteksi kotak wajah
            faces = face_cascade.detectMultiScale(gray, 1.1, 4)
            
            new_results = []
            
            for (x, y, w, h) in faces:
                # Potong wajah
                face_img = img[y:y+h, x:x+w]
                
                # Proses pengenalan nama dengan DeepFace (hanya pada area yang dipotong)
                # Kita tidak pakai detect faces deepface full frame karena lambat
                try:
                    embedding = get_embedding(face_img)
                    if embedding:
                        name = find_match(embedding, self.database)
                    else:
                        name = "Unknown"
                except:
                    name = "Unknown"
                
                new_results.append((x, y, w, h, name))
                
            self.last_results = new_results
        
        # GAMBAR KOTAK & NAMA BERDASARKAN HASIL TERAKHIR
        # (Teknik ini membuat tampilan video tetap smooth meski proses berat)
        for (x, y, w, h, name) in self.last_results:
            # Warna kotak: Hijau kalau dikenal, Merah kalau Unknown
            color = (0, 255, 0) if name != "Unknown" else (0, 0, 255)
            
            cv2.rectangle(img, (x, y), (x+w, y+h), color, 2)
            
            # Label background
            cv2.rectangle(img, (x, y-30), (x+w, y), color, cv2.FILLED)
            cv2.putText(img, name, (x+5, y-10), cv2.FONT_HERSHEY_DUPLEX, 0.7, (255, 255, 255), 1)

        return img

# --- APLIKASI UTAMA (UI) ---
st.set_page_config(page_title="Deep Learning Face Rec", page_icon="🕵️", layout="centered")

st.title("🕵️ Sistem Absensi Cerdas (DeepFace)")
st.caption("Solusi Tanpa CMake / Dlib - Mudah diinstall & Upload")

menu = st.sidebar.selectbox("Pilih Mode", ["🏠 Halaman Depan", "📝 Daftar Wajah Baru", "🎥 Absensi Realtime"])

if menu == "🏠 Halaman Depan":
    st.image("https://github.com/serengil/deepface/raw/master/icon/deepface-icon-labeled.png", width=300)
    st.markdown("""
    ### Selamat Datang
    Aplikasi ini menggunakan teknologi **Deep Learning (VGG-Face)** yang jauh lebih akurat daripada metode konvensional.
    
    **Cara Penggunaan:**
    1. Masuk ke menu **Daftar Wajah Baru**.
    2. Upload foto diri Anda (pastikan wajah terlihat jelas & sendiri).
    3. Masuk ke menu **Absensi Realtime** untuk mencoba deteksi kamera.
    """)
    
    db = load_database()
    st.info(f"Jumlah orang dalam database: {len(db)} orang")

elif menu == "📝 Daftar Wajah Baru":
    st.header("Registrasi Wajah")
    st.warning("⚠️ Proses ini membutuhkan waktu beberapa detik untuk mengekstrak fitur wajah.")
    
    name_input = st.text_input("Nama Lengkap:", placeholder="Contoh: Budi Santoso")
    uploaded_file = st.file_uploader("Upload Foto (.jpg, .png)", type=['jpg', 'jpeg', 'png'])
    
    if st.button("Daftarkan Wajah"):
        if not name_input or not uploaded_file:
            st.error("Nama dan Foto wajib diisi!")
        else:
            with st.spinner("🔍 Sedang menganalisis wajah... (Downloading model pertama kali mungkin lama)"):
                try:
                    # Baca file gambar ke array OpenCV
                    file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
                    image = cv2.imdecode(file_bytes, 1)
                    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB) # Deepface butuh RGB
                    
                    # Buat Embedding
                    emb = get_embedding(image_rgb)
                    
                    if emb:
                        # Simpan
                        db = load_database()
                        db[name_input] = emb
                        save_database(db)
                        st.success(f"✅ Berhasil! Wajah **{name_input}** telah tersimpan di sistem.")
                        st.balloons()
                    else:
                        st.error("❌ Wajah tidak terdeteksi dalam foto. Mohon gunakan foto yang lebih jelas (pas foto).")
                
                except Exception as e:
                    st.error(f"Terjadi error sistem: {str(e)}")

elif menu == "🎥 Absensi Realtime":
    st.header("Kamera Absensi")
    st.write("Jika di Streamlit Cloud, pastikan Anda mengizinkan akses kamera browser.")
    
    db = load_database()
    if len(db) == 0:
        st.error("⚠️ Database kosong! Silakan daftar dulu di menu Registrasi.")
    else:
        st.success("Sistem Siap.")
        # Jalankan WEBRTC
        webrtc_streamer(
            key="deepface-stream",
            video_transformer_factory=FaceRecProcessor,
            rtc_configuration={
                "iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]
            },
            media_stream_constraints={"video": True, "audio": False}
        )

# --- CLEANUP (OPTIONAL) ---
# Kode ini menjaga folder tetap bersih jika diperlukan