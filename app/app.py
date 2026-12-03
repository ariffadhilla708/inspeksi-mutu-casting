"""
Website lokal: Inspeksi Mutu Otomatis Produk Cor (impeller pompa celup)

Cara menjalankan (dari folder utama repository):
    pip install -r app/requirements.txt
    streamlit run app/app.py
Browser akan terbuka di http://localhost:8501
"""
import io, os

import cv2
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from skimage.feature import hog, local_binary_pattern
from sklearn.ensemble import RandomForestClassifier

SIZE = 128
MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "model_rf_casting.joblib")
WARNA = {"LOLOS": "#2E7D6B", "PERIKSA MANUAL": "#E8702A", "TOLAK": "#C0392B"}

st.set_page_config(page_title="Inspeksi Mutu Produk Cor", page_icon="⚙️", layout="wide")


# ---------- fungsi inti (sama dengan notebook) ----------
def praproses(gray):
    return cv2.resize(gray, (SIZE, SIZE), interpolation=cv2.INTER_AREA)


def fitur(g):
    h = hog(g, orientations=9, pixels_per_cell=(16, 16), cells_per_block=(2, 2), block_norm="L2-Hys")
    l1 = np.histogram(local_binary_pattern(g, 8, 1, "uniform"), bins=10, range=(0, 10), density=True)[0]
    l2 = np.histogram(local_binary_pattern(g, 16, 2, "uniform"), bins=18, range=(0, 18), density=True)[0]
    it = np.histogram(g, bins=32, range=(0, 256), density=True)[0] * 8
    return np.concatenate([h, l1, l2, it]).astype(np.float32)


@st.cache_resource
def muat_model(path, mtime):
    return joblib.load(path)


META_PATH = MODEL_PATH.replace(".joblib", "_info.json")
KELAS = {"ok_front": 0, "def_front": 1}


def latih_dari_daftar(sumber, progress):
    """sumber: list of (fungsi_baca_bytes, label). Melatih Random Forest lalu menyimpannya."""
    X, y = [], []
    for i, (baca, lab) in enumerate(sumber):
        g = cv2.imdecode(np.frombuffer(baca(), np.uint8), cv2.IMREAD_GRAYSCALE)
        if g is not None:
            X.append(fitur(praproses(g))); y.append(lab)
        if i % 200 == 0:
            progress.progress(i / len(sumber), text=f"Mengekstrak fitur citra latih {i:,} dari {len(sumber):,} ...")
    progress.progress(1.0, text="Melatih Random Forest ...")
    rf = RandomForestClassifier(n_estimators=300, n_jobs=-1, random_state=42).fit(np.array(X), np.array(y))
    joblib.dump(rf, MODEL_PATH)
    info = dict(sumber="dilatih ulang di aplikasi", baik=int(y.count(0)), cacat=int(y.count(1)),
                waktu=pd.Timestamp.now().strftime("%d-%m-%Y %H:%M"))
    pd.Series(info).to_json(META_PATH)
    return info


def label_dari_path(nama):
    """'train/ok_front/a.jpg' -> 0, 'train/def_front/b.jpg' -> 1, selain itu None."""
    for bagian in nama.replace("\\", "/").split("/"):
        if bagian in KELAS:
            return KELAS[bagian]
    return None


# ---------- sidebar ----------
st.sidebar.header("Pengaturan")
if os.path.exists(MODEL_PATH):
    if os.path.exists(META_PATH):
        info = pd.read_json(META_PATH, typ="series")
        st.sidebar.success(f"Model siap: Random Forest (HOG + LBP), {info.sumber} pada {info.waktu} "
                           f"dengan {info.baik + info.cacat:,} citra ({info.baik:,} baik, {info.cacat:,} cacat).")
    else:
        st.sidebar.success("Model siap: Random Forest (HOG + LBP), model bawaan yang dilatih dengan 6.633 citra latih resmi.")
else:
    st.sidebar.warning("Model belum ada. Latih dulu di bawah ini.")

with st.sidebar.expander("Latih ulang model dengan data latih", expanded=not os.path.exists(MODEL_PATH)):
    tab_up, tab_lokal = st.tabs(["Upload folder train", "Folder di komputer ini"])
    with tab_up:
        st.caption("Klik Browse, lalu pilih folder **train** (yang berisi subfolder ok_front dan def_front). "
                   "Semua gambar di dalamnya ikut ter-upload. Untuk 6.633 gambar, upload butuh beberapa menit.")
        up_train = st.file_uploader("Folder train", type=["jpg", "jpeg", "png", "bmp"],
                                    accept_multiple_files="directory", key="up_train")
        if up_train:
            berlabel = [(f, label_dari_path(f.name)) for f in up_train]
            berlabel = [(f, lab) for f, lab in berlabel if lab is not None]
            n_ok = sum(1 for _, lab in berlabel if lab == 0); n_def = len(berlabel) - n_ok
            st.write(f"Terbaca: **{n_ok:,}** gambar baik (ok_front), **{n_def:,}** gambar cacat (def_front).")
            if n_ok == 0 or n_def == 0:
                st.error("Harus ada gambar di subfolder ok_front dan def_front.")
            elif st.button("Latih model dari folder yang di-upload"):
                info = latih_dari_daftar([(f.getvalue, lab) for f, lab in berlabel], st.progress(0.0))
                st.success(f"Model dilatih dengan {info['baik'] + info['cacat']:,} citra dan langsung dipakai.")
                st.rerun()
    with tab_lokal:
        st.caption("Hanya untuk aplikasi yang dijalankan di komputer sendiri.")
        train_dir = st.text_input("Lokasi folder train (berisi ok_front dan def_front)", value="data/casting_data/train")
        if st.button("Latih model dari folder lokal"):
            if not all(os.path.isdir(os.path.join(train_dir, k)) for k in KELAS):
                st.error("Folder tidak valid. Harus berisi subfolder ok_front dan def_front.")
            else:
                sumber = []
                for k, lab in KELAS.items():
                    for f in sorted(os.listdir(os.path.join(train_dir, k))):
                        p = os.path.join(train_dir, k, f)
                        sumber.append(((lambda p=p: open(p, "rb").read()), lab))
                info = latih_dari_daftar(sumber, st.progress(0.0))
                st.success(f"Model dilatih dengan {info['baik'] + info['cacat']:,} citra dan disimpan.")
                st.rerun()
    st.caption("Catatan: di versi online, model hasil latih ulang hilang saat aplikasi dimulai ulang, "
               "lalu kembali ke model bawaan.")

st.sidebar.subheader("Zona keputusan")
batas = st.sidebar.slider("Peluang cacat: batas LOLOS dan batas TOLAK", 0.0, 1.0, (0.30, 0.70), 0.05)
st.sidebar.caption(f"Di bawah {batas[0]:.2f}: LOLOS  \n{batas[0]:.2f} sampai {batas[1]:.2f}: PERIKSA MANUAL  \nDi atas {batas[1]:.2f}: TOLAK")

# ---------- halaman utama ----------
st.title("Inspeksi Mutu Otomatis Produk Cor")
st.write("Upload foto tampak atas **impeller pompa celup** (boleh satu atau banyak file). "
         "Model memberi peluang cacat dan keputusan untuk setiap produk.")

if not os.path.exists(MODEL_PATH):
    st.info("Latih model terlebih dahulu lewat panel di sebelah kiri, atau taruh file model_rf_casting.joblib di folder yang sama dengan app.py.")
    st.stop()
model = muat_model(MODEL_PATH, os.path.getmtime(MODEL_PATH))

class GambarContoh:
    """Meniru file hasil upload, untuk gambar contoh di folder app/contoh."""
    def __init__(self, path):
        self.name = os.path.basename(path)
        self._path = path
    def getvalue(self):
        with open(self._path, "rb") as fh:
            return fh.read()

CONTOH_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "contoh")
files = st.file_uploader("Pilih gambar", type=["jpg", "jpeg", "png", "bmp"], accept_multiple_files=True)
if os.path.isdir(CONTOH_DIR):
    pakai_contoh = st.toggle("Belum punya gambar? Coba dengan 6 gambar contoh dari data uji")
    if pakai_contoh and not files:
        files = [GambarContoh(os.path.join(CONTOH_DIR, f)) for f in sorted(os.listdir(CONTOH_DIR))
                 if f.lower().endswith((".jpg", ".jpeg", ".png", ".bmp"))]
if not files:
    st.stop()

rows = []
for f in files:
    data = np.frombuffer(f.getvalue(), np.uint8)
    gray = cv2.imdecode(data, cv2.IMREAD_GRAYSCALE)
    if gray is None:
        st.warning(f"{f.name} tidak bisa dibaca."); continue
    g = praproses(gray)
    p = float(model.predict_proba(fitur(g)[None])[0, 1])
    kep = "LOLOS" if p < batas[0] else ("TOLAK" if p > batas[1] else "PERIKSA MANUAL")
    rows.append(dict(file=f.name, peluang_cacat=round(p, 3), keputusan=kep,
                     kecerahan=round(float(g.mean()), 1), _img=gray))

hasil = pd.DataFrame(rows)
c1, c2, c3, c4 = st.columns(4)
c1.metric("Diperiksa", len(hasil))
for col, k in zip([c2, c3, c4], ["LOLOS", "PERIKSA MANUAL", "TOLAK"]):
    col.metric(k.title(), int((hasil.keputusan == k).sum()))

luar = hasil[(hasil.kecerahan < 125) | (hasil.kecerahan > 165)]
if len(luar):
    st.warning(f"{len(luar)} gambar punya kecerahan di luar kebiasaan (normal sekitar 125 sampai 165). "
               "Cek lampu atau kamera, karena model peka terhadap perubahan cahaya.")

st.subheader("Hasil per gambar")
kol = st.columns(4)
for i, r in hasil.iterrows():
    with kol[i % 4]:
        st.image(r["_img"], width="stretch", clamp=True)
        st.markdown(f"<div style='background:{WARNA[r.keputusan]};color:white;padding:4px 8px;border-radius:6px;"
                    f"text-align:center;font-weight:600'>{r.keputusan}</div>", unsafe_allow_html=True)
        st.progress(r.peluang_cacat, text=f"Peluang cacat {r.peluang_cacat:.2f}")
        st.caption(r.file)

st.subheader("Tabel hasil")
tabel = hasil.drop(columns="_img")
st.dataframe(tabel, width="stretch", hide_index=True)
st.download_button("Unduh hasil (CSV)", tabel.to_csv(index=False).encode(), "hasil_inspeksi.csv", "text/csv")
