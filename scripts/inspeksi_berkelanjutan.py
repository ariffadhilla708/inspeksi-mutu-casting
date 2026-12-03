"""
Inspeksi berkelanjutan: memeriksa citra produk cor yang terus masuk ke sebuah folder.

Tiga perintah:
  1. latih     : melatih Random Forest dari folder train, lalu menyimpan model ke file.
  2. pantau    : memantau folder "masuk". Setiap citra baru langsung diperiksa,
                 dipindah ke folder lolos / tolak / periksa_manual, dan dicatat ke log CSV.
  3. simulasi  : meniru lini produksi dengan menyalin citra uji satu per satu
                 ke folder "masuk" dengan jeda tertentu.

Contoh pemakaian (jalankan di dua terminal):
  python inspeksi_berkelanjutan.py latih    --data casting_data
  python inspeksi_berkelanjutan.py pantau   --kerja inspeksi
  python inspeksi_berkelanjutan.py simulasi --sumber casting_data/test --kerja inspeksi --jeda 1
"""
import argparse, csv, os, random, shutil, time
from datetime import datetime

import cv2
import joblib
import numpy as np
from skimage.feature import hog, local_binary_pattern
from sklearn.ensemble import RandomForestClassifier

SIZE = 128
BATAS_LOLOS, BATAS_TOLAK = 0.30, 0.70   # zona ragu: 0,30 sampai 0,70 dikirim ke inspektur
EKSTENSI = (".jpg", ".jpeg", ".png", ".bmp")


def baca(path):
    g = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if g is None:
        return None
    return cv2.resize(g, (SIZE, SIZE), interpolation=cv2.INTER_AREA)


def fitur(g):
    """Sama persis dengan fitur di notebook: HOG + LBP dua skala + histogram intensitas."""
    h = hog(g, orientations=9, pixels_per_cell=(16, 16), cells_per_block=(2, 2), block_norm="L2-Hys")
    l1 = np.histogram(local_binary_pattern(g, 8, 1, "uniform"), bins=10, range=(0, 10), density=True)[0]
    l2 = np.histogram(local_binary_pattern(g, 16, 2, "uniform"), bins=18, range=(0, 18), density=True)[0]
    it = np.histogram(g, bins=32, range=(0, 256), density=True)[0] * 8
    return np.concatenate([h, l1, l2, it]).astype(np.float32)


def latih(args):
    X, y = [], []
    for label, kelas in enumerate(["ok_front", "def_front"]):
        d = os.path.join(args.data, "train", kelas)
        for f in sorted(os.listdir(d)):
            g = baca(os.path.join(d, f))
            if g is not None:
                X.append(fitur(g)); y.append(label)
    print(f"Melatih Random Forest dengan {len(X)} citra ...")
    rf = RandomForestClassifier(n_estimators=300, n_jobs=-1, random_state=42).fit(np.array(X), np.array(y))
    joblib.dump(rf, args.model)
    print("Model disimpan ke", args.model)


def siapkan_folder(kerja):
    for sub in ["masuk", "lolos", "tolak", "periksa_manual"]:
        os.makedirs(os.path.join(kerja, sub), exist_ok=True)


def pantau(args):
    rf = joblib.load(args.model)
    siapkan_folder(args.kerja)
    masuk = os.path.join(args.kerja, "masuk")
    log = os.path.join(args.kerja, "log_inspeksi.csv")
    baru = not os.path.exists(log)
    hitung = {"lolos": 0, "tolak": 0, "periksa_manual": 0}
    print(f"Memantau folder {masuk} (tekan Ctrl+C untuk berhenti) ...")
    with open(log, "a", newline="") as fh:
        w = csv.writer(fh)
        if baru:
            w.writerow(["waktu", "file", "peluang_cacat", "keputusan", "kecerahan_rata2"])
        try:
            while True:
                files = sorted(f for f in os.listdir(masuk) if f.lower().endswith(EKSTENSI))
                for f in files:
                    path = os.path.join(masuk, f)
                    time.sleep(0.2)                      # beri waktu file selesai disalin
                    g = baca(path)
                    if g is None:
                        continue
                    p = float(rf.predict_proba(fitur(g)[None])[0, 1])
                    if p < BATAS_LOLOS:
                        keputusan = "lolos"
                    elif p > BATAS_TOLAK:
                        keputusan = "tolak"
                    else:
                        keputusan = "periksa_manual"
                    shutil.move(path, os.path.join(args.kerja, keputusan, f))
                    terang = float(g.mean())
                    w.writerow([datetime.now().isoformat(timespec="seconds"), f, round(p, 3), keputusan, round(terang, 1)])
                    fh.flush()
                    hitung[keputusan] += 1
                    peringatan = "  << kecerahan di luar kebiasaan, cek lampu/kamera" if not (125 <= terang <= 165) else ""
                    print(f"{f:28s} peluang cacat {p:.2f} -> {keputusan.upper():15s}{peringatan}")
                if args.sekali and not files:
                    break
                time.sleep(args.interval)
        except KeyboardInterrupt:
            pass
    total = sum(hitung.values())
    print("\nRingkasan:", hitung, "| total", total)


def simulasi(args):
    siapkan_folder(args.kerja)
    files = [os.path.join(dp, f) for dp, _, fs in os.walk(args.sumber) for f in fs if f.lower().endswith(EKSTENSI)]
    random.Random(0).shuffle(files)
    files = files[: args.jumlah] if args.jumlah else files
    print(f"Mengirim {len(files)} citra ke {args.kerja}/masuk, jeda {args.jeda} detik ...")
    for i, src in enumerate(files, 1):
        kelas = os.path.basename(os.path.dirname(src))      # ok_front / def_front, untuk dicek nanti
        shutil.copy(src, os.path.join(args.kerja, "masuk", f"{i:05d}_{kelas}_{os.path.basename(src)}"))
        time.sleep(args.jeda)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("perintah", choices=["latih", "pantau", "simulasi"])
    ap.add_argument("--data", default="casting_data", help="folder berisi train/ dan test/")
    ap.add_argument("--model", default="model_rf_casting.joblib")
    ap.add_argument("--kerja", default="inspeksi", help="folder kerja (masuk, lolos, tolak, periksa_manual)")
    ap.add_argument("--interval", type=float, default=1.0, help="jeda cek folder (detik)")
    ap.add_argument("--sekali", action="store_true", help="berhenti saat folder masuk kosong")
    ap.add_argument("--sumber", help="folder citra untuk simulasi")
    ap.add_argument("--jeda", type=float, default=1.0)
    ap.add_argument("--jumlah", type=int, default=0, help="jumlah citra simulasi (0 = semua)")
    a = ap.parse_args()
    {"latih": latih, "pantau": pantau, "simulasi": simulasi}[a.perintah](a)
