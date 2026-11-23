# ======================================================================
# 7e. PEMBANDING NON-CNN - VERSI MANDIRI (bisa langsung dijalankan di kernel baru)
# Bagian awal = analisis lengkap dengan model beku dan LODO CNN DIMATIKAN (hasilnya sudah ada),
# hanya untuk memuat data dan fungsi. Bagian akhir = pembanding non-CNN (Reviewer 2, poin 4).
# ======================================================================
# ======================================================================
# # Analisis Eksperimen R2 (revisi IJIES 20267306)
# Data dari skrip rekam "6. record data R2" (GUI atau teks). Notebook ini:
# 1. membaca semua rekaman di `DATA_ROOT` (folder yang namanya diawali `_`, mis. `_ujicoba_D01...`, dilewati);
# 2. kontrol kualitas per rekaman (jumlah frame, piksel < 25 °C, drift BG→BGE);
# 3. analisis fisik dari suhu mentah: rata-rata tiap area filter, selisih C/H/S terhadap background
#    yang dikoreksi drift, dan pemeriksaan pola konfigurasi (L0 vs NF vs R180);
# 4. uji **model beku** (`final_model_fixed_epoch.keras`) pada data baru, dua referensi background;
# 5. **leave-one-day-out**: CNN dengan arsitektur, augmentasi, dan 4 epoch yang sama dengan naskah,
#    dilatih ulang tanpa hari uji, lalu diuji per konfigurasi (L0 / NF / R180).
#    Bila baru ada satu hari, otomatis memakai leave-one-session-out (hasilnya hanya untuk pengecekan).
#
# Jalankan sel dari atas ke bawah. Semua hasil tersimpan di `OUT_DIR`.

# ======================= PENGATURAN =======================
from pathlib import Path

DATA_ROOT = Path("data/multiday")   # folder hasil perekaman (lihat README)
MODEL_PATH = Path("models/final_model_fixed_epoch.keras")
ORIG_BACKGROUND_DIR = Path("data/main_dataset/Background")   # background dataset utama
OUT_DIR = DATA_ROOT / "_hasil_analisis"

MIN_FRAMES = 100          # rekaman dengan frame lebih sedikit dianggap tidak lengkap
FINAL_EPOCHS = 4          # sama dengan model final di naskah
BATCH_SIZE = 32
LEARNING_RATE = 1e-3
SEEDS = [42, 7, 123]       # 3 seed untuk melihat kestabilan; [42] untuk uji cepat
JALANKAN_MODEL_BEKU = False
JALANKAN_LODO = False                    # LODO dengan model dilatih pada L0, diuji pada L0/NF/R180
JALANKAN_LODO_PER_KONFIGURASI = False    # LODO latih-uji konfigurasi sama (L0->L0, NF->NF, R180->R180)
JALANKAN_KOREKSI_GESER = False          # uji model beku setelah koreksi pergeseran posisi (opsional)
# Rentang suhu untuk membuat ulang data 0-255 dari suhu mentah, KHUSUS analisis data baru (LODO).
# Ditetapkan sebelum melihat hasil dan dipakai sama untuk semua hari. None = pakai CSV rekaman (25-50 °C).
# Model beku SELALU memakai CSV rekaman 25-50 °C (sama dengan dataset utama).
SKALA_ANALISIS = (20.0, 50.0)

# area filter (indeks 0-based, sama dengan REGIONS di pipeline utama)
REGIONS = {"F1": (2, 11, 2, 14), "F2": (2, 11, 18, 30), "F3": (13, 22, 2, 14), "F4": (13, 22, 18, 30)}
PERMUTASI = {  # kemungkinan pemetaan posisi area setelah filter dipindah/diputar
    "identitas": {"F1": "F1", "F2": "F2", "F3": "F3", "F4": "F4"},
    "tukar kiri-kanan": {"F1": "F2", "F2": "F1", "F3": "F4", "F4": "F3"},
    "tukar atas-bawah": {"F1": "F3", "F3": "F1", "F2": "F4", "F4": "F2"},
    "tukar diagonal (rotasi 180)": {"F1": "F4", "F4": "F1", "F2": "F3", "F3": "F2"},
}

# ======================= FUNGSI BACA DATA =======================
import os, re, glob, json, datetime as dt
import numpy as np
import pandas as pd

NAME_RE = re.compile(r"^D(\d{2})_S(\d{2})_(L0|NF|R180)_(BG|BGE|C|H|S)_R(\d+)$")
OUT_DIR.mkdir(parents=True, exist_ok=True)
(OUT_DIR / "cache").mkdir(exist_ok=True)


def read_csv_frame(p):
    return np.loadtxt(p, delimiter=",", dtype=np.float32).reshape(24, 32)


def frame_files(folder):
    return sorted(glob.glob(os.path.join(str(folder), "*_F[0-9][0-9][0-9][0-9].csv")))


def baca_logbook(day_dir):
    rows = []
    for lb in day_dir.glob("logbook_D*.csv"):
        df = pd.read_csv(lb, dtype=str).fillna("")
        df["rekaman"] = df["folder"].str.replace("/", "\\").str.split("\\").str[-1]
        rows.append(df)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(columns=["rekaman"])


def scan(root):
    recs = []
    for day_dir in sorted(p for p in root.iterdir() if p.is_dir() and re.match(r"^D\d{2}_", p.name)):
        lb = baca_logbook(day_dir).set_index("rekaman")
        for sess_dir in sorted(p for p in day_dir.iterdir() if p.is_dir() and re.match(r"^S\d{2}_", p.name)):
            for rec_dir in sorted(p for p in sess_dir.iterdir() if p.is_dir() and NAME_RE.match(p.name)):
                h, s, cfg, kond, ul = NAME_RE.match(rec_dir.name).groups()
                ts_path = sess_dir / f"{rec_dir.name}_timestamps.csv"
                t0 = None
                if ts_path.exists():
                    try:
                        t0 = pd.to_datetime(pd.read_csv(ts_path, nrows=1)["waktu_iso"].iloc[0])
                    except Exception:
                        pass
                info = lb.loc[rec_dir.name] if rec_dir.name in lb.index else {}
                catatan = str(info.get("catatan", "")) if len(info) else ""
                n = len(frame_files(rec_dir))
                recs.append(dict(rekaman=rec_dir.name, tanggal=day_dir.name.split("_", 1)[1], hari=int(h), sesi=int(s),
                                 konfigurasi=cfg, kondisi=kond, ulangan=int(ul), n_frame=n, waktu_mulai=t0,
                                 dihentikan=("dihentikan" in catatan) or n < MIN_FRAMES, catatan=catatan,
                                 suhu=info.get("suhu_C", "") if len(info) else "", RH=info.get("RH_persen", "") if len(info) else "",
                                 angin=info.get("angin", "") if len(info) else "",
                                 berat_tabung=info.get("berat_tabung_g", "") if len(info) else "",
                                 dir8=str(rec_dir), dirraw=str(sess_dir / "raw_temp" / rec_dir.name)))
    df = pd.DataFrame(recs)
    if df.empty:
        raise RuntimeError(f"Tidak ada rekaman di {root}")
    df["sesi_id"] = df.apply(lambda r: f"D{r.hari:02d}_S{r.sesi:02d}", axis=1)
    return df


def muat(rec, jenis="8bit"):
    """Semua frame satu rekaman -> array (n, 24, 32). Disimpan di cache supaya pemanggilan kedua cepat.
    jenis: "8bit" = CSV rekaman (25-50 °C), "raw" = suhu mentah (°C),
           "skala" = 0-255 dibuat ulang dari suhu mentah dengan SKALA_ANALISIS."""
    if jenis == "skala":
        if SKALA_ANALISIS is None:
            return muat(rec, "8bit")
        lo, hi = SKALA_ANALISIS
        raw = muat(rec, "raw")
        return np.round((np.clip(raw, lo, hi) - lo) * 255.0 / (hi - lo)).astype(np.float32)
    cache = OUT_DIR / "cache" / f"{rec['rekaman']}_{jenis}.npy"
    folder = rec["dir8"] if jenis == "8bit" else rec["dirraw"]
    files = frame_files(folder)
    if cache.exists():
        a = np.load(cache)
        if len(a) == len(files):
            return a
    a = np.stack([read_csv_frame(f) for f in files]) if files else np.zeros((0, 24, 32), np.float32)
    np.save(cache, a)
    return a


rek = scan(DATA_ROOT)
pakai = rek[~rek.dihentikan].copy()
print(f"{len(rek)} rekaman ditemukan, {rek.dihentikan.sum()} tidak lengkap/dihentikan (tidak dipakai).")
print(pakai.groupby(["hari", "konfigurasi", "kondisi"]).size().unstack(fill_value=0))


def rekaman_bg(sesi_id, kondisi="BG"):
    """Rekaman BG (atau BGE) lengkap terakhir di sesi itu."""
    r = pakai[(pakai.sesi_id == sesi_id) & (pakai.kondisi == kondisi)].sort_values("ulangan")
    return r.iloc[-1] if len(r) else None


# ======================= 1. KONTROL KUALITAS =======================
mask_filter = np.zeros((24, 32), bool)
for r0, r1, c0, c1 in REGIONS.values():
    mask_filter[r0:r1, c0:c1] = True

qc = []
for _, r in rek.iterrows():
    raw = muat(r, "raw")
    row = dict(rekaman=r.rekaman, n_frame=r.n_frame, dipakai=not r.dihentikan, catatan=r.catatan)
    if len(raw):
        row.update(tmin=raw.min(), tmax=raw.max(), mean=raw.mean(),
                   persen_area_filter_bawah_25C=100 * (raw[:, mask_filter] < 25).mean(),
                   persen_semua_bawah_25C=100 * (raw < 25).mean())
        if SKALA_ANALISIS is not None:
            row[f"persen_area_filter_bawah_{SKALA_ANALISIS[0]:g}C"] = 100 * (raw[:, mask_filter] < SKALA_ANALISIS[0]).mean()
    qc.append(row)
qc = pd.DataFrame(qc)
qc.to_csv(OUT_DIR / "qc_rekaman.csv", index=False)
print(qc.round(2).to_string(index=False))
bad = qc[qc.dipakai & (qc.persen_area_filter_bawah_25C > 10)]
if len(bad):
    print(f"\nPERHATIAN: {len(bad)} rekaman dengan >10 % piksel area filter < 25 °C (menjadi 0 di CSV 0-255):")
    print(bad[["rekaman", "persen_area_filter_bawah_25C"]].round(1).to_string(index=False))

# ======================= 2. ANALISIS FISIK (suhu mentah) =======================
def region_means(a):
    m = a.mean(0)
    out = {k: float(m[r0:r1, c0:c1].mean()) for k, (r0, r1, c0, c1) in REGIONS.items()}
    out["luar"] = float(m[~mask_filter].mean())
    return out


rm = []
for _, r in pakai.iterrows():
    rm.append(dict(rekaman=r.rekaman, hari=r.hari, sesi_id=r.sesi_id, konfigurasi=r.konfigurasi, kondisi=r.kondisi,
                   ulangan=r.ulangan, waktu_mulai=r.waktu_mulai, **region_means(muat(r, "raw"))))
rm = pd.DataFrame(rm)
rm.to_csv(OUT_DIR / "region_means.csv", index=False)

KOL = ["F1", "F2", "F3", "F4", "luar"]
delta = []
for sid, g in rm.groupby("sesi_id"):
    bg, be = g[g.kondisi == "BG"], g[g.kondisi == "BGE"]
    if bg.empty:
        print(f"{sid}: tidak ada BG lengkap, dilewati"); continue
    bg = bg.sort_values("ulangan").iloc[-1]
    be = be.sort_values("ulangan").iloc[-1] if len(be) else None
    for _, x in g[g.kondisi.isin(["C", "H", "S"])].iterrows():
        if be is not None and pd.notna(x.waktu_mulai) and pd.notna(bg.waktu_mulai) and be.waktu_mulai != bg.waktu_mulai:
            w = (x.waktu_mulai - bg.waktu_mulai) / (be.waktu_mulai - bg.waktu_mulai)
            base = {k: (1 - w) * bg[k] + w * be[k] for k in KOL}
            metode = "BG-BGE interpolasi"
        else:
            base = {k: bg[k] for k in KOL}; metode = "BG saja"
        d = {f"d_{k}": x[k] - base[k] for k in KOL}
        d["d_filter_rata2"] = np.mean([d[f"d_{k}"] for k in REGIONS])
        d["drift_BG_BGE"] = (np.mean([be[k] - bg[k] for k in REGIONS]) if be is not None else np.nan)
        delta.append(dict(rekaman=x.rekaman, hari=x.hari, sesi_id=sid, konfigurasi=x.konfigurasi, kondisi=x.kondisi,
                          ulangan=x.ulangan, koreksi=metode, **d))
delta = pd.DataFrame(delta)
delta.to_csv(OUT_DIR / "delta_terhadap_background.csv", index=False)
print("Selisih terhadap background (°C, sudah dikoreksi drift):")
print(delta.round(2).to_string(index=False))
print("\nRingkasan rata-rata per konfigurasi dan kondisi (°C):")
ring = delta.groupby(["konfigurasi", "kondisi"])[[f"d_{k}" for k in KOL]].agg(["mean", "std", "count"])
print(ring.round(2).to_string())
ring.to_csv(OUT_DIR / "delta_ringkasan.csv")

# pola konfigurasi: apakah pola background dan pola respons HFC ikut berpindah saat filter diputar (R180)?
# Model: nilai area = komponen tetap pada posisi gambar + komponen elemen filter (ikut berpindah).
# (a) Background: selisih L0-R180 (dikurangi rata-rata) harus berpasangan berlawanan tanda menurut pertukaran
#     yang benar (diagonal: F1+F4 = 0 dan F2+F3 = 0). Residual kecil = cocok.
# (b) Respons HFC (ΔT saat H): pola R180 dibandingkan dengan pola L0 yang dipindah menurut tiap pemetaan.
PASANGAN = {"tukar diagonal (rotasi 180)": [("F1", "F4"), ("F2", "F3")], "tukar kiri-kanan": [("F1", "F2"), ("F3", "F4")],
            "tukar atas-bawah": [("F1", "F3"), ("F2", "F4")]}
fp = []
for h, g in rm[rm.kondisi == "BG"].groupby("hari"):
    v = {cfg: g[g.konfigurasi == cfg][list(REGIONS)].mean() for cfg in ("L0", "NF", "R180") if (g.konfigurasi == cfg).any()}
    row = {"hari": h}
    for cfg, s_ in v.items():
        row.update({f"{cfg}_{k}": s_[k] for k in REGIONS})
        row[f"{cfg}_rentang_antar_area"] = s_.max() - s_.min()
    if "L0" in v and "R180" in v:
        d = v["L0"] - v["R180"]; d = d - d.mean()
        row["BG_besar_perubahan_L0_R180"] = float(d.abs().mean())
        for nama, pr in PASANGAN.items():
            row[f"BG_residual_{nama}"] = float(np.mean([abs(d[a] + d[b]) for a, b in pr]))
        res = sorted((row[f"BG_residual_{n}"], n) for n in PASANGAN)
        row["BG_R180_paling_cocok"] = res[0][1] if (res[1][0] - res[0][0]) > 0.1 else "tidak dapat dibedakan"
    fp.append(row)
fp = pd.DataFrame(fp)
fp.to_csv(OUT_DIR / "pola_konfigurasi.csv", index=False)
print("\nPola background per konfigurasi (°C) dan kecocokan pertukaran L0 -> R180 (residual kecil = cocok):")
print(fp.round(2).T.to_string())

PEMETAAN = {"tetap (tidak ikut filter)": ["F1", "F2", "F3", "F4"], "tukar diagonal (rotasi 180)": ["F4", "F3", "F2", "F1"],
            "tukar kiri-kanan": ["F2", "F1", "F4", "F3"], "tukar atas-bawah": ["F3", "F4", "F1", "F2"]}
if len(delta) and {"L0", "R180"} <= set(delta.konfigurasi):
    Hp = delta[delta.kondisi == "H"].groupby("konfigurasi")[[f"d_{k}" for k in REGIONS]].mean()
    l0, r180 = Hp.loc["L0"], Hp.loc["R180"].values
    baris = []
    for nama, src in PEMETAAN.items():
        pr = np.array([l0[f"d_{k}"] for k in src])
        baris.append(dict(pemetaan=nama, korelasi=float(np.corrcoef(pr, r180)[0, 1]),
                          MAE=float(np.abs((pr - pr.mean()) - (r180 - r180.mean())).mean())))
    pola_h = pd.DataFrame(baris)
    pola_h.to_csv(OUT_DIR / "pola_respons_HFC_R180.csv", index=False)
    print("\nPola respons HFC per area (ΔT °C, rata-rata semua hari):")
    print(Hp.round(2).to_string())
    print("Apakah pola respons HFC pada R180 mengikuti perpindahan filter? (korelasi tinggi, MAE kecil = cocok)")
    print(pola_h.round(3).to_string(index=False))

# grafik selisih H/C/S per sesi
import matplotlib
import matplotlib.pyplot as plt
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"], "font.size": 9})
if len(delta):
    kond = ["C", "S", "H"]; warna = {"C": "#4C72B0", "S": "#8C8C8C", "H": "#C44E52"}
    sesi = sorted(delta.sesi_id.unique())
    fig, ax = plt.subplots(figsize=(min(12, max(6, 0.75 * len(sesi))), 3.2))
    x = np.arange(len(sesi)); w = 0.26
    for i, k in enumerate(kond):
        vals = [delta[(delta.sesi_id == s) & (delta.kondisi == k)]["d_filter_rata2"].mean() for s in sesi]
        ax.bar(x + (i - 1) * w, vals, w, label=k, color=warna[k])
    cfg_of = delta.drop_duplicates("sesi_id").set_index("sesi_id").konfigurasi
    ax.set_xticks(x); ax.set_xticklabels([f"{s}\n{cfg_of[s]}" for s in sesi], fontsize=7)
    ax.axhline(0, color="k", lw=0.6); ax.set_ylabel("ΔT area filter vs background (°C)")
    ax.legend(ncol=3, fontsize=8, frameon=False); ax.grid(axis="y", alpha=0.3)
    fig.tight_layout(); fig.savefig(OUT_DIR / "delta_per_sesi.png", dpi=300); plt.show()

# ======================= 3. MODEL BEKU (tanpa pelatihan ulang) =======================
LABEL = {"C": 0, "S": 0, "H": 1, "BG": 0, "BGE": 0}


def metrik(y, p):
    tp = int(((p == 1) & (y == 1)).sum()); tn = int(((p == 0) & (y == 0)).sum())
    fp_ = int(((p == 1) & (y == 0)).sum()); fn = int(((p == 0) & (y == 1)).sum())
    return {"n": len(y), "akurasi_%": 100 * (tp + tn) / max(len(y), 1),
            "sensitivitas_%": 100 * tp / max(tp + fn, 1) if (tp + fn) else np.nan,
            "spesifisitas_%": 100 * tn / max(tn + fp_, 1) if (tn + fp_) else np.nan,
            "TP": tp, "TN": tn, "FP": fp_, "FN": fn}


def simpan_tabel(nama_file, tabel):
    """Simpan beberapa tabel ke satu file Excel; bila openpyxl tidak ada, simpan sebagai CSV terpisah."""
    try:
        with pd.ExcelWriter(OUT_DIR / f"{nama_file}.xlsx") as xw:
            for sheet, df in tabel.items():
                df.to_excel(xw, sheet_name=sheet, index=False)
    except ImportError:
        for sheet, df in tabel.items():
            df.to_csv(OUT_DIR / f"{nama_file}_{sheet}.csv", index=False)


def ringkas(pred, kunci):
    rows = []
    for key, g in pred.groupby(kunci):
        key = key if isinstance(key, tuple) else (key,)
        r = dict(zip(kunci, key))
        ch = g[g.kondisi.isin(["C", "H"])]
        r.update(metrik(ch.y.values, ch.pred.values))
        s = g[g.kondisi == "S"]
        r["FP_gas_nontarget_S_%"] = 100 * s.pred.mean() if len(s) else np.nan
        b = g[g.kondisi.isin(["BG", "BGE"])]
        r["FP_background_%"] = 100 * b.pred.mean() if len(b) else np.nan
        rows.append(r)
    return pd.DataFrame(rows)


if JALANKAN_MODEL_BEKU:
    import tensorflow as tf
    model = tf.keras.models.load_model(MODEL_PATH)
    bg_files = sorted(glob.glob(str(ORIG_BACKGROUND_DIR / "*.csv")))
    bg_asli = np.mean([read_csv_frame(f) for f in bg_files], axis=0) if bg_files else None
    print(f"Referensi background asli: {len(bg_files)} frame")

    # orientasi: background L0 baru vs background asli (harus paling mirip tanpa dibalik)
    if bg_asli is not None:
        bl0 = [muat(rekaman_bg(s), "8bit").mean(0) for s in pakai[pakai.konfigurasi == "L0"].sesi_id.unique()
               if rekaman_bg(s) is not None]
        if bl0:
            b = np.mean(bl0, 0)
            def kor(u, v):
                u, v = u.ravel() - u.mean(), v.ravel() - v.mean(); return float(u @ v / (np.linalg.norm(u) * np.linalg.norm(v) + 1e-9))
            ori = {"normal": kor(b, bg_asli), "balik kiri-kanan": kor(b[:, ::-1], bg_asli),
                   "balik atas-bawah": kor(b[::-1], bg_asli), "rotasi 180": kor(b[::-1, ::-1], bg_asli)}
            print("Korelasi background L0 baru vs background asli:", {k: round(v, 3) for k, v in ori.items()})

    pred_all = []
    for _, r in pakai.iterrows():
        x = muat(r, "8bit")
        rb = rekaman_bg(r.sesi_id)
        strategi = {}
        if bg_asli is not None:
            strategi["A_background_asli"] = bg_asli
        if rb is not None:
            strategi["B_background_sesi"] = muat(rb, "8bit").mean(0)
        for nama, bgr in strategi.items():
            if r.kondisi == "BG" and nama == "B_background_sesi":
                continue   # BG sesi dipakai sebagai referensi, tidak diuji terhadap dirinya sendiri
            p = model.predict((x - bgr)[..., None], verbose=0)
            p1 = p[:, 1] if p.shape[1] > 1 else p[:, 0]
            pred_all.append(pd.DataFrame(dict(strategi=nama, rekaman=r.rekaman, hari=r.hari, sesi_id=r.sesi_id,
                                              konfigurasi=r.konfigurasi, kondisi=r.kondisi, frame=np.arange(1, len(x) + 1),
                                              p_HFC=p1, pred=(p1 >= 0.5).astype(int), y=LABEL[r.kondisi])))
    pred_beku = pd.concat(pred_all, ignore_index=True)
    pred_beku.to_csv(OUT_DIR / "model_beku_prediksi.csv", index=False)
    mb_cfg = ringkas(pred_beku, ["strategi", "konfigurasi"])
    mb_hari = ringkas(pred_beku, ["strategi", "hari", "konfigurasi"])
    mb_sesi = ringkas(pred_beku, ["strategi", "sesi_id", "konfigurasi"])
    simpan_tabel("model_beku_metrik", {"per_konfigurasi": mb_cfg, "per_hari": mb_hari, "per_sesi": mb_sesi})
    print("Model beku, per konfigurasi (C vs H; FP = persentase frame S/background yang diprediksi HFC):")
    print(mb_cfg.round(1).to_string(index=False))

# ======================= 4. LEAVE-ONE-DAY-OUT (CNN dilatih ulang, arsitektur dan 4 epoch sama dengan naskah) =======================
def variants(raw):
    import cv2
    raw = np.clip(raw, 0, 255).astype(np.uint8); h, w = raw.shape
    center = (w // 2, h // 2)
    def rot(angle):
        m = cv2.getRotationMatrix2D(center, angle, 1.0)
        return cv2.warpAffine(raw, m, (w, h), borderMode=cv2.BORDER_REFLECT)
    nw, nh = int(w / 1.1), int(h / 1.1); x0, y0 = w // 2 - nw // 2, h // 2 - nh // 2
    zoom = cv2.resize(raw[y0:y0 + nh, x0:x0 + nw], (w, h), interpolation=cv2.INTER_LINEAR)
    return [raw, rot(5), rot(-5), np.clip(raw.astype(np.int16) + 15, 0, 255).astype(np.uint8),
            np.clip(raw.astype(np.int16) - 15, 0, 255).astype(np.uint8), zoom, cv2.GaussianBlur(raw, (3, 3), 0)]


def cnn_model():
    import tensorflow as tf
    from tensorflow.keras import Sequential
    from tensorflow.keras.layers import Input, Conv2D, BatchNormalization, MaxPooling2D, Flatten, Dense, Dropout
    m = Sequential([Input((24, 32, 1)), Conv2D(32, 3, activation="relu", padding="same"), BatchNormalization(), MaxPooling2D(2),
                    Conv2D(64, 3, activation="relu", padding="same"), BatchNormalization(), MaxPooling2D(2),
                    Conv2D(128, 3, activation="relu", padding="same"), BatchNormalization(), MaxPooling2D(2),
                    Flatten(), Dense(128, activation="relu"), Dropout(.5), Dense(2, activation="softmax")])
    m.compile(tf.keras.optimizers.Adam(LEARNING_RATE), "categorical_crossentropy", metrics=["accuracy"])
    return m


def kumpulkan(rows, augment=False):
    X, y, meta = [], [], []
    for _, r in rows.iterrows():
        rb = rekaman_bg(r.sesi_id)
        if rb is None:
            continue
        bg = muat(rb, "skala").mean(0)
        x = muat(r, "skala")
        for i, f in enumerate(x):
            for v in (variants(f) if augment else [f]):
                X.append(v.astype(np.float32) - bg); y.append(LABEL[r.kondisi])
                meta.append((r.rekaman, r.hari, r.sesi_id, r.konfigurasi, r.kondisi, i + 1))
    return (np.asarray(X, np.float32)[..., None], np.asarray(y, int),
            pd.DataFrame(meta, columns=["rekaman", "hari", "sesi_id", "konfigurasi", "kondisi", "frame"]))


if JALANKAN_LODO:
    import random
    import tensorflow as tf
    uji_kond = pakai[pakai.kondisi.isin(["C", "H", "S"])]
    n_hari = uji_kond.hari.nunique()
    GRUP = "hari" if n_hari >= 2 else "sesi_id"
    if GRUP == "sesi_id":
        print("PERHATIAN: baru ada 1 hari -> leave-one-SESSION-out sebagai pengecekan alur saja; "
              "hasil leave-one-day-out yang sebenarnya menunggu data hari ke-2 dst.")
    print("Skala data untuk LODO:", "CSV rekaman 25-50 °C" if SKALA_ANALISIS is None
          else f"dibuat ulang dari suhu mentah, {SKALA_ANALISIS[0]:g}-{SKALA_ANALISIS[1]:g} °C")
    hasil = []
    for g in sorted(uji_kond[GRUP].unique()):
        latih = uji_kond[(uji_kond[GRUP] != g) & (uji_kond.konfigurasi == "L0") & uji_kond.kondisi.isin(["C", "H"])]
        uji = uji_kond[uji_kond[GRUP] == g]
        if latih.kondisi.nunique() < 2:
            print(f"{g}: data latih L0 (C dan H) belum cukup, dilewati"); continue
        Xtr, ytr, _ = kumpulkan(latih, augment=True)
        Xte, yte, mte = kumpulkan(uji, augment=False)
        for seed in SEEDS:
            tf.keras.backend.clear_session(); random.seed(seed); np.random.seed(seed); tf.random.set_seed(seed)
            m = cnn_model()
            m.fit(Xtr, tf.keras.utils.to_categorical(ytr, 2), epochs=FINAL_EPOCHS, batch_size=BATCH_SIZE, shuffle=True, verbose=0)
            p1 = m.predict(Xte, verbose=0)[:, 1]
            d = mte.copy(); d["grup_uji"] = g; d["seed"] = seed; d["n_latih"] = len(ytr)
            d["p_HFC"] = p1; d["pred"] = (p1 >= 0.5).astype(int); d["y"] = yte
            hasil.append(d)
            print(f"uji {g} (seed {seed}): latih {len(ytr)} input dari {latih.sesi_id.nunique()} sesi L0, uji {len(yte)} frame")
    if hasil:
        pred_lodo = pd.concat(hasil, ignore_index=True)
        pred_lodo.to_csv(OUT_DIR / "lodo_prediksi.csv", index=False)
        lodo_cfg = ringkas(pred_lodo, ["konfigurasi"])
        lodo_grup = ringkas(pred_lodo, ["grup_uji", "konfigurasi"])
        simpan_tabel("lodo_metrik", {"per_konfigurasi": lodo_cfg, "per_grup_uji": lodo_grup})
        print(f"\nLeave-one-{'day' if GRUP == 'hari' else 'session'}-out, gabungan semua grup uji:")
        print(lodo_cfg.round(1).to_string(index=False))
        print("\nPer grup uji:")
        print(lodo_grup.round(1).to_string(index=False))

# ======================= 6. KOREKSI PERGESERAN POSISI (opsional) =======================
if JALANKAN_KOREKSI_GESER:
    import tensorflow as tf
    # Jalankan SETELAH sel analisis utama (memakai variabel dan fungsi dari sel itu).
    # Tujuan: memperkirakan seberapa jauh gambar baru bergeser dibanding dataset utama (X_learning5),
    # lalu menguji ulang model beku pada frame yang sudah digeser kembali.
    # Hasil ini dilaporkan sebagai analisis tambahan, terpisah dari hasil tanpa koreksi.
    import cv2

    GESER_MAKS_X, GESER_MAKS_Y = 8, 6      # rentang pencarian (piksel)

    bg_files = sorted(glob.glob(str(ORIG_BACKGROUND_DIR / "*.csv")))
    bg_asli = np.mean([read_csv_frame(f) for f in bg_files], axis=0)


    def geser(a, dx, dy):
        """Geser gambar dx piksel ke kanan dan dy piksel ke bawah (tepi dipantulkan, sama seperti augmentasi)."""
        m = np.float32([[1, 0, dx], [0, 1, dy]])
        return cv2.warpAffine(a.astype(np.float32), m, (32, 24), borderMode=cv2.BORDER_REFLECT)


    def kor(u, v):
        u, v = u.ravel() - u.mean(), v.ravel() - v.mean()
        return float(u @ v / (np.linalg.norm(u) * np.linalg.norm(v) + 1e-9))


    # 1) cari pergeseran terbaik: background L0 baru (per sesi dan gabungan) vs background asli
    bg_l0 = {s: muat(rekaman_bg(s), "8bit").mean(0) for s in pakai[pakai.konfigurasi == "L0"].sesi_id.unique()
             if rekaman_bg(s) is not None}
    bg_l0["gabungan"] = np.mean(list(bg_l0.values()), 0)
    hasil_geser = []
    for nama, b in bg_l0.items():
        peta = np.array([[kor(geser(b, dx, dy), bg_asli) for dx in range(-GESER_MAKS_X, GESER_MAKS_X + 1)]
                         for dy in range(-GESER_MAKS_Y, GESER_MAKS_Y + 1)])
        iy, ix = np.unravel_index(peta.argmax(), peta.shape)
        hasil_geser.append(dict(background=nama, dx=ix - GESER_MAKS_X, dy=iy - GESER_MAKS_Y,
                                korelasi_tanpa_geser=peta[GESER_MAKS_Y, GESER_MAKS_X], korelasi_terbaik=peta.max()))
    hasil_geser = pd.DataFrame(hasil_geser)
    hasil_geser.to_csv(OUT_DIR / "pergeseran_terhadap_dataset_utama.csv", index=False)
    print("Pergeseran terbaik (dx ke kanan, dy ke bawah, piksel) agar cocok dengan background dataset utama:")
    print(hasil_geser.round(3).to_string(index=False))
    DX, DY = [int(v) for v in hasil_geser[hasil_geser.background == "gabungan"][["dx", "dy"]].iloc[0]]
    k_best = float(hasil_geser[hasil_geser.background == "gabungan"].korelasi_terbaik.iloc[0])
    if k_best < 0.6:
        print(f"\nPERHATIAN: korelasi terbaik hanya {k_best:.2f}. Perbedaannya bukan sekadar pergeseran; "
              "hasil model beku di bawah tetap perlu dibaca hati-hati.")

    # 2) gambar perbandingan
    fig, ax = plt.subplots(1, 3, figsize=(9, 2.6))
    for a_, img, t in zip(ax, [bg_asli, bg_l0["gabungan"], geser(bg_l0["gabungan"], DX, DY)],
                          ["Background dataset utama", "Background L0 baru", f"L0 baru digeser (dx={DX}, dy={DY})"]):
        a_.imshow(img, cmap="jet", vmin=0, vmax=max(1, np.percentile(bg_asli, 99))); a_.set_title(t, fontsize=8); a_.axis("off")
        for r0, r1, c0, c1 in REGIONS.values():
            a_.add_patch(plt.Rectangle((c0 - .5, r0 - .5), c1 - c0, r1 - r0, fill=False, ec="w", lw=0.8))
    fig.tight_layout(); fig.savefig(OUT_DIR / "pergeseran_background.png", dpi=300); plt.show()

    # 3) model beku pada frame yang sudah digeser kembali
    model = tf.keras.models.load_model(MODEL_PATH)
    pred_all = []
    for _, r in pakai.iterrows():
        x = np.stack([geser(f, DX, DY) for f in muat(r, "8bit")])
        rb = rekaman_bg(r.sesi_id)
        strategi = {"C_digeser_background_asli": bg_asli}
        if rb is not None and r.kondisi != "BG":
            strategi["D_digeser_background_sesi"] = geser(muat(rb, "8bit").mean(0), DX, DY)
        for nama, bgr in strategi.items():
            p1 = model.predict((x - bgr)[..., None], verbose=0)[:, 1]
            pred_all.append(pd.DataFrame(dict(strategi=nama, rekaman=r.rekaman, hari=r.hari, sesi_id=r.sesi_id,
                                              konfigurasi=r.konfigurasi, kondisi=r.kondisi, frame=np.arange(1, len(x) + 1),
                                              p_HFC=p1, pred=(p1 >= 0.5).astype(int), y=LABEL[r.kondisi])))
    pred_geser = pd.concat(pred_all, ignore_index=True)
    pred_geser.to_csv(OUT_DIR / "model_beku_digeser_prediksi.csv", index=False)
    mg_cfg = ringkas(pred_geser, ["strategi", "konfigurasi"])
    mg_sesi = ringkas(pred_geser, ["strategi", "sesi_id", "konfigurasi"])
    simpan_tabel("model_beku_digeser_metrik", {"per_konfigurasi": mg_cfg, "per_sesi": mg_sesi})
    print(f"\nModel beku setelah koreksi pergeseran (dx={DX}, dy={DY}):")
    print(mg_cfg.round(1).to_string(index=False))
    print("\nPer sesi:")
    print(mg_sesi.round(1).to_string(index=False))


# ======================= 7. GRAFIK DAN CONFUSION MATRIX =======================
# Jalankan SETELAH sel analisis utama (dan, bila ada, sel koreksi pergeseran).
# Semua gambar disimpan di OUT_DIR sebagai PNG 300 dpi.
import matplotlib.pyplot as plt
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"], "font.size": 9})

URUT_KOND = ["C", "S", "H", "BG", "BGE"]
NAMA_KOND = {"C": "Udara bersih (C)", "S": "Gas non-target (S: LPG/isobutana)", "H": "HFC (H)", "BG": "Background (BG)", "BGE": "Background penutup (BGE)"}
NAMA_CFG = {"L0": "L0 (filter terpasang)", "NF": "NF (tanpa filter)", "R180": "R180 (filter diputar)"}
CFGS = [c for c in ["L0", "NF", "R180"] if c in set(pakai.konfigurasi)]


def confusion(ax, df, judul):
    """Baris = kondisi sebenarnya, kolom = prediksi model (Bersih / HFC). Angka = jumlah frame dan % per baris."""
    kond = [k for k in URUT_KOND if k in set(df.kondisi)]
    M = np.array([[((df.kondisi == k) & (df.pred == p)).sum() for p in (0, 1)] for k in kond], float)
    P = 100 * M / np.maximum(M.sum(1, keepdims=True), 1)
    benar = np.array([[1 if (LABEL[k] == p) else 0 for p in (0, 1)] for k in kond])
    warna = np.where(benar == 1, P, -P)          # hijau = benar, merah = salah
    ax.imshow(warna, cmap="RdYlGn", vmin=-100, vmax=100, aspect="auto")
    for i in range(len(kond)):
        for j in range(2):
            ax.text(j, i, f"{int(M[i, j])}\n{P[i, j]:.0f}%", ha="center", va="center", fontsize=8)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["Prediksi:\nBersih", "Prediksi:\nHFC"], fontsize=8)
    ax.set_yticks(range(len(kond))); ax.set_yticklabels([NAMA_KOND[k] for k in kond], fontsize=8)
    ch = df[df.kondisi.isin(["C", "H"])]
    acc = 100 * (ch.pred == ch.y).mean() if len(ch) else np.nan
    ax.set_title(f"{judul}\nakurasi C vs H = {acc:.1f}%", fontsize=9)


def gambar_confusion(pred, nama_file, judul_utama, kolom_baris=None):
    baris = [None] if kolom_baris is None else list(pred[kolom_baris].unique())
    fig, axes = plt.subplots(len(baris), len(CFGS), figsize=(3.3 * len(CFGS), 2.6 * len(baris)), squeeze=False)
    for i, b in enumerate(baris):
        sub = pred if b is None else pred[pred[kolom_baris] == b]
        for j, cfg in enumerate(CFGS):
            d = sub[sub.konfigurasi == cfg]
            ax = axes[i, j]
            if d.empty:
                ax.axis("off"); continue
            confusion(ax, d, NAMA_CFG[cfg] + ("" if b is None else f"\n{b}"))
            if j > 0:
                ax.set_yticklabels([])
    fig.suptitle(judul_utama, fontsize=10)
    fig.tight_layout(); fig.savefig(OUT_DIR / nama_file, dpi=300, bbox_inches="tight"); plt.show()


# --- A. confusion matrix leave-one-day-out / leave-one-session-out
if "pred_lodo" in globals():
    judul = "Leave-one-day-out" if GRUP == "hari" else "Leave-one-session-out (pengecekan alur, 1 hari)"
    gambar_confusion(pred_lodo, "cm_lodo.png", f"{judul}: CNN dilatih ulang pada L0 hari/sesi lain")

# --- B. confusion matrix model beku (tanpa dan dengan koreksi pergeseran)
if "pred_beku" in globals():
    gambar_confusion(pred_beku, "cm_model_beku.png", "Model beku dari naskah (tanpa pelatihan ulang)", "strategi")
if "pred_geser" in globals():
    gambar_confusion(pred_geser, "cm_model_beku_digeser.png", "Model beku setelah koreksi pergeseran posisi", "strategi")

# --- C. ringkasan akurasi dan salah-deteksi gas non-target per konfigurasi
blok = []
if "pred_lodo" in globals():
    blok.append(("LODO" if GRUP == "hari" else "LOSO", pred_lodo))
if "pred_beku" in globals():
    for s, g in pred_beku.groupby("strategi"):
        blok.append((f"Beku {s.split('_')[0]}", g))
if "pred_geser" in globals():
    for s, g in pred_geser.groupby("strategi"):
        blok.append((f"Beku {s.split('_')[0]}", g))
if blok:
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2))
    w = 0.8 / len(blok); x = np.arange(len(CFGS))
    for i, (nama, g) in enumerate(blok):
        acc = [100 * (g[(g.konfigurasi == c) & g.kondisi.isin(["C", "H"])].pred ==
                      g[(g.konfigurasi == c) & g.kondisi.isin(["C", "H"])].y).mean() for c in CFGS]
        fps = [100 * g[(g.konfigurasi == c) & (g.kondisi == "S")].pred.mean() for c in CFGS]
        axes[0].bar(x + (i - (len(blok) - 1) / 2) * w, acc, w, label=nama)
        axes[1].bar(x + (i - (len(blok) - 1) / 2) * w, fps, w, label=nama)
    axes[0].axhline(50, color="k", ls="--", lw=0.7); axes[0].text(len(CFGS) - 0.5, 51, "tebakan acak", fontsize=7, ha="right")
    axes[0].set_ylabel("Akurasi C vs H (%)"); axes[0].set_ylim(0, 105)
    axes[1].set_ylabel("Gas non-target (S) terdeteksi sebagai HFC (%)\n(makin rendah makin baik)"); axes[1].set_ylim(0, 105)
    for ax in axes:
        ax.set_xticks(x); ax.set_xticklabels([NAMA_CFG[c] for c in CFGS], fontsize=8); ax.grid(axis="y", alpha=0.3)
    axes[0].legend(fontsize=7, frameon=False)
    fig.tight_layout(); fig.savefig(OUT_DIR / "ringkasan_akurasi.png", dpi=300); plt.show()

# --- D. peta panas perubahan suhu (fisik) per konfigurasi dan kondisi
if len(delta):
    kol = ["d_F1", "d_F2", "d_F3", "d_F4", "d_luar"]
    baris = [(c, k) for c in CFGS for k in ["C", "S", "H"] if ((delta.konfigurasi == c) & (delta.kondisi == k)).any()]
    M = np.array([[delta[(delta.konfigurasi == c) & (delta.kondisi == k)][col].mean() for col in kol] for c, k in baris])
    lim = max(0.3, np.nanmax(np.abs(M)))
    fig, ax = plt.subplots(figsize=(5.2, 0.32 * len(baris) + 1.2))
    im = ax.imshow(M, cmap="coolwarm", vmin=-lim, vmax=lim, aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            ax.text(j, i, f"{M[i, j]:+.2f}", ha="center", va="center", fontsize=7)
    ax.set_xticks(range(len(kol))); ax.set_xticklabels(["F1", "F2", "F3", "F4", "luar filter"])
    ax.set_yticks(range(len(baris))); ax.set_yticklabels([f"{c} - {NAMA_KOND[k]}" for c, k in baris], fontsize=7)
    for i in range(1, len(CFGS)):
        ax.axhline(3 * i - 0.5, color="k", lw=0.8)
    fig.colorbar(im, ax=ax, label="ΔT vs background (°C)")
    ax.set_title("Perubahan suhu rata-rata per area (dikoreksi drift)", fontsize=9)
    fig.tight_layout(); fig.savefig(OUT_DIR / "peta_deltaT.png", dpi=300); plt.show()

# --- E. probabilitas HFC per frame (LODO) untuk tiap sesi: C, S, H
if "pred_lodo" in globals():
    sesi = sorted(pred_lodo.sesi_id.unique())
    ncol = 3; nrow = int(np.ceil(len(sesi) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(9, 2.0 * nrow), squeeze=False, sharey=True)
    warna = {"C": "#4C72B0", "S": "#8C8C8C", "H": "#C44E52"}
    for a, s in zip(axes.ravel(), sesi):
        d = pred_lodo[pred_lodo.sesi_id == s]
        for k in ["C", "S", "H"]:
            g = d[d.kondisi == k].groupby("frame").p_HFC.mean()
            if len(g):
                a.plot(g.index, g.values, color=warna[k], lw=1, label=k)
        a.axhline(0.5, color="k", ls=":", lw=0.6)
        a.set_title(f"{s} ({d.konfigurasi.iloc[0]})", fontsize=8); a.set_ylim(-0.02, 1.02)
    for a in axes.ravel()[len(sesi):]:
        a.axis("off")
    axes[0, 0].legend(fontsize=7, frameon=False, ncol=3); axes[0, 0].set_ylabel("P(HFC)")
    fig.supxlabel("Frame (sekitar 0,5 s per frame)", fontsize=8)
    fig.tight_layout(); fig.savefig(OUT_DIR / "probabilitas_per_frame.png", dpi=300); plt.show()

print("Gambar tersimpan di:", OUT_DIR)

# ======================= 8. LEAVE-ONE-DAY-OUT PER KONFIGURASI =======================
if JALANKAN_LODO_PER_KONFIGURASI and pakai.hari.nunique() >= 2:
    import tensorflow as tf
    # Jalankan SETELAH sel analisis utama dan sel grafik (memakai fungsi kumpulkan, cnn_model, ringkas,
    # simpan_tabel, confusion, dll.).
    # Uji yang adil untuk peran filter: model dilatih dan diuji pada konfigurasi yang SAMA
    #   L0 -> L0, NF -> NF, R180 -> R180   (latih hari lain, uji hari yang ditinggalkan).
    # Bila NF -> NF sama baik dengan L0 -> L0, filter tidak memberi keuntungan untuk deteksi.
    import random

    uji_kond = pakai[pakai.kondisi.isin(["C", "H", "S"])]
    hari_list = sorted(uji_kond.hari.unique())
    if len(hari_list) < 2:
        raise RuntimeError("Butuh minimal 2 hari data untuk leave-one-day-out per konfigurasi.")

    hasil_pk = []
    for cfg in CFGS:
        for h in hari_list:
            latih = uji_kond[(uji_kond.hari != h) & (uji_kond.konfigurasi == cfg) & uji_kond.kondisi.isin(["C", "H"])]
            uji = uji_kond[(uji_kond.hari == h) & (uji_kond.konfigurasi == cfg)]
            if latih.kondisi.nunique() < 2 or uji.empty:
                continue
            Xtr, ytr, _ = kumpulkan(latih, augment=True)
            Xte, yte, mte = kumpulkan(uji, augment=False)
            for seed in SEEDS:
                tf.keras.backend.clear_session(); random.seed(seed); np.random.seed(seed); tf.random.set_seed(seed)
                m = cnn_model()
                m.fit(Xtr, tf.keras.utils.to_categorical(ytr, 2), epochs=FINAL_EPOCHS, batch_size=BATCH_SIZE, shuffle=True, verbose=0)
                p1 = m.predict(Xte, verbose=0)[:, 1]
                d = mte.copy(); d["latih_konfigurasi"] = cfg; d["hari_uji"] = h; d["seed"] = seed
                d["p_HFC"] = p1; d["pred"] = (p1 >= 0.5).astype(int); d["y"] = yte
                hasil_pk.append(d)
                print(f"{cfg}->{cfg}, uji hari {h} (seed {seed}): latih {len(ytr)} input, uji {len(yte)} frame")

    pred_pk = pd.concat(hasil_pk, ignore_index=True)
    pred_pk.to_csv(OUT_DIR / "lodo_per_konfigurasi_prediksi.csv", index=False)
    pk_cfg = ringkas(pred_pk, ["konfigurasi"])
    pk_hari = ringkas(pred_pk, ["konfigurasi", "hari_uji"])
    simpan_tabel("lodo_per_konfigurasi_metrik", {"per_konfigurasi": pk_cfg, "per_hari_uji": pk_hari})
    print("\nLeave-one-day-out, latih dan uji pada konfigurasi yang sama (gabungan hari uji):")
    print(pk_cfg.round(1).to_string(index=False))
    print("\nPer hari uji:")
    print(pk_hari.round(1).to_string(index=False))

    # perbandingan dengan model yang dilatih pada L0 (sel utama), bila ada
    if "pred_lodo" in globals():
        lodo_l0 = ringkas(pred_lodo, ["konfigurasi"])[["konfigurasi", "akurasi_%", "FP_gas_nontarget_S_%"]]
        banding = pk_cfg[["konfigurasi", "akurasi_%", "FP_gas_nontarget_S_%"]].merge(
            lodo_l0, on="konfigurasi", suffixes=(" (latih konfigurasi sama)", " (latih L0)"))
        print("\nPerbandingan:")
        print(banding.round(1).to_string(index=False))
        banding.to_csv(OUT_DIR / "lodo_banding_latih_sama_vs_L0.csv", index=False)

    # confusion matrix
    fig, axes = plt.subplots(1, len(CFGS), figsize=(3.3 * len(CFGS), 2.6), squeeze=False)
    for j, cfg in enumerate(CFGS):
        d = pred_pk[pred_pk.konfigurasi == cfg]
        if d.empty:
            axes[0, j].axis("off"); continue
        confusion(axes[0, j], d, f"{cfg} -> {cfg}")
        if j > 0:
            axes[0, j].set_yticklabels([])
    fig.suptitle("Leave-one-day-out: dilatih dan diuji pada konfigurasi yang sama", fontsize=10)
    fig.tight_layout(); fig.savefig(OUT_DIR / "cm_lodo_per_konfigurasi.png", dpi=300, bbox_inches="tight"); plt.show()


# ======================= 9. CARA MEMBACA HASIL =======================
print("""
Catatan skala: model beku memakai CSV rekaman (25-50 °C, sama dengan dataset utama);
LODO memakai SKALA_ANALISIS dari suhu mentah. Laporkan keduanya di metode.

Cara membaca:
- delta_terhadap_background.csv : H harus jelas negatif/positif dibanding C dan S (C dan S mendekati 0).
  Bila efek H sama besar di NF dan di area 'luar', sinyal lebih mungkin berasal dari pendinginan/aliran gas
  secara umum, bukan dari pola spektral filter.
- pola_konfigurasi.csv : kecocokan pola background L0->R180 dengan tiap jenis pertukaran (residual kecil = cocok).
- pola_respons_HFC_R180.csv : apakah pola pendinginan saat HFC ikut berpindah bersama filter.
- model_beku_metrik.xlsx : apakah model dari naskah tetap bekerja pada hari baru (tanpa dilatih ulang).
- lodo_metrik.xlsx : model dilatih pada L0 hari lain, diuji pada L0/NF/R180 hari yang ditinggalkan.
- lodo_per_konfigurasi_metrik.xlsx : uji yang adil untuk peran filter (L0->L0, NF->NF, R180->R180).
  NF->NF jelas lebih rendah dari L0->L0 -> filter membantu; setara atau lebih baik -> filter tidak diperlukan.
- FP_gas_nontarget_S_% : persentase frame gas non-target (S: LPG hari 1, isobutana hari 2-3) yang dikira HFC.
- Gambar: cm_*.png (confusion matrix), ringkasan_akurasi.png, peta_deltaT.png, probabilitas_per_frame.png.
""")


# ======================= 10. PEMBANDING NON-CNN (permintaan Reviewer 2, poin 4) =======================
# Jalankan di sel baru SETELAH sel analisis lengkap (kernel yang sama).
# Leave-one-day-out per konfigurasi yang sama dengan CNN, untuk:
#   - Random forest pada seluruh piksel (konfigurasi sama dengan Tabel 8 naskah)
#   - Model ringkasan area: regresi logistik pada 5 fitur (rata-rata ΔT di F1-F4 dan di luar area filter)
# Tujuan: melihat apakah hasil (L0 vs NF vs R180) merupakan sifat pengukuran optik, bukan sifat arsitektur CNN.
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def fitur_area(X):
    x = X[..., 0]
    f = [x[:, r0:r1, c0:c1].mean(axis=(1, 2)) for (r0, r1, c0, c1) in REGIONS.values()]
    f.append(x[:, ~mask_filter].mean(axis=1))
    return np.stack(f, axis=1)


uji_kond = pakai[pakai.kondisi.isin(["C", "H", "S"])]
hari_list = sorted(uji_kond.hari.unique())
hasil_pb = []
for cfg in CFGS:
    for h in hari_list:
        latih = uji_kond[(uji_kond.hari != h) & (uji_kond.konfigurasi == cfg) & uji_kond.kondisi.isin(["C", "H"])]
        uji = uji_kond[(uji_kond.hari == h) & (uji_kond.konfigurasi == cfg)]
        if latih.kondisi.nunique() < 2 or uji.empty:
            continue
        Xtr, ytr, _ = kumpulkan(latih, augment=True)
        Xte, yte, mte = kumpulkan(uji, augment=False)
        data = {"Random forest (piksel)": (Xtr.reshape(len(Xtr), -1), Xte.reshape(len(Xte), -1)),
                "Logistik ringkasan area (5 fitur)": (fitur_area(Xtr), fitur_area(Xte))}
        for seed in SEEDS:
            model = {"Random forest (piksel)": RandomForestClassifier(n_estimators=300, max_features="sqrt",
                                                                       class_weight="balanced", random_state=seed, n_jobs=-1),
                     "Logistik ringkasan area (5 fitur)": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))}
            for nama, m in model.items():
                Ftr, Fte = data[nama]
                m.fit(Ftr, ytr)
                p1 = m.predict_proba(Fte)[:, 1]
                d = mte.copy(); d["model"] = nama; d["hari_uji"] = h; d["seed"] = seed
                d["p_HFC"] = p1; d["pred"] = (p1 >= 0.5).astype(int); d["y"] = yte
                hasil_pb.append(d)
        print(f"{cfg}->{cfg}, uji hari {h}: selesai")

pred_pb = pd.concat(hasil_pb, ignore_index=True)
pred_pb.to_csv(OUT_DIR / "pembanding_prediksi.csv", index=False)


def ringkas_seed(pred, kunci):
    """Metrik per seed, lalu rata-rata ± SD antar-seed (hari uji digabung)."""
    per = ringkas(pred, kunci + ["seed"])
    num = ["akurasi_%", "sensitivitas_%", "spesifisitas_%", "FP_gas_nontarget_S_%"]
    g = per.groupby(kunci)[num]
    out = g.mean().round(1).astype(str) + " ± " + g.std().fillna(0).round(1).astype(str)
    return out.reset_index()


tabel_pb = ringkas_seed(pred_pb, ["model", "konfigurasi"])
per_hari_pb = ringkas(pred_pb, ["model", "konfigurasi", "hari_uji"])
if "pred_pk" in globals():
    cnn = ringkas_seed(pred_pk.assign(model="CNN ringkas"), ["model", "konfigurasi"])
    tabel_pb = pd.concat([cnn, tabel_pb], ignore_index=True)
simpan_tabel("pembanding_metrik", {"ringkasan": tabel_pb, "per_hari_uji": per_hari_pb})
print("\nLeave-one-day-out per konfigurasi, CNN vs pembanding (rata-rata ± SD antar-seed):")
print(tabel_pb.to_string(index=False))
print("\nPer hari uji (rata-rata seed digabung):")
print(per_hari_pb.round(1).to_string(index=False))
