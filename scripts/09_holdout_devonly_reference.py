# -*- coding: utf-8 -*-
"""
Hitung ulang hasil holdout dengan referensi background yang hanya berasal dari data pengembangan
(revisi akhir IJIES 20267306, komentar editor 1 / Reviewer 1-1).

  1. Cek tumpang-tindih: hash SHA-256 setiap file di X_learning5/Background dibandingkan dengan
     semua frame pengembangan (X_learning5) dan holdout (X_testing5).
  2. Referensi baru = rata-rata piksel 700 frame clean-air pengembangan (sesi T1-T7).
  3. Model final dilatih ulang: arsitektur, augmentasi (hanya data latih), 3 epoch tetap, seed 42 —
     sama dengan pipeline utama (notebooks/01_main_session_grouped_pipeline.ipynb).
  4. Holdout dievaluasi sekali: metrik, confusion matrix, per sesi, AUC, threshold dari prediksi
     out-of-fold pengembangan (cv_foldref_predictions.csv), int8 TFLite, seed tambahan 7 dan 123.
  5. Lima pembanding (RF, ET, HGB, RBF SVM, MLP) pada holdout + bootstrap per sesi terhadap CNN.

Validasi silang dihitung ulang dengan referensi per fold oleh foldref/run_foldref.py.
Pemakaian:  python 09_holdout_devonly_reference.py [LEARNING_ROOT HOLDOUT_ROOT CV_PRED OUTPUT_DIR]
"""
import os, sys, re, glob, json, hashlib, random
import numpy as np
import pandas as pd
import cv2

# ===================== PENGATURAN =====================
LEARNING_ROOT = r"C:\1. Tukadi_ITS\X_learning5"          # Background, Clean Air, HFC (T1-T7)
HOLDOUT_ROOT = r"C:\1. Tukadi_ITS\X_testing5"            # Clean Air, HFC (T8-T10)
CV_PRED = r"C:\1. Tukadi_ITS\hasil_referensi_fold\cv_foldref_predictions.csv"   # from run_foldref.py, stage cv
OUTPUT_DIR = r"C:\1. Tukadi_ITS\hasil_referensi_dev"
if len(sys.argv) == 5:
    LEARNING_ROOT, HOLDOUT_ROOT, CV_PRED, OUTPUT_DIR = sys.argv[1:]
SEED, EPOCHS, EXTRA_SEEDS = 42, 3, [7, 123]   # 3 = median of fold-specific best epochs (run_foldref.py, stage cv)
BATCH, LR = 32, 1e-3
N_BOOT = 5000
# ======================================================
LABELS = {"Clean Air": 0, "HFC": 1}


def seed_all(s):
    import tensorflow as tf
    os.environ["PYTHONHASHSEED"] = str(s); random.seed(s); np.random.seed(s); tf.keras.utils.set_random_seed(s)


def read_frame(p):
    a = pd.read_csv(p, header=None).to_numpy(np.float32)
    return a.reshape(24, 32)


def number(p):
    return int(re.search(r"\((\d+)\)", os.path.basename(p)).group(1))


def csvs(folder):
    return sorted(glob.glob(os.path.join(folder, "*.csv")))


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def variants(raw):  # identik dengan pipeline utama
    raw = np.clip(raw, 0, 255).astype(np.uint8); h, w = raw.shape; c = (w // 2, h // 2)
    rot = lambda a: cv2.warpAffine(raw, cv2.getRotationMatrix2D(c, a, 1.0), (w, h), borderMode=cv2.BORDER_REFLECT)
    nw, nh = int(w / 1.1), int(h / 1.1); x0, y0 = w // 2 - nw // 2, h // 2 - nh // 2
    zoom = cv2.resize(raw[y0:y0 + nh, x0:x0 + nw], (w, h), interpolation=cv2.INTER_LINEAR)
    return [raw, rot(5), rot(-5), np.clip(raw.astype(np.int16) + 15, 0, 255).astype(np.uint8),
            np.clip(raw.astype(np.int16) - 15, 0, 255).astype(np.uint8), zoom, cv2.GaussianBlur(raw, (3, 3), 0)]


def augment(raw, y, bg):
    X, Y = [], []
    for f, l in zip(raw, y):
        for v in variants(f): X.append(v.astype(np.float32) - bg); Y.append(l)
    return np.asarray(X, np.float32)[..., None], np.asarray(Y)


def cnn():
    import tensorflow as tf
    from tensorflow.keras import Sequential
    from tensorflow.keras.layers import Input, Conv2D, BatchNormalization, MaxPooling2D, Flatten, Dense, Dropout
    m = Sequential([Input((24, 32, 1)), Conv2D(32, 3, activation="relu", padding="same"), BatchNormalization(), MaxPooling2D(2),
                    Conv2D(64, 3, activation="relu", padding="same"), BatchNormalization(), MaxPooling2D(2),
                    Conv2D(128, 3, activation="relu", padding="same"), BatchNormalization(), MaxPooling2D(2),
                    Flatten(), Dense(128, activation="relu"), Dropout(.5), Dense(2, activation="softmax")])
    m.compile(tf.keras.optimizers.Adam(LR), "categorical_crossentropy", metrics=["accuracy"]); return m


def load(root, sorted_paths=True):
    raw, y, paths = [], [], []
    for name, l in LABELS.items():
        for p in csvs(os.path.join(root, name)):
            raw.append(read_frame(p)); y.append(l); paths.append(p)
    return np.asarray(raw, np.float32), np.asarray(y), paths


def metrics(y, p):
    from sklearn.metrics import precision_recall_fscore_support, confusion_matrix
    P, R, F, _ = precision_recall_fscore_support(y, p, average="macro", zero_division=0)
    tn, fp, fn, tp = confusion_matrix(y, p).ravel()
    return {"accuracy": float((y == p).mean()), "macro_precision": float(P), "macro_recall": float(R), "macro_f1": float(F),
            "TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp)}


def main():
    import tensorflow as tf
    from sklearn.metrics import roc_curve, roc_auc_score
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    raw, y, paths = load(LEARNING_ROOT)
    hraw, hy, hpaths = load(HOLDOUT_ROOT)
    hs = np.array([f"T{8 + (number(p) - 1) // 100}" for p in hpaths])
    print(f"Pengembangan {len(y)} frame, holdout {len(hy)} frame")

    # 1. cek tumpang-tindih referensi lama
    hmap = {sha(p): p for p in hpaths}; dmap = {sha(p): p for p in paths}
    rows = []
    for p in csvs(os.path.join(LEARNING_ROOT, "Background")):
        h = sha(p)
        rows.append({"background_file": os.path.basename(p), "sha256": h,
                     "identical_holdout_frame": os.path.relpath(hmap[h], HOLDOUT_ROOT) if h in hmap else "",
                     "identical_development_frame": os.path.relpath(dmap[h], LEARNING_ROOT) if h in dmap else ""})
    ov = pd.DataFrame(rows); ov.to_csv(os.path.join(OUTPUT_DIR, "background_overlap_check.csv"), index=False)
    print(f"Referensi lama: {len(ov)} frame; identik dengan holdout {(ov.identical_holdout_frame != '').sum()}, "
          f"dengan pengembangan {(ov.identical_development_frame != '').sum()}")

    # 2. referensi baru
    ca = [i for i in range(len(y)) if y[i] == 0]
    bg = raw[ca].mean(0).astype(np.float32)
    pd.DataFrame({"path": [os.path.relpath(paths[i], LEARNING_ROOT) for i in ca],
                  "sha256": [sha(paths[i]) for i in ca]}).to_csv(os.path.join(OUTPUT_DIR, "background_reference_devonly_manifest.csv"), index=False)
    np.savetxt(os.path.join(OUTPUT_DIR, "background_reference_devonly.csv"), bg, delimiter=",", fmt="%.6f")
    print(f"Referensi baru: rata-rata {len(ca)} frame clean-air pengembangan")

    xh = (hraw - bg)[..., None]
    xa, ya = augment(raw, y, bg)

    def train(seed):
        tf.keras.backend.clear_session(); seed_all(seed); m = cnn()
        m.fit(xa, tf.keras.utils.to_categorical(ya, 2), epochs=EPOCHS, batch_size=BATCH, shuffle=True, verbose=0)
        return m

    def session_acc(pred):
        return {s: float((pred[hs == s] == hy[hs == s]).mean()) for s in ["T8", "T9", "T10"]}

    # 3-4. model final + holdout
    model = train(SEED); model.save(os.path.join(OUTPUT_DIR, "final_model_devonly_reference.keras"))
    p = model.predict(xh, verbose=0)[:, 1]; pred = (p >= 0.5).astype(int)
    pd.DataFrame({"path": [os.path.relpath(q, HOLDOUT_ROOT) for q in hpaths], "session": hs, "true": hy,
                  "pred": pred, "p_hfc": p}).to_csv(os.path.join(OUTPUT_DIR, "holdout_predictions_devonly_reference.csv"), index=False)
    summ = {"reference": f"mean of {len(ca)} development clean-air frames (T1-T7)", "seed": SEED, "epochs": EPOCHS,
            **metrics(hy, pred), "session_accuracy": session_acc(pred),
            "T10_HFC_recall": float(pred[(hs == "T10") & (hy == 1)].mean()), "holdout_auc": float(roc_auc_score(hy, p))}

    # threshold dari prediksi out-of-fold pengembangan (artefak pipeline utama), diterapkan sekali pada holdout
    cv = pd.read_csv(CV_PRED)
    fpr, tpr, thr = roc_curve(cv["true"], cv["p_hfc"]); roc = pd.DataFrame({"t": thr, "se": tpr, "sp": 1 - fpr})
    t_j = float(roc.iloc[1:].assign(J=lambda r: r.se + r.sp - 1).sort_values("J", ascending=False).iloc[0].t)
    t_90 = float(roc[roc.sp >= 0.90].sort_values("se", ascending=False).iloc[0].t)
    summ["thresholds"] = {}
    for name, t in (("Youden (development)", t_j), ("specificity >= 0.90 (development)", t_90)):
        q = (p >= t).astype(int)
        summ["thresholds"][name] = {"threshold": round(t, 4), "holdout_sensitivity": float(q[hy == 1].mean()),
                                    "holdout_specificity": float(1 - q[hy == 0].mean())}

    # int8 dynamic-range (TFLite)
    conv = tf.lite.TFLiteConverter.from_keras_model(model); conv.optimizations = [tf.lite.Optimize.DEFAULT]
    it = tf.lite.Interpreter(model_content=conv.convert()); it.allocate_tensors()
    i_in, i_out = it.get_input_details()[0]["index"], it.get_output_details()[0]["index"]
    p8 = []
    for x in xh:
        it.set_tensor(i_in, x[None].astype(np.float32)); it.invoke(); p8.append(it.get_tensor(i_out)[0].argmax())
    p8 = np.asarray(p8)
    summ["int8_tflite"] = {"accuracy": float((p8 == hy).mean()), "agreement_with_float32": float((p8 == pred).mean())}

    # seed tambahan
    summ["extra_seeds"] = {}
    for s in EXTRA_SEEDS:
        ps = (train(s).predict(xh, verbose=0)[:, 1] >= 0.5).astype(int)
        summ["extra_seeds"][str(s)] = {"accuracy": float((ps == hy).mean()), "session_accuracy": session_acc(ps)}
        print(f"  seed {s}: {100 * (ps == hy).mean():.2f}%")
    json.dump(summ, open(os.path.join(OUTPUT_DIR, "holdout_summary_devonly_reference.json"), "w"), indent=2)
    print(f"Holdout CNN: {100 * summ['accuracy']:.2f}%  CM TN/FP/FN/TP = {summ['TN']}/{summ['FP']}/{summ['FN']}/{summ['TP']}")

    # 5. pembanding
    from sklearn.base import clone
    from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, HistGradientBoostingClassifier
    from sklearn.svm import SVC
    from sklearn.neural_network import MLPClassifier
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    sc = lambda m: Pipeline([("scale", StandardScaler()), ("model", m)])
    models = {"Random forest": RandomForestClassifier(n_estimators=300, max_features="sqrt", class_weight="balanced", random_state=SEED, n_jobs=-1),
              "Extra trees": ExtraTreesClassifier(n_estimators=300, max_features="sqrt", class_weight="balanced", random_state=SEED, n_jobs=-1),
              "Histogram gradient boosting": HistGradientBoostingClassifier(random_state=SEED),
              "RBF SVM": sc(SVC(C=1, kernel="rbf", gamma="scale")),
              "MLP (sklearn)": sc(MLPClassifier(hidden_layer_sizes=(128,), max_iter=300, early_stopping=True, random_state=SEED))}
    Xf, Hf = xa.reshape(len(xa), -1), xh.reshape(len(xh), -1)
    ss = ["T8", "T9", "T10"]; n = np.array([(hs == s).sum() for s in ss])
    c_cnn = np.array([((hs == s) & (pred == hy)).sum() for s in ss])
    idx = np.random.default_rng(SEED).integers(0, 3, (N_BOOT, 3)); rows = []
    for name, m in models.items():
        q = clone(m).fit(Xf, ya).predict(Hf); c = np.array([((hs == s) & (q == hy)).sum() for s in ss])
        d = (c[idx].sum(1) - c_cnn[idx].sum(1)) / n[idx].sum(1) * 100
        rows.append({"classifier": name, "holdout_accuracy_%": 100 * (q == hy).mean(),
                     **{f"acc_{s}_%": 100 * (q[hs == s] == hy[hs == s]).mean() for s in ss},
                     "minus_CNN_pp": 100 * (c.sum() - c_cnn.sum()) / n.sum(),
                     "ci95_low": np.percentile(d, 2.5), "ci95_high": np.percentile(d, 97.5)})
        print(f"  {name}: {100 * (q == hy).mean():.2f}%")
    pd.DataFrame(rows).to_csv(os.path.join(OUTPUT_DIR, "holdout_comparators_devonly_reference.csv"), index=False)
    print("Selesai. Hasil di:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
