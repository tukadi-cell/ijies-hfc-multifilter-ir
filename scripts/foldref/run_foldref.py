# -*- coding: utf-8 -*-
"""
Final revision (IJIES 20267306): all cross-validation analyses recomputed with fold-specific background
references = pixelwise mean of the clean-air frames of each fold's TRAINING sessions (the 118-frame
background dataset is not used). Same folds, architecture, augmentation, seeds and settings as the main
pipeline (notebooks 01-02, script 08); results are checkpointed per fold, so a stage can be resumed.

Stages (run in this order; python run_foldref.py <stage>):
  cv    main CNN cross-validation (Table 5, Table 6, Fig. 8; best epochs -> final epochs = median)
  t3    CNN region ablation, frozen permutations, registration shifts (Table 4)
  cd    fixed-schedule, inner-session-split and augmentation-order controls (Section 3.3)
  comp  14 non-CNN comparators (Table 8)
  A     random forest / region-summary ablation (Section 3.2)
  summary  tables of all results (summary_*.csv)
Then run ../09_holdout_devonly_reference.py (final model, 3 epochs; holdout) and ../10_figure9_holdout.py.
"""
import os, sys, time, json, glob, importlib.util
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
# ===================== PENGATURAN =====================
LEARNING_ROOT = r"C:\1. Tukadi_ITS\X_learning5"
HOLDOUT_ROOT = r"C:\1. Tukadi_ITS\X_testing5"
OUT_DIR = r"C:\1. Tukadi_ITS\hasil_referensi_fold"
# ======================================================
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from pipeline_lib import *          # functions of notebook 01 (load_master, augment, cnn_model, mask_regions, ...)
spec = importlib.util.spec_from_file_location("mod08", os.path.join(HERE, "..", "08_reviewer_round2_analyses.py"))
mod08 = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod08)
STAGE = sys.argv[1]
OUT = Path(OUT_DIR); CK = OUT / "ckpt"; CK.mkdir(parents=True, exist_ok=True)
c = Config(original_root=LEARNING_ROOT, holdout_root=HOLDOUT_ROOT, output_dir=str(OUT / "tmp"))
M = load_master(c); raw, y, groups = M["raw"], M["y"], M["groups"]
def log(*a):
    s = " ".join(map(str, a)); print(s, flush=True); open(OUT / f"log_{STAGE}.txt", "a").write(s + "\n")
def fold_ref(idx): return raw[idx][y[idx] == 0].mean(0).astype(np.float32)
packs = [{"fold": k, "tr": tr, "va": va, "bg": fold_ref(tr)} for k, (tr, va) in enumerate(M["splits"], 1)]
def prep(p):
    if "xtr" not in p:
        p["xtr"], p["ytr"] = augment(raw[p["tr"]], y[p["tr"]], p["bg"])
        p["xva"] = (raw[p["va"]] - p["bg"])[..., None]; p["yva"] = y[p["va"]]
    return p
def fit_es(xtr, ytr, xva, yva, seed):
    tf.keras.backend.clear_session(); seed_all(seed); m = cnn_model(c)
    cb = EarlyStopping(monitor="val_loss", mode="min", patience=c.patience, restore_best_weights=True)
    h = m.fit(xtr, tf.keras.utils.to_categorical(ytr, 2), validation_data=(xva, tf.keras.utils.to_categorical(yva, 2)),
              epochs=c.max_epochs, batch_size=c.batch_size, callbacks=[cb], verbose=0)
    return m, int(np.argmin(h.history["val_loss"]) + 1)
def final_epochs():
    return json.load(open(OUT / "cv_epochs.json"))["median"]

if STAGE == "cv":
    rows, be = [], []
    for p in packs:
        prep(p); m, b = fit_es(p["xtr"], p["ytr"], p["xva"], p["yva"], c.seed + p["fold"]); be.append(b)
        prob = m.predict(p["xva"], verbose=0); pred = prob.argmax(1)
        log(f"fold {p['fold']}: acc={(pred == p['yva']).mean():.4f} best_epoch={b}")
        rows += [{"fold": p["fold"], "source_index": int(s), "session": int(groups[s]), "true": int(y[s]), "pred": int(pred[j]), "p_hfc": float(prob[j, 1])} for j, s in enumerate(p["va"])]
    pd.DataFrame(rows).to_csv(OUT / "cv_foldref_predictions.csv", index=False)
    json.dump({"best_epochs": be, "median": int(np.median(be))}, open(OUT / "cv_epochs.json", "w"))
    log("best epochs", be, "median", int(np.median(be)))

if STAGE == "t3":
    names = tuple(REGIONS); conds = {"Four-region baseline": names}
    for n in names: conds[f"Single: {n}"] = (n,)
    for n in names: conds[f"Leave one out: {n}"] = tuple(x for x in names if x != n)
    for cond, active in conds.items():
        for p in packs:
            f = CK / f"t3_{cond.replace(' ', '_').replace(':', '')}_f{p['fold']}.csv"
            if f.exists(): continue
            prep(p); xtr, xva = mask_regions(p["xtr"], active), mask_regions(p["xva"], active)
            m, _ = fit_es(xtr, p["ytr"], xva, p["yva"], c.seed + p["fold"])
            tests = {cond: xva}
            if cond == "Four-region baseline":
                tests.update({k: permute(p["xva"], v) for k, v in PERMUTATIONS.items()})
                tests.update({f"Shift {k}": shifted(p["xva"], *v) for k, v in SHIFTS.items()})
            rows = []
            for tn, xt in tests.items():
                pr = m.predict(xt, verbose=0).argmax(1)
                rows += [{"control": "retrained" if tn == cond else "frozen model", "condition": tn, "fold": p["fold"], "source_index": int(s), "true": int(p["yva"][j]), "pred": int(pr[j])} for j, s in enumerate(p["va"])]
            pd.DataFrame(rows).to_csv(f, index=False); log(f"{cond} fold {p['fold']} done")

if STAGE == "cd":
    for label, mode, order in [("C1 fixed schedule", "fixed", "before"), ("C2 inner session split", "inner", "before"), ("D1 augmentation after subtraction", "fixed", "after")]:
        for k, p in enumerate(packs):
            f = CK / f"cd_{label.split()[0]}_f{p['fold']}.csv"
            if f.exists(): continue
            tr, va, bg = p["tr"], p["va"], p["bg"]
            if mode == "inner":
                ts = np.unique(groups[tr]); ivs = ts[np.random.default_rng(mod08.SEED + k).integers(len(ts))]
                itr, iva = tr[groups[tr] != ivs], tr[groups[tr] == ivs]; bgi = fold_ref(itr)
                Xtr, ytr = mod08.train_set(raw, y, itr, bgi, order)
                _, ep = mod08.fit_cnn(tf, Xtr, ytr, mod08.SEED + k, None, raw[iva] - bgi, y[iva])
                Xa, ya = mod08.train_set(raw, y, tr, bg, order); m, _ = mod08.fit_cnn(tf, Xa, ya, mod08.SEED + k, ep)
            else:
                Xa, ya = mod08.train_set(raw, y, tr, bg, order); m, ep = mod08.fit_cnn(tf, Xa, ya, mod08.SEED + k, final_epochs())
            pr = m.predict((raw[va] - bg)[..., None], verbose=0).argmax(1)
            pd.DataFrame([{"analysis": label, "fold": p["fold"], "source_index": int(s), "session": int(groups[s]), "true": int(y[s]), "pred": int(q), "epochs": ep} for s, q in zip(va, pr)]).to_csv(f, index=False)
            log(f"{label} fold {p['fold']} epochs={ep} acc={(pr == y[va]).mean():.4f}")

if STAGE == "comp":
    from sklearn.base import clone
    from sklearn.ensemble import ExtraTreesClassifier, AdaBoostClassifier, HistGradientBoostingClassifier, GradientBoostingClassifier
    from sklearn.tree import DecisionTreeClassifier
    from sklearn.linear_model import LogisticRegression, RidgeClassifier
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
    from sklearn.naive_bayes import GaussianNB
    from sklearn.neural_network import MLPClassifier
    sc = lambda m: Pipeline([("scale", StandardScaler()), ("model", m)]); SEED = 42
    MODELS = {"Random forest": RandomForestClassifier(n_estimators=300, max_features="sqrt", class_weight="balanced", random_state=SEED, n_jobs=-1),
      "RBF SVM": sc(SVC(C=1, kernel="rbf", gamma="scale")), "K-nearest neighbors": sc(KNeighborsClassifier(n_neighbors=5)), "Linear SVM": sc(SVC(C=1, kernel="linear")),
      "Logistic regression": sc(LogisticRegression(max_iter=2000, random_state=SEED)), "Linear discriminant analysis": sc(LinearDiscriminantAnalysis()),
      "Ridge classifier": sc(RidgeClassifier()), "Gaussian naive Bayes": sc(GaussianNB()),
      "MLP (sklearn)": sc(MLPClassifier(hidden_layer_sizes=(128,), max_iter=300, early_stopping=True, random_state=SEED)),
      "Extra trees": ExtraTreesClassifier(n_estimators=300, max_features="sqrt", class_weight="balanced", random_state=SEED, n_jobs=-1),
      "Decision tree": DecisionTreeClassifier(class_weight="balanced", random_state=SEED), "AdaBoost": AdaBoostClassifier(n_estimators=100, learning_rate=0.5, random_state=SEED),
      "Histogram gradient boosting": HistGradientBoostingClassifier(random_state=SEED),
      "Gradient boosting": GradientBoostingClassifier(n_estimators=50, learning_rate=0.10, max_depth=2, random_state=SEED)}
    for p in packs:
        prep(p); xtr, xva = p["xtr"].reshape(len(p["xtr"]), -1), p["xva"].reshape(len(p["va"]), -1)
        for name, base in MODELS.items():
            f = CK / f"comp_{name.replace(' ', '_')}_f{p['fold']}.csv"
            if f.exists(): continue
            pred = clone(base).fit(xtr, p["ytr"]).predict(xva)
            pd.DataFrame({"classifier": name, "fold": p["fold"], "source_index": p["va"], "session": groups[p["va"]], "true": p["yva"], "pred": pred}).to_csv(f, index=False)
            log(f"fold {p['fold']} {name}: acc={(pred == p['yva']).mean():.4f}")

if STAGE == "A":
    REG = list(mod08.REGIONS)
    conds = [("Spatial reference (full frame)", "full", None), ("Four-region baseline", "regions", REG)]
    conds += [(f"Retain {n} only", "regions", [n]) for n in REG] + [(f"Remove {n}", "regions", [m for m in REG if m != n]) for n in REG]
    rows = []
    for p in packs:
        tr, va, bg = p["tr"], p["va"], p["bg"]; dva = raw[va] - bg; Xtr, ytr = mod08.train_set(raw, y, tr, bg)
        add = lambda model, cond, pred: rows.extend({"model": model, "condition": cond, "fold": p["fold"], "source_index": int(i), "session": int(groups[i]), "true": int(y[i]), "pred": int(q)} for i, q in zip(va, pred))
        for name, kind, names in conds:
            A_, B_ = (Xtr.reshape(len(Xtr), -1), dva.reshape(len(va), -1)) if kind == "full" else (mod08.region_vectors(Xtr, names), mod08.region_vectors(dva, names))
            m = mod08.rf().fit(A_, ytr); add("Random forest", name, m.predict(B_))
            if name == "Four-region baseline":
                for pname, order in mod08.PERMUTATIONS.items(): add("Random forest", f"Frozen permutation: {pname}", m.predict(mod08.region_vectors(mod08.permute_regions(dva, order), REG)))
                for sh in [(0, 1), (0, -1), (1, 0), (-1, 0), (0, 2), (0, -2), (2, 0), (-2, 0)]:
                    add("Random forest", f"Registration shift (row {sh[0]:+d}, col {sh[1]:+d})", m.predict(mod08.region_vectors(dva, REG, sh)))
        A_, B_ = mod08.region_summary(Xtr), mod08.region_summary(dva)
        add("Region-mean logistic regression", "Four-region summary", mod08.logreg().fit(A_[:, 0::4], ytr).predict(B_[:, 0::4]))
        add("Region-summary random forest", "Four-region summary", mod08.rf().fit(A_, ytr).predict(B_))
        log(f"fold {p['fold']} done")
    pd.DataFrame(rows).to_csv(OUT / "A_noncnn_ablation_foldref.csv", index=False)

if STAGE == "summary":
    cv = pd.read_csv(OUT / "cv_foldref_predictions.csv"); smap = cv.set_index("source_index").session
    sacc = lambda g: g.groupby("session").apply(lambda q: (q.true == q.pred).mean()).sort_index()
    def pboot(a, b):
        x = (b - a).to_numpy(); r = np.random.default_rng(42); bs = [x[r.integers(0, len(x), len(x))].mean() for _ in range(5000)]
        return 100 * x.mean(), 100 * np.percentile(bs, 2.5), 100 * np.percentile(bs, 97.5)
    def summ(g):
        fa = g.groupby("fold").apply(lambda q: 100 * (q.true == q.pred).mean())
        return 100 * (g.true == g.pred).mean(), fa.mean(), fa.std(ddof=1)
    t3 = pd.concat([cv.assign(control="retrained", condition="Raw full frame")] + [pd.read_csv(f) for f in sorted(glob.glob(str(CK / "t3_*.csv")))])
    t3["session"] = t3.source_index.map(smap); base = t3[(t3.condition == "Four-region baseline") & (t3.control == "retrained")]; b0 = 100 * (base.true == base.pred).mean()
    rows = []
    for cond, g in t3.groupby("condition", sort=False):
        a, mu, sd = summ(g); d, lo, hi = pboot(sacc(base), sacc(g)); rows.append({"condition": cond, "pooled": a, "fold_mean": mu, "fold_sd": sd, "delta_vs_baseline": a - b0, "boot_mean": d, "ci_low": lo, "ci_high": hi})
    pd.DataFrame(rows).round(2).to_csv(OUT / "summary_table4_cnn.csv", index=False)
    cd = pd.concat(pd.read_csv(f) for f in glob.glob(str(CK / "cd_*.csv")))
    pd.DataFrame([{"analysis": a, "pooled": summ(g)[0], "fold_mean": summ(g)[1], "fold_sd": summ(g)[2]} for a, g in cd.groupby("analysis")]).round(2).to_csv(OUT / "summary_controls_3_3.csv", index=False)
    comp = pd.concat(pd.read_csv(f) for f in glob.glob(str(CK / "comp_*.csv"))); comp["session"] = comp.source_index.map(smap); rows = []
    for n, g in comp.groupby("classifier"):
        a, mu, sd = summ(g); d, lo, hi = pboot(sacc(cv), sacc(g)); rows.append({"classifier": n, "pooled": a, "fold_mean": mu, "fold_sd": sd, "minus_CNN": d, "ci_low": lo, "ci_high": hi})
    a, mu, sd = summ(cv); rows.append({"classifier": "Proposed compact CNN", "pooled": a, "fold_mean": mu, "fold_sd": sd})
    pd.DataFrame(rows).sort_values("pooled", ascending=False).round(2).to_csv(OUT / "summary_table8.csv", index=False)
    Aa = pd.read_csv(OUT / "A_noncnn_ablation_foldref.csv")
    pd.DataFrame([{"model": m, "condition": k, "pooled": round(100 * (g.true == g.pred).mean(), 2)} for (m, k), g in Aa.groupby(["model", "condition"], sort=False)]).to_csv(OUT / "summary_section3_2_rf.csv", index=False)
    log("summary written")
