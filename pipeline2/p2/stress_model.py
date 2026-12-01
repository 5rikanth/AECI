"""
Stress classifier: training helpers (pure numpy/sklearn, testable without GPU) and the inference wrapper.

Model = StandardScaler + LogisticRegression on one representation of the frozen speech model:
a single transformer layer, or the mean of all / the middle layers. The representation and the
regularisation strength are chosen on the VALIDATION speakers only; test sets are never used for choices.
"""
import datetime
import os

import numpy as np

MODEL_FILE = "stress_clf.joblib"


# ------------------------------------------------------------------ feature views
def feature_specs(n_layers):
    specs = [("layer", i) for i in range(n_layers)]
    specs += [("mean_all", None), ("mean_mid", None)]
    return specs


def apply_spec(X, spec):
    """X: (n, layers, hidden) or (layers, hidden) -> (n, hidden) / (hidden,)."""
    single = X.ndim == 2
    X3 = X[None] if single else X
    kind, i = spec
    L = X3.shape[1]
    if kind == "layer":
        out = X3[:, i]
    elif kind == "mean_all":
        out = X3.mean(axis=1)
    elif kind == "mean_mid":
        out = X3[:, L // 3: max(L // 3 + 1, (2 * L) // 3 + 1)].mean(axis=1)
    else:
        raise ValueError(spec)
    return out[0] if single else out


def spec_name(spec):
    return f"layer{spec[1]}" if spec[0] == "layer" else spec[0]


# ------------------------------------------------------------------ metrics
def auc(y, p):
    from sklearn.metrics import roc_auc_score
    y = np.asarray(y)
    return float(roc_auc_score(y, p)) if len(set(y.tolist())) == 2 else float("nan")


def youden_threshold(y, p):
    """Threshold maximising TPR - FPR (= balanced accuracy) on validation data."""
    from sklearn.metrics import roc_curve
    fpr, tpr, thr = roc_curve(y, p)
    k = int(np.argmax(tpr - fpr))
    return float(min(max(thr[k], 0.0), 1.0))


def threshold_at_fpr(y, p, max_fpr=0.05):
    from sklearn.metrics import roc_curve
    fpr, tpr, thr = roc_curve(y, p)
    ok = np.where(fpr <= max_fpr)[0]
    k = ok[np.argmax(tpr[ok])] if len(ok) else int(np.argmin(fpr))
    return float(min(max(thr[k], 0.0), 1.0))


def binary_metrics(y, p, thr):
    y = np.asarray(y).astype(int)
    pred = (np.asarray(p) >= thr).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum()); tn = int(((pred == 0) & (y == 0)).sum())
    fp = int(((pred == 1) & (y == 0)).sum()); fn = int(((pred == 0) & (y == 1)).sum())
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    spec = tn / (tn + fp) if tn + fp else 0.0
    return {"n": int(len(y)), "positives": int(y.sum()), "auc": round(auc(y, p), 4),
            "accuracy": round((tp + tn) / max(len(y), 1), 4), "balanced_accuracy": round((rec + spec) / 2, 4),
            "precision": round(prec, 4), "recall": round(rec, 4), "specificity": round(spec, 4),
            "f1": round(2 * prec * rec / (prec + rec), 4) if prec + rec else 0.0,
            "tp": tp, "fp": fp, "tn": tn, "fn": fn, "threshold": round(float(thr), 4)}


# ------------------------------------------------------------------ training
def make_clf(C=1.0):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    return make_pipeline(StandardScaler(), LogisticRegression(C=C, class_weight="balanced", max_iter=3000))


def select_and_fit(X_tr, y_tr, X_va, y_va, Cs=(0.01, 0.1, 1.0), log=print):
    """Try every representation x C on the validation set; return the best fitted model + the search table."""
    table, best = [], None
    for spec in feature_specs(X_tr.shape[1]):
        a_tr, a_va = apply_spec(X_tr, spec), apply_spec(X_va, spec)
        for C in Cs:
            clf = make_clf(C).fit(a_tr, y_tr)
            v = auc(y_va, clf.predict_proba(a_va)[:, 1])
            table.append({"features": spec_name(spec), "C": C, "val_auc": round(v, 4)})
            if best is None or v > best[0]:
                best = (v, spec, C, clf)
        log(f"[train] {spec_name(spec):9s} best val AUC so far {best[0]:.4f} ({spec_name(best[1])}, C={best[2]})")
    return best, table


def save_model(model_dir, clf, spec, backbone, max_seconds, thresholds, metrics, search_table, label_note):
    import joblib
    import sklearn
    os.makedirs(model_dir, exist_ok=True)
    bundle = {"clf": clf, "spec": list(spec), "backbone": backbone, "max_seconds": max_seconds,
              "thresholds": thresholds, "metrics": metrics, "search": search_table, "label_note": label_note,
              "trained_at": datetime.datetime.now().isoformat(timespec="seconds"),
              "sklearn_version": sklearn.__version__}
    path = os.path.join(model_dir, MODEL_FILE)
    joblib.dump(bundle, path)
    return path


def load_bundle(model_dir):
    import joblib
    path = os.path.join(model_dir, MODEL_FILE)
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Stress model not trained yet ({path}). Run train_pipeline2.bat first.")
    b = joblib.load(path)
    b["spec"] = tuple(b["spec"])
    return b


def predict_from_embedding(bundle, emb):
    """emb: (layers, hidden) -> probability of 'stressed'."""
    x = apply_spec(np.asarray(emb, dtype=np.float32), bundle["spec"])[None]
    return float(bundle["clf"].predict_proba(x)[0, 1])


# ------------------------------------------------------------------ inference wrapper
class StressModel:
    """Loads the trained classifier + its speech backbone. predict(wav16) -> dict."""

    def __init__(self, model_dir, device="auto", log=print, embedder=None):
        self.model_dir, self.device, self.log = model_dir, device, log
        self.bundle = None
        self.embedder = embedder

    def load(self):
        if self.bundle is None:
            self.bundle = load_bundle(self.model_dir)
        if self.embedder is None:
            from .features import Embedder
            self.embedder = Embedder(self.bundle["backbone"], fallback=None, device=self.device,
                                     max_seconds=self.bundle.get("max_seconds", 8.0), log=self.log)
        self.embedder.load()
        return self

    def unload(self):
        if self.embedder is not None:
            self.embedder.unload()

    def predict(self, wav16):
        self.load()
        p = predict_from_embedding(self.bundle, self.embedder.embed(wav16))
        th = self.bundle["thresholds"]
        return {"status": "ok", "prob": round(p, 4), "threshold": th["balanced"], "high_threshold": th["high_precision"],
                "stressed": p >= th["balanced"], "strongly_stressed": p >= th["high_precision"],
                "model": f'{self.bundle["backbone"]} + logistic regression ({spec_name(self.bundle["spec"])})',
                "note": "Trained on acted/collected emotion audio with a stress proxy label; not calibrated on real calls."}
