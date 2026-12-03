"""Flask server: serves the web page (../frontend) and the JSON API used by it."""
import json, os
import numpy as np, joblib
from flask import Flask, jsonify, request, send_from_directory
from ids_core import COLS, parse_records  # noqa: F401  (ids_core must be importable to unpickle the model)

BASE = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE, "model")
FRONT = os.path.join(BASE, "..", "frontend")

app = Flask(__name__, static_folder=None)
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024  # reject uploads over 10 MB

model = joblib.load(os.path.join(MODEL_DIR, "ids_model.joblib"))
metrics = json.load(open(os.path.join(MODEL_DIR, "metrics.json")))
samples = json.load(open(os.path.join(MODEL_DIR, "samples.json")))


def py(values):
    """numpy numbers -> plain Python numbers so JSON can handle them."""
    return [v.item() if hasattr(v, "item") else v for v in values]


def err(msg, code=400):
    return jsonify({"error": msg}), code


def get_text():
    """Accept an uploaded file ('file'), or JSON/form field 'text'."""
    if "file" in request.files:
        raw = request.files["file"].read()
        try:
            return raw.decode("utf-8-sig")
        except UnicodeDecodeError:
            raise ValueError("File is not plain text/CSV.")
    data = request.get_json(silent=True) or request.form
    return (data.get("text") or "") if data else ""


@app.get("/")
def index():
    return send_from_directory(FRONT, "index.html")


@app.get("/api/health")
def health():
    return jsonify({"status": "ok"})


@app.get("/api/model")
def model_info():
    return jsonify({k: metrics[k] for k in ("split", "binary", "multiclass_accuracy", "per_class", "classes",
                                            "selected_features", "n_selected", "n_total", "top_encoded_features",
                                            "rows_train", "rows_test")})


@app.get("/api/samples")
def get_samples():
    return jsonify({"columns": COLS, "samples": samples})


@app.post("/api/analyze")
def analyze():
    try:
        df = parse_records(get_text())
    except ValueError as e:
        return err(str(e))
    labels, p_attack, _ = model.predict(df)
    counts = {c: int((labels == c).sum()) for c in model.classes}
    rows = []
    for i in np.argsort(-p_attack)[:200]:  # the 200 most suspicious rows
        rows.append({"row": int(i) + 1, "label": str(labels[i]), "attack_probability": round(float(p_attack[i]), 4),
                     "record": py(df.iloc[i].tolist())})
    n_att = int((labels != "normal").sum())
    return jsonify({"total": len(df), "attacks": n_att, "normal": len(df) - n_att, "counts": counts,
                    "rows": [r for r in rows if r["label"] != "normal"] or rows[:20],
                    "showing": "attacks" if n_att else "normal-sample"})


@app.post("/api/explain")
def explain():
    body = request.get_json(silent=True) or {}
    rec = body.get("record")
    if not isinstance(rec, list) or len(rec) != 41:
        return err("Send a 'record' list with exactly 41 values.")
    try:
        df = parse_records(",".join(str(v) for v in rec))
    except ValueError as e:
        return err(str(e))
    labels, p_attack, _ = model.predict(df)
    out = model.explain(df)
    out.update({"label": str(labels[0]), "attack_probability": round(float(p_attack[0]), 4)})
    return jsonify(out)


@app.errorhandler(413)
def too_big(_):
    return err("File too large (max 10 MB).", 413)


@app.errorhandler(Exception)
def crash(e):
    if hasattr(e, "code") and isinstance(e.code, int):  # normal HTTP errors (404 etc.)
        return err(getattr(e, "description", "Error"), e.code)
    app.logger.exception(e)
    return err("Something went wrong on the server.", 500)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)), debug=False)
