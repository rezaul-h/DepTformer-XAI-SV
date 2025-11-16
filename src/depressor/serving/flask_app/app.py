# src/depressor/serving/flask_app/app.py
from __future__ import annotations
import os
from typing import List
from flask import Flask, jsonify, request, render_template
from flask_cors import CORS

from ...inference.predictor import Predictor, InferenceError

# Environment configuration
# CKPT_DIRS: comma-separated list of checkpoint directories (ensemble if >1)
# MAX_LEN: tokenizer max length (default 256)
CKPT_DIRS = os.environ.get("CKPT_DIRS", "").strip()
MAX_LEN = int(os.environ.get("MAX_LEN", "256"))

if not CKPT_DIRS:
    raise RuntimeError("Set CKPT_DIRS env var to one or more checkpoint directories (comma-separated).")

ckpt_dirs: List[str] = [x for x in CKPT_DIRS.split(",") if x.strip()]
predictor = Predictor(ckpt_dirs=ckpt_dirs, max_length=MAX_LEN)

app = Flask(__name__, template_folder="templates", static_folder="static")
CORS(app)


@app.get("/health")
def health():
    return jsonify({
        "status": "ok",
        "device": str(predictor.device),
        "task": predictor.task,
        "class_names": predictor.class_names,
        "ckpt_dirs": ckpt_dirs,
    })


@app.post("/predict")
def predict():
    try:
        payload = request.get_json(force=True, silent=False) or {}
        texts = payload.get("texts") or []
        if not isinstance(texts, list) or not texts:
            return jsonify({"error": "texts: non-empty list required"}), 400
        res = predictor.predict(texts)
        return jsonify(res)
    except InferenceError as e:
        return jsonify({"error": str(e)}), 400
    except Exception as e:
        return jsonify({"error": f"internal: {e}"}), 500


@app.post("/explain")
def explain():
    try:
        payload = request.get_json(force=True, silent=False) or {}
        text = payload.get("text")
        target_class = payload.get("target_class")
        num_features = int(payload.get("num_features", 10))
        num_samples = int(payload.get("num_samples", 500))
        if not text or not isinstance(text, str):
            return jsonify({"error": "text: string required"}), 400
        exp = predictor.explain(
            text=text,
            target_class=target_class,
            num_features=num_features,
            num_samples=num_samples,
        )
        return jsonify(exp)
    except InferenceError as e:
        return jsonify({"error": str(e)}), 400
    except Exception as e:
        return jsonify({"error": f"internal: {e}"}), 500


@app.get("/")
def index():
    # Minimal web UI
    return render_template("index.html", task=predictor.task, classes=predictor.class_names)


def create_app():
    """For gunicorn: `gunicorn depressor.serving.flask_app.app:create_app()`"""
    return app
