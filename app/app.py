"""Application web Flask : prédiction du risque de diabète + profil K-Means."""
import json
import math
from pathlib import Path

import joblib
import pandas as pd
from flask import Flask, jsonify, render_template, request

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR.parent / "models"

model = joblib.load(MODELS_DIR / "model.joblib")
kmeans = joblib.load(MODELS_DIR / "kmeans.joblib")
with open(MODELS_DIR / "metadata.json", encoding="utf-8") as f:
    META = json.load(f)

FEATURES = META["features"]
THRESHOLD = META["threshold"]

# Libellé, unité, bornes acceptées, caractère optionnel (0 / vide = non mesuré -> imputé)
FIELDS = {
    "pregs": {"label": "Nombre de grossesses", "unit": "", "min": 0, "max": 20, "step": 1, "optional": False},
    "plas": {"label": "Glycémie (2 h après HGPO)", "unit": "mg/dL", "min": 40, "max": 250, "step": 1, "optional": False},
    "pres": {"label": "Pression artérielle diastolique", "unit": "mm Hg", "min": 30, "max": 140, "step": 1, "optional": True},
    "skin": {"label": "Pli cutané du triceps", "unit": "mm", "min": 5, "max": 80, "step": 1, "optional": True},
    "test": {"label": "Insuline sérique (2 h)", "unit": "µU/mL", "min": 10, "max": 900, "step": 1, "optional": True},
    "BMI": {"label": "Indice de masse corporelle", "unit": "kg/m²", "min": 15, "max": 70, "step": 0.1, "optional": False},
    "pedi": {"label": "Fonction pedigree (antécédents)", "unit": "", "min": 0.05, "max": 2.5, "step": 0.001, "optional": False},
    "Age": {"label": "Âge", "unit": "ans", "min": 21, "max": 100, "step": 1, "optional": False},
}

app = Flask(__name__)


def parse_patient(payload):
    """Valide la saisie et renvoie (dict de valeurs, liste d'erreurs)."""
    values, errors = {}, []
    for name, spec in FIELDS.items():
        raw = payload.get(name)
        if raw in (None, ""):
            if spec["optional"]:
                values[name] = math.nan
            else:
                errors.append(f"{spec['label']} est obligatoire.")
            continue
        try:
            value = float(raw)
        except (TypeError, ValueError):
            errors.append(f"{spec['label']} doit être un nombre.")
            continue
        if spec["optional"] and value == 0:
            values[name] = math.nan
            continue
        if not spec["min"] <= value <= spec["max"]:
            errors.append(f"{spec['label']} doit être entre {spec['min']} et {spec['max']}.")
            continue
        values[name] = value
    return values, errors


def risk_level(proba):
    if proba < THRESHOLD:
        return "faible"
    if proba < 0.6:
        return "modéré"
    return "élevé"


def compare_to_medians(values):
    """Situe chaque mesure par rapport aux médianes des deux classes."""
    healthy = META["medians_by_class"]["non_diabetique"]
    diabetic = META["medians_by_class"]["diabetique"]
    factors = []
    for name in META["feature_importance"]:
        value = values[name]
        if math.isnan(value):
            continue
        low, high = healthy[name], diabetic[name]
        position = (value - low) / (high - low) if high != low else 0.0
        factors.append({
            "feature": name,
            "label": FIELDS[name]["label"],
            "unit": FIELDS[name]["unit"],
            "value": value,
            "median_non_diabetic": low,
            "median_diabetic": high,
            "position": round(position, 2),
            "status": "défavorable" if position >= 1 else ("intermédiaire" if position > 0 else "favorable"),
        })
    return factors


@app.get("/")
def index():
    return render_template("index.html", fields=FIELDS, meta=META)


@app.get("/api/info")
def info():
    return jsonify(META)


@app.post("/api/predict")
def predict():
    values, errors = parse_patient(request.get_json(silent=True) or {})
    if errors:
        return jsonify({"errors": errors}), 400

    patient = pd.DataFrame([values], columns=FEATURES)
    proba = float(model.predict_proba(patient)[0, 1])
    cluster_id = str(int(kmeans.predict(patient)[0]))

    return jsonify({
        "probability": round(proba, 4),
        "threshold": THRESHOLD,
        "prediction": int(proba >= THRESHOLD),
        "risk_level": risk_level(proba),
        "cluster": {"id": cluster_id, **META["clusters"][cluster_id]},
        "factors": compare_to_medians(values),
        "imputed": [FIELDS[k]["label"] for k, v in values.items() if math.isnan(v)],
    })


if __name__ == "__main__":
    app.run(debug=True, port=5000)
