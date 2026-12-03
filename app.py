"""API REST FastAPI - exposition de la fonction predict (Atelier 4)."""
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from model_pipeline import load_model, predict_model

MODEL_PATH = "modele_adaboost_diabete.pkl"

app = FastAPI(
    title="API Diabète - AdaBoost",
    description="Prédiction du changement de traitement (Ch / No).",
)

# Chargement du modèle entraîné depuis le disque
try:
    model = load_model(MODEL_PATH)
except FileNotFoundError:
    model = None


class PatientData(BaseModel):
    """Caractéristiques d'un patient (variables finales du modèle)."""

    diabetesMed: str = "Yes"
    diag_1: str = "250"
    diag_2: str = "Unknown"
    diag_3: str = "Unknown"
    glimepiride: str = "No"
    glipizide: str = "No"
    glyburide: str = "No"
    insulin: str = "Steady"
    metformin: str = "No"
    num_medications: int = 10
    pioglitazone: str = "No"
    rosiglitazone: str = "No"
    time_in_hospital: int = 3


@app.get("/")
def root():
    """Vérifie que l'API fonctionne."""
    return {"status": "ok", "message": "API de prédiction opérationnelle"}


@app.post("/predict")
def predict(data: PatientData):
    """Effectue une prédiction à partir des caractéristiques d'un patient."""
    if model is None:
        raise HTTPException(
            status_code=503,
            detail=f"Modèle introuvable : {MODEL_PATH}. Entraînez-le d'abord.",
        )
    try:
        return predict_model(model, data.model_dump())
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Erreur de prédiction : {exc}",
        ) from exc
