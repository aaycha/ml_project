import os
from pathlib import Path
from typing import Dict, Tuple, Any

import joblib
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd

from mlflow.models import infer_signature
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OrdinalEncoder, StandardScaler, LabelEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.ensemble import AdaBoostClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report,
    confusion_matrix,
)

# ----------------------------- Configuration MLflow -----------------------------
# Backend SQLite (étape 03) : l'interface doit utiliser la même base.
MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db")
MLFLOW_EXPERIMENT = "diabetes_adaboost"


def setup_mlflow() -> None:
    """Configure MLflow : base de suivi et nom de l'expérience."""
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(MLFLOW_EXPERIMENT)


def _start_run(model: Pipeline = None, run_name: str = "run"):
    """Reprend le run d'entraînement du modèle s'il existe, sinon en crée un."""
    setup_mlflow()
    run_id = getattr(model, "mlflow_run_id", None)
    if run_id:
        try:
            return mlflow.start_run(run_id=run_id)
        except Exception:
            pass  # run introuvable (base supprimée) : on en crée un nouveau
    return mlflow.start_run(run_name=run_name)


def _log_sklearn_model(model: Pipeline, X_example: pd.DataFrame) -> None:
    """
    Enregistre le modèle dans MLflow (compatible MLflow 2 et 3).

    Le format cloudpickle est utilisé car le format skops par défaut de
    MLflow 3 refuse les arbres de décision d'AdaBoost (types non approuvés).
    """
    # Colonnes numériques en float : évite l'avertissement sur les entiers
    # et les erreurs de schéma si une valeur manque à l'inférence.
    numeric_cols = X_example.select_dtypes(include=["number"]).columns
    X_example = X_example.astype({col: "float64" for col in numeric_cols})

    signature = infer_signature(X_example, model.predict(X_example))
    try:
        mlflow.sklearn.log_model(
            model,
            name="model",
            signature=signature,
            input_example=X_example,
            serialization_format=mlflow.sklearn.SERIALIZATION_FORMAT_CLOUDPICKLE,
        )
    except TypeError:
        mlflow.sklearn.log_model(
            model,
            artifact_path="model",
            signature=signature,
            input_example=X_example,
            serialization_format=mlflow.sklearn.SERIALIZATION_FORMAT_CLOUDPICKLE,
        )


# ----------------------------- Données et modèle -----------------------------
# Variables finales retenues dans le notebook (sélection d'au moins deux méthodes).
FEATURES_FINALES = [
    "diabetesMed",
    "diag_1",
    "diag_2",
    "diag_3",
    "glimepiride",
    "glipizide",
    "glyburide",
    "insulin",
    "metformin",
    "num_medications",
    "pioglitazone",
    "rosiglitazone",
    "time_in_hospital",
]

COLONNES_A_SUPPRIMER = [
    "weight",
    "payer_code",
    "medical_specialty",
    "max_glu_serum",
    "A1Cresult",
    "encounter_id",
    "patient_nbr",
]

# LabelEncoder trie les classes par ordre alphabétique : Ch -> 0, No -> 1
LABELS_CIBLE = {0: "Ch", 1: "No"}


def prepare_data(
    data_path: str,
    test_size: float = 0.20,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, list]:
    """
    Charge et prépare le dataset.

    Étapes : remplacement de '?' par NaN, suppression des colonnes inutilisées,
    imputation de race et des diagnostics, sélection des 13 variables finales,
    encodage de la cible et séparation stratifiée Train/Test.

    Retourne X_train, X_test, y_train, y_test et les noms des variables.
    """
    path = Path(data_path)
    if not path.is_file():
        raise FileNotFoundError(
            f"Dataset introuvable : {path.resolve()}. "
            "Vérifiez le chemin passé avec --data."
        )

    df = pd.read_csv(path)
    if "change" not in df.columns:
        raise ValueError("La colonne cible 'change' est absente du dataset.")

    df = df.replace("?", np.nan)
    df = df.drop(columns=COLONNES_A_SUPPRIMER, errors="ignore").copy()

    # Même traitement des valeurs manquantes que dans le notebook.
    if "race" in df.columns:
        mode_race = df["race"].mode(dropna=True)
        if not mode_race.empty:
            df["race"] = df["race"].fillna(mode_race.iloc[0])

    for col in ("diag_1", "diag_2", "diag_3"):
        if col in df.columns:
            df[col] = df[col].fillna("Unknown")

    # Conserver uniquement les variables finales disponibles dans le fichier.
    features = [col for col in FEATURES_FINALES if col in df.columns]
    if not features:
        raise ValueError("Aucune des variables finales attendues n'est présente.")
    missing_features = sorted(set(FEATURES_FINALES) - set(features))
    if missing_features:
        print("Attention - variables absentes :", missing_features)

    df = df.dropna(subset=["change"]).copy()
    X = df[features].copy()

    # La cible du notebook contient deux classes (No / Ch).
    encoder_target = LabelEncoder()
    y = pd.Series(
        encoder_target.fit_transform(df["change"].astype(str)),
        index=df.index,
        name="change",
    )

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )

    print("Dataset chargé :", df.shape)
    print("Variables utilisées :", features)
    print("X_train :", X_train.shape, "| X_test :", X_test.shape)
    print("Distribution de la cible :")
    print(y.value_counts(normalize=True).round(4))

    return X_train, X_test, y_train, y_test, features


def train_model(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    random_state: int = 42,
    n_estimators: int = 100,
    learning_rate: float = 0.1,
) -> Pipeline:
    """
    Entraîne le modèle AdaBoost et suit l'exécution avec MLflow.

    Le prétraitement est placé dans un Pipeline : les imputations, la
    standardisation et l'OrdinalEncoder sont appris uniquement sur Train.
    MLflow enregistre les hyperparamètres, la métrique d'entraînement et le modèle.
    """
    numeric_features = X_train.select_dtypes(include=["number"]).columns.tolist()
    categorical_features = [
        col for col in X_train.columns if col not in numeric_features
    ]

    numeric_pipeline = Pipeline(
        steps=[
            ("imputation", SimpleImputer(strategy="median")),
            ("standardisation", StandardScaler()),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            ("imputation", SimpleImputer(strategy="most_frequent")),
            (
                "encodage",
                OrdinalEncoder(
                    handle_unknown="use_encoded_value",
                    unknown_value=-1,
                ),
            ),
        ]
    )

    transformers = []
    if numeric_features:
        transformers.append(("numeriques", numeric_pipeline, numeric_features))
    if categorical_features:
        transformers.append(("categoriels", categorical_pipeline, categorical_features))

    preprocessor = ColumnTransformer(transformers=transformers)

    model = Pipeline(
        steps=[
            ("pretraitement", preprocessor),
            (
                "classification",
                AdaBoostClassifier(
                    n_estimators=n_estimators,
                    learning_rate=learning_rate,
                    random_state=random_state,
                ),
            ),
        ]
    )

    setup_mlflow()
    with mlflow.start_run(run_name="adaboost_training") as run:
        # Hyperparamètres et informations sur les données
        mlflow.log_param("model_type", "AdaBoostClassifier")
        mlflow.log_param("n_estimators", n_estimators)
        mlflow.log_param("learning_rate", learning_rate)
        mlflow.log_param("random_state", random_state)
        mlflow.log_param("n_features", X_train.shape[1])
        mlflow.log_param("n_train_samples", X_train.shape[0])

        model.fit(X_train, y_train)

        # Métrique d'entraînement et enregistrement du modèle
        mlflow.log_metric("train_accuracy", model.score(X_train, y_train))
        _log_sklearn_model(model, X_train.head(5))

        # Permet de retrouver ce run lors de l'évaluation
        model.mlflow_run_id = run.info.run_id

    print("Entraînement AdaBoost terminé.")
    print("Run MLflow :", model.mlflow_run_id)
    return model


def evaluate_model(
    model: Pipeline,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> Dict[str, Any]:
    """
    Évalue le modèle et retourne les principales métriques.

    Les métriques sont : Accuracy, Precision, Recall, F1-score et ROC-AUC.
    Elles sont aussi enregistrées dans MLflow.
    """
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, zero_division=0),
        "recall": recall_score(y_test, y_pred, zero_division=0),
        "f1_score": f1_score(y_test, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_test, y_proba),
    }
    report = classification_report(y_test, y_pred, zero_division=0)

    print("\n========== ÉVALUATION DU MODÈLE ==========")
    for name, value in metrics.items():
        print(f"{name:12s}: {value:.4f}")

    print("\nRapport de classification :")
    print(report)
    print("Matrice de confusion :")
    print(confusion_matrix(y_test, y_pred))

    with _start_run(model, run_name="adaboost_evaluation"):
        for name, value in metrics.items():
            mlflow.log_metric(name, float(value))
        mlflow.log_text(report, "classification_report.txt")

    return metrics


def predict_model(model: Pipeline, features: Dict[str, Any]) -> Dict[str, Any]:
    """
    Prédit la classe (Ch / No) pour un patient décrit par un dictionnaire.

    Cette fonction est exposée par l'API REST (app.py, route /predict).
    """
    X = pd.DataFrame([features])
    pred = int(model.predict(X)[0])
    proba = model.predict_proba(X)[0]
    return {
        "prediction": pred,
        "label": LABELS_CIBLE[pred],
        "probabilites": {
            LABELS_CIBLE[i]: round(float(p), 4) for i, p in enumerate(proba)
        },
    }


def save_model(
    model: Pipeline,
    model_path: str = "modele_adaboost_diabete.pkl",
) -> None:
    """Sauvegarde le pipeline complet avec joblib (et l'enregistre dans MLflow)."""
    path = Path(model_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)
    print(f"Modèle sauvegardé : {path.resolve()}")

    if getattr(model, "mlflow_run_id", None):
        with _start_run(model):
            mlflow.log_artifact(str(path), artifact_path="saved_model")


def load_model(model_path: str = "modele_adaboost_diabete.pkl") -> Pipeline:
    """Charge un pipeline précédemment sauvegardé avec joblib."""
    path = Path(model_path)
    if not path.is_file():
        raise FileNotFoundError(f"Modèle introuvable : {path.resolve()}")
    model = joblib.load(path)
    print(f"Modèle chargé : {path.resolve()}")
    return model
