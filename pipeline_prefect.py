"""Pipeline Prefect - Ateliers 3 à 6 (MLOps).

Utilisation :
    python pipeline_prefect.py --flow all
    python pipeline_prefect.py --flow train
    python pipeline_prefect.py --flow evaluate
    python pipeline_prefect.py --flow code
    python pipeline_prefect.py --flow install
    python pipeline_prefect.py --flow api
    python pipeline_prefect.py --flow mlflow
    python pipeline_prefect.py --flow cd
"""

import argparse
import subprocess
import sys
from pathlib import Path

from prefect import flow, task, get_run_logger

from model_pipeline import (
    MLFLOW_TRACKING_URI,
    prepare_data,
    train_model,
    evaluate_model,
    save_model,
    load_model,
)

DEFAULT_DATA = "diabetic_data.csv"
DEFAULT_MODEL = "modele_adaboost_diabete.pkl"

# ----- Configuration Docker (Atelier 6) -----
DOCKER_IMAGE = "aycha_awini_4das10_mlops"
DOCKER_USER = "aychaawini"
DOCKER_CONTAINER = "mlops_api"
DOCKER_PORT = 8000

# On ne scanne QUE les fichiers du projet (sinon l'analyse est très lente).
PROJECT_FILES = ["model_pipeline.py", "main.py", "pipeline_prefect.py"]
TEST_FILE = Path("tests/test_model_pipeline.py")

TEST_CONTENT = '''"""Tests unitaires de model_pipeline."""
import numpy as np
import pandas as pd
import pytest

from model_pipeline import prepare_data, load_model


def test_prepare_data_fichier_absent():
    with pytest.raises(FileNotFoundError):
        prepare_data("fichier_inexistant.csv")


def test_load_model_fichier_absent():
    with pytest.raises(FileNotFoundError):
        load_model("modele_inexistant.pkl")


def test_prepare_data_jeu_synthetique(tmp_path):
    n = 60
    df = pd.DataFrame(
        {
            "change": ["No", "Ch"] * (n // 2),
            "race": ["Caucasian"] * n,
            "diag_1": ["250"] * n,
            "diag_2": ["?"] * n,
            "diag_3": ["?"] * n,
            "time_in_hospital": np.arange(n) % 14 + 1,
            "num_medications": np.arange(n) % 30 + 1,
            "insulin": ["No", "Steady"] * (n // 2),
            "metformin": ["No"] * n,
            "diabetesMed": ["Yes"] * n,
        }
    )
    csv_path = tmp_path / "data.csv"
    df.to_csv(csv_path, index=False)

    X_train, X_test, y_train, y_test, features = prepare_data(str(csv_path))

    assert len(X_train) + len(X_test) == n
    assert len(y_train) == len(X_train)
    assert "time_in_hospital" in features
'''


def _run(cmd, strict=True):
    """Exécute une commande et journalise la sortie dans Prefect."""
    logger = get_run_logger()
    logger.info("Commande : %s", " ".join(cmd))
    result = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if result.stdout:
        logger.info(result.stdout)
    if result.stderr:
        logger.warning(result.stderr)
    if strict and result.returncode != 0:
        raise RuntimeError(f"Échec ({result.returncode}) : {' '.join(cmd)}")
    return result.returncode


# ------------------------------- TASKS (code) -------------------------------
@task(name="Installer les dépendances")
def install_dependencies():
    _run([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"])


@task(name="Formatage du code (black)")
def format_code():
    _run([sys.executable, "-m", "black", *PROJECT_FILES])


@task(name="Qualité du code (flake8)")
def quality_code():
    # strict=False : les avertissements s'affichent sans bloquer le pipeline
    _run(
        [sys.executable, "-m", "flake8", "--max-line-length=100", *PROJECT_FILES],
        strict=False,
    )


@task(name="Sécurité du code (bandit)")
def security_code():
    _run([sys.executable, "-m", "bandit", "-q", *PROJECT_FILES], strict=False)


@task(name="Créer le test unitaire")
def create_unit_test():
    if not TEST_FILE.exists():
        TEST_FILE.parent.mkdir(parents=True, exist_ok=True)
        TEST_FILE.write_text(TEST_CONTENT, encoding="utf-8")
        get_run_logger().info("Fichier de test créé : %s", TEST_FILE)


@task(name="Exécuter les tests unitaires")
def run_unit_tests():
    _run([sys.executable, "-m", "pytest", "-v", str(TEST_FILE)])


# ------------------------------- TASKS (ML) -------------------------------
@task(name="Préparation des données")
def prepare_data_task(data_path: str = DEFAULT_DATA):
    return prepare_data(data_path)


@task(name="Entraînement du modèle")
def train_model_task(X_train, y_train):
    return train_model(X_train, y_train)


@task(name="Sauvegarder le modèle")
def save_model_task(model, model_path: str = DEFAULT_MODEL):
    save_model(model, model_path)


@task(name="Charger le modèle")
def load_model_task(model_path: str = DEFAULT_MODEL):
    return load_model(model_path)


@task(name="Évaluer le modèle")
def evaluate_model_task(model, X_test, y_test):
    return evaluate_model(model, X_test, y_test)


# ------------------------------- TASK (API) -------------------------------
@task(name="Lancer l'API FastAPI")
def launch_api(host: str = "0.0.0.0", port: int = 8000):
    logger = get_run_logger()
    logger.info(
        "API disponible sur http://127.0.0.1:%s/docs (Ctrl+C pour arrêter)", port
    )
    cmd = [
        sys.executable,
        "-m",
        "uvicorn",
        "app:app",
        "--host",
        host,
        "--port",
        str(port),
    ]
    subprocess.run(cmd, check=False)


# ------------------------------- TASK (MLflow) -------------------------------
@task(name="Lancer l'interface MLflow")
def launch_mlflow_ui(host: str = "0.0.0.0", port: int = 5000):
    logger = get_run_logger()
    logger.info("MLflow UI sur http://127.0.0.1:%s (Ctrl+C pour arrêter)", port)
    cmd = [
        sys.executable,
        "-m",
        "mlflow",
        "ui",
        "--backend-store-uri",
        MLFLOW_TRACKING_URI,
        "--host",
        host,
        "--port",
        str(port),
    ]
    subprocess.run(cmd, check=False)


# ------------------------------- TASKS (Docker) -------------------------------
@task(name="Docker : construire l'image")
def docker_build():
    if not Path(DEFAULT_MODEL).is_file():
        raise FileNotFoundError(
            f"{DEFAULT_MODEL} introuvable : lancez d'abord le flow train."
        )
    _run(["docker", "build", "-t", DOCKER_IMAGE, "."])


@task(name="Docker : pousser l'image sur Docker Hub")
def docker_push():
    # Nécessite d'avoir fait « docker login » une fois.
    remote = f"{DOCKER_USER}/{DOCKER_IMAGE}:latest"
    _run(["docker", "tag", DOCKER_IMAGE, remote])
    _run(["docker", "push", remote])


@task(name="Docker : lancer le conteneur")
def docker_run():
    # On supprime l'ancien conteneur s'il existe, puis on relance.
    _run(["docker", "rm", "-f", DOCKER_CONTAINER], strict=False)
    _run(
        [
            "docker",
            "run",
            "-d",
            "--name",
            DOCKER_CONTAINER,
            "-p",
            f"{DOCKER_PORT}:8000",
            DOCKER_IMAGE,
        ]
    )
    get_run_logger().info("API conteneurisée : http://127.0.0.1:%s/docs", DOCKER_PORT)


# ------------------------------- FLOWS -------------------------------
@flow(name="install")
def install_flow():
    """Installation des dépendances."""
    install_dependencies()


@flow(name="code")
def code_flow():
    """Formatage, qualité, sécurité et tests unitaires."""
    format_code()
    quality_code()
    security_code()
    create_unit_test()
    run_unit_tests()


@flow(name="train")
def train_flow(data_path: str = DEFAULT_DATA, model_path: str = DEFAULT_MODEL):
    """Préparation des données + entraînement (+ sauvegarde)."""
    X_train, X_test, y_train, y_test, _ = prepare_data_task(data_path)
    model = train_model_task(X_train, y_train)
    save_model_task(model, model_path)


@flow(name="evaluate")
def evaluate_flow(data_path: str = DEFAULT_DATA, model_path: str = DEFAULT_MODEL):
    """Chargement du modèle + évaluation."""
    _, X_test, _, y_test, _ = prepare_data_task(data_path)
    model = load_model_task(model_path)
    evaluate_model_task(model, X_test, y_test)


@flow(name="all")
def all_flow(data_path: str = DEFAULT_DATA, model_path: str = DEFAULT_MODEL):
    """Pipeline complet : dépendances, code, puis préparer/entraîner/évaluer."""
    install_dependencies()
    format_code()
    quality_code()
    security_code()
    create_unit_test()
    run_unit_tests()
    X_train, X_test, y_train, y_test, _ = prepare_data_task(data_path)
    model = train_model_task(X_train, y_train)
    save_model_task(model, model_path)
    evaluate_model_task(model, X_test, y_test)


@flow(name="api")
def api_flow():
    """Lancement de l'API FastAPI."""
    launch_api()


@flow(name="mlflow")
def mlflow_flow():
    """Lancement de l'interface MLflow."""
    launch_mlflow_ui()


@flow(name="cd")
def cd_flow():
    """Livraison continue : construire, publier et lancer l'image Docker."""
    docker_build()
    docker_push()
    docker_run()


# ------------------------------- SCRIPT -------------------------------
FLOWS = {
    "all": all_flow,
    "train": train_flow,
    "entrainement": train_flow,
    "evaluate": evaluate_flow,
    "code": code_flow,
    "install": install_flow,
    "api": api_flow,
    "mlflow": mlflow_flow,
    "cd": cd_flow,
}


def main():
    parser = argparse.ArgumentParser(description="Pipeline Prefect")
    parser.add_argument("--flow", choices=FLOWS.keys(), default="all")
    args = parser.parse_args()
    FLOWS[args.flow]()


if __name__ == "__main__":
    main()
