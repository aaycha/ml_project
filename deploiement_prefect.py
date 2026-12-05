"""Déploiements Prefect planifiés (Étape 05)."""
from prefect import serve

from pipeline_prefect import (
    all_flow,
    train_flow,
    evaluate_flow,
    code_flow,
    install_flow,
    api_flow,
    mlflow_flow,
    cd_flow,
)

if __name__ == "__main__":
    serve(
        # Pipeline complet : tous les jours à 02h00
        all_flow.to_deployment(
            name="ml-pipeline-all",
            cron="0 2 * * *",
            tags=["full-pipeline", "mlops"],
        ),
        train_flow.to_deployment(
            name="ml-pipeline-train", tags=["training", "mlops"]
        ),
        evaluate_flow.to_deployment(
            name="ml-pipeline-evaluate", tags=["evaluation", "mlops"]
        ),
        code_flow.to_deployment(
            name="ml-pipeline-code", tags=["code-quality", "mlops"]
        ),
        install_flow.to_deployment(
            name="ml-pipeline-install", tags=["setup", "mlops"]
        ),
        # API FastAPI et interface MLflow : lancement manuel (pas de cron)
        api_flow.to_deployment(
            name="ml-pipeline-api", tags=["api", "mlops"]
        ),
        mlflow_flow.to_deployment(
            name="ml-pipeline-mlflow", tags=["mlflow", "mlops"]
        ),
        # Livraison continue Docker : build, push et lancement du conteneur
        cd_flow.to_deployment(
            name="ml-pipeline-cd", tags=["docker", "cd", "mlops"]
        ),
    )
