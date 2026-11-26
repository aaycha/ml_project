"""Tests unitaires de model_pipeline."""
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
