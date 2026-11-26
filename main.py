import argparse

from model_pipeline import (
    prepare_data,
    train_model,
    evaluate_model,
    save_model,
    load_model,
)


def main():
    parser = argparse.ArgumentParser(
        description="Pipeline de classification AdaBoost - Diabetes dataset"
    )
    parser.add_argument(
        "--action",
        choices=["train", "evaluate"],
        default="train",
        help="train : entraîne, évalue et sauvegarde ; evaluate : recharge et évalue.",
    )
    parser.add_argument(
        "--data",
        default="diabetic_data.csv",
        help="Chemin vers le fichier CSV.",
    )
    parser.add_argument(
        "--model",
        default="modele_adaboost_diabete.pkl",
        help="Chemin du modèle sauvegardé.",
    )
    args = parser.parse_args()

    X_train, X_test, y_train, y_test, features = prepare_data(args.data)

    if args.action == "train":
        model = train_model(X_train, y_train)
        evaluate_model(model, X_test, y_test)
        save_model(model, args.model)
    else:
        model = load_model(args.model)
        evaluate_model(model, X_test, y_test)


if __name__ == "__main__":
    main()
