import argparse
import json
import os

from joblib import dump
from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)

    X, y = load_digits(return_X_y=True)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=a.seed
    )
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    model.fit(X_train, y_train)
    acc = accuracy_score(y_test, model.predict(X_test))

    dump(model, os.path.join(a.out, "model.joblib"))
    with open(os.path.join(a.out, "metrics.json"), "w") as f:
        json.dump({"seed": a.seed, "accuracy": acc, "n_train": len(y_train)}, f)
    print(f"done accuracy={acc:.4f}")


if __name__ == "__main__":
    main()
