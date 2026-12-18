import argparse
import json
import sys
from pathlib import Path

import joblib

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.cluster import MiniBatchKMeans
from sklearn.mixture import GaussianMixture
from sklearn.metrics import f1_score
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]

sys.path.insert(0, str(ROOT / "src/preprocessing"))

from optimized_pipeline import (
    load_optimized_development,
    make_optimized_pipeline,
)

ESTIMATORS = {
    "LogisticRegression": LogisticRegression,
    "DecisionTreeClassifier": DecisionTreeClassifier,
    "RandomForestClassifier": RandomForestClassifier,
    "MiniBatchKMeans": MiniBatchKMeans,
    "GaussianMixture": GaussianMixture,
}


def regenerate(task, plan):

    path = ROOT / "gui" / task / "model_inventory.json"

    inventory = json.loads(
        path.read_text(encoding="utf-8-sig")
    )

    X, y, V, vy, groups = load_optimized_development(task)

    assert len(X) == 56354
    assert len(V) == 11284

    expected_features = 18 if task == "classification" else 8

    assert X.shape[1] == expected_features

    for name, config in inventory.items():

        if task == "classification":

            if "fitted_parameters" not in config:
                continue

            estimator = config["estimator"]
            params = config["fitted_parameters"]

        else:

            if not config["model_parameters"]:
                continue

            estimator = config["model_type"]
            params = config["model_parameters"]

        model = ESTIMATORS[estimator](**params)

        pipeline = make_optimized_pipeline(
            task=task,
            model=model,
            dense=(estimator == "GaussianMixture"),
        )

        print("\nModel:", name)
        print("Estimator:", estimator)
        print("Training rows:", len(X))
        print("Features:", X.shape[1])

        if plan:
            print("Training: SKIPPED")
            print("Configuration: VERIFIED")
            continue

        output = (
            ROOT / "outputs" / "milestone2"
            / "regenerated_current"
            / task / name / "pipeline.joblib"
        )

        if output.exists():
            raise FileExistsError(output)

        with threadpool_limits(limits=4):

            if task == "classification":

                pipeline.fit(X, y)

                predictions = pipeline.predict(V)

                print("Validation F1:",
                      f1_score(vy, predictions))

            else:

                pipeline.fit(X)

                labels = pipeline.predict(V)

                print("Validation predictions:", len(labels))

        output.parent.mkdir(parents=True, exist_ok=True)

        joblib.dump(pipeline, output, compress=3)

        print("Saved:", output)


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("--plan", action="store_true")

    args = parser.parse_args()

    regenerate("classification", args.plan)
    regenerate("clustering", args.plan)

    print("\nALL CONFIGURATIONS CHECKED")
    print("Original models overwritten: NO")
    print("Hyperparameter search: NO")
    print("Test evaluation: NO")


if __name__ == "__main__":
    main()
