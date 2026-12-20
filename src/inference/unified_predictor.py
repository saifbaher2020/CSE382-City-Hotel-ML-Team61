from pathlib import Path
from threading import RLock
import hashlib
import json
import math
import sys

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

sys.path.insert(0, str(ROOT / "src/preprocessing"))

from optimized_pipeline import prepare_features, EXPECTED
from .regression_predictor import RegressionPredictor
from .regression_predictor import REQUIRED_FEATURES


class UnifiedPredictor:

    def __init__(self, n_jobs=8):

        self.n_jobs = n_jobs
        self._cache = {}
        self._lock = RLock()

        self.schema = self._read_json(
            "gui/shared/input_schema.json"
        )

        self.classification_inventory = self._read_json(
            "gui/classification/model_inventory.json"
        )

        self.clustering_inventory = self._read_json(
            "gui/clustering/model_inventory.json"
        )

        self.classification_selection = self._read_json(
            "outputs/milestone2/classification/"
            "selection/model_selection.json"
        )

        self.threshold = float(
            self.classification_selection["threshold"]
        )

        assert set(
            self.schema["task_fields"]["regression"]
        ) == set(REQUIRED_FEATURES)

        assert list(
            self.schema["task_fields"]["clustering"]
        ) == list(EXPECTED["clustering"])

    @staticmethod
    def _read_json(relative):

        return json.loads(
            (ROOT / relative).read_text(
                encoding="utf-8-sig"
            )
        )

    def available_models(self):

        return {
            task: list(models)
            for task, models in
            self.schema["available_models"].items()
        }

    def input_schema(self):

        return json.loads(
            json.dumps(self.schema)
        )

    def loaded_models(self):

        return sorted(self._cache)

    def clear_cache(self):

        with self._lock:
            self._cache.clear()

    def _validate_model(self, task, model):

        if model not in self.available_models()[task]:
            raise ValueError(
                f"Unsupported {task} model: {model}"
            )

    def _validate(self, booking, task=None):

        if not isinstance(booking, dict):

            raise TypeError(
                "Booking must be a dictionary."
            )

        required = (
            self.schema["raw_required_fields"]
            if task is None else
            self.schema["task_fields"][task]
        )

        missing = [
            key for key in required
            if key not in booking
        ]

        if missing:

            raise ValueError(
                f"Missing booking fields: {missing}"
            )

        clean = {
            key: booking[key] for key in required
        }

        # Check el numeric inputs

        for key in self.schema["numeric_integer_fields"]:

            if key not in clean:
                continue

            value = clean[key]

            if value is None or isinstance(value, bool):

                raise ValueError(
                    f"Invalid numerical value: {key}"
                )

            try:

                number = float(value)

            except (ValueError, TypeError, OverflowError):

                raise ValueError(
                    f"Expected numerical value: {key}"
                )

            if (
                not math.isfinite(number)
                or number < 0
                or not number.is_integer()
            ):

                raise ValueError(
                    f"Invalid nonnegative integer: {key}"
                )

            clean[key] = int(number)

        bounds = {
            "ArrivalDateYear": (1, 9999),
            "ArrivalDateWeekNumber": (1, 53),
            "ArrivalDateDayOfMonth": (1, 31)
        }

        for key, (low, high) in bounds.items():

            if key in clean:

                if not low <= clean[key] <= high:

                    raise ValueError(
                        f"Out of range: {key}"
                    )

        # Check en el booking feeh guests w nights

        guests = sum(
            clean[key]
            for key in ["Adults", "Children", "Babies"]
        )

        nights = sum(
            clean[key]
            for key in [
                "StaysInWeekendNights",
                "StaysInWeekNights"
            ]
        )

        if guests < 1:

            raise ValueError(
                "Booking must contain at least one guest."
            )

        if clean["Adults"] < 1:

            raise ValueError(
                "At least one adult is required. "
                "Children-only bookings are not supported."
            )

        if nights < 1:

            raise ValueError(
                "Booking must contain at least one night."
            )

        # Restore el exact categories beta3et el training

        for key, accepted in (
            self.schema["accepted_categories"].items()
        ):

            if key not in clean:
                continue

            value = clean[key]

            if not isinstance(value, str):

                raise ValueError(
                    f"Expected category string: {key}"
                )

            matches = [
                category for category in accepted
                if category.strip().casefold()
                == value.strip().casefold()
            ]

            if len(matches) != 1:

                raise ValueError(
                    f"Unsupported category for {key}: {value}"
                )

            clean[key] = matches[0]

        # Agent and Company ID handling

        for key in ["Agent", "Company"]:

            if key not in clean:
                continue

            value = clean[key]

            if isinstance(value, bool):

                raise ValueError(
                    f"Invalid ID: {key}"
                )

            token = "" if value is None else str(value).strip()

            if token.upper() in {
                "", "NULL", "NONE", "NAN", "NA"
            }:

                clean[key] = "NULL"

            elif key == "Agent" and token == "NoAgent":

                clean[key] = "NULL"

            else:

                import re

                if not re.fullmatch(
                    r"\d+(?:\.0+)?", token
                ):

                    raise ValueError(
                        f"Invalid ID: {key}"
                    )

                clean[key] = re.sub(
                    r"\.0+$", "", token
                )

        return clean

    def _load_artifact(self, info):

        path = (
            ROOT / info["archive_path"]
        ).resolve()

        if not path.is_relative_to(ROOT.resolve()):
            raise ValueError("Invalid artifact path.")

        if not path.is_file():
            raise FileNotFoundError(path)

        actual = hashlib.sha256(
            path.read_bytes()
        ).hexdigest()

        if actual != info["sha256"]:

            raise ValueError(
                f"Artifact hash mismatch: {path}"
            )

        return joblib.load(path)

    def _get_model(self, task, model):

        self._validate_model(task, model)

        key = f"{task}:{model}"

        with self._lock:

            if key in self._cache:

                return self._cache[key]

            if task == "regression":

                if model == "linear_regression":

                    path = ROOT / (
                        "outputs/milestone2/regression/"
                        "tuning/linear_regression/"
                        "linear_optuna_free_pipeline.joblib"
                    )

                    obj = joblib.load(path)

                else:

                    obj = RegressionPredictor(
                        model_name=model,
                        n_jobs=self.n_jobs
                    )

            elif task == "classification":

                info = self.classification_inventory[model]

                if model == "selected_rf":

                    expected = self.classification_selection[
                        "pipeline_sha256"
                    ]

                    if info["sha256"] != expected:

                        raise ValueError(
                            "Selected classification hash mismatch."
                        )

                obj = self._load_artifact(info)

            else:

                obj = self._load_artifact(
                    self.clustering_inventory[model]
                )

            self._cache[key] = obj

            return obj

    def predict_regression(
        self, booking, model="random_forest"
    ):

        clean = self._validate(
            booking, "regression"
        )

        predictor = self._get_model(
            "regression", model
        )

        if model == "linear_regression":

            X = prepare_features(
                "regression",
                pd.DataFrame([clean])
            )

            adr = max(
                float(predictor.predict(X)[0]),
                0.0
            )

        else:

            # Preserve el original RF median w XGB logic

            adr = predictor.predict_one(clean)

        if not math.isfinite(adr) or adr < 0:

            raise RuntimeError(
                "Invalid regression prediction."
            )

        return {
            "model": model,
            "predicted_adr": float(adr)
        }

    def predict_classification(
        self, booking, model="selected_rf"
    ):

        clean = self._validate(
            booking, "classification"
        )

        X = prepare_features(
            "classification",
            pd.DataFrame([clean])
        )

        expected = self.classification_selection["features"]

        if list(X.columns) != expected:

            raise ValueError(
                "Classification feature mismatch."
            )

        predictor = self._get_model(
            "classification", model
        )

        classes = list(predictor.classes_)

        probability = float(
            predictor.predict_proba(X)[0, classes.index(1)]
        )

        if not math.isfinite(probability) or not (
            0 <= probability <= 1
        ):

            raise RuntimeError(
                "Invalid cancellation probability."
            )

        # Preserve threshold el selected RF
        # Other models use their original evaluation threshold of 0.5

        threshold = self.threshold if model == "selected_rf" else 0.5
        prediction = int(probability >= threshold)

        return {
            "model": model,
            "is_canceled": prediction,
            "cancellation_probability": probability,
            "label": (
                "Canceled" if prediction
                else "Not canceled"
            ),
            "decision_policy": (
                "selected_threshold"
                if model == "selected_rf"
                else "evaluation_threshold"
            )
        }

    def predict_clustering(
        self, booking, model="kmeans"
    ):

        clean = self._validate(
            booking, "clustering"
        )

        X = prepare_features(
            "clustering",
            pd.DataFrame([clean])
        )

        predictor = self._get_model(
            "clustering", model
        )

        cluster = int(
            predictor.predict(X)[0]
        )

        count = 7 if model == "kmeans" else 4

        if not 0 <= cluster < count:

            raise RuntimeError(
                "Invalid cluster ID."
            )

        result = {
            "model": model,
            "cluster": cluster,
            "number_of_clusters": count
        }

        if model == "gmm":

            probabilities = np.asarray(
                predictor.predict_proba(X)[0],
                dtype=float
            )

            if (
                probabilities.shape != (4,)
                or not np.isfinite(probabilities).all()
                or (probabilities < 0).any()
                or not np.isclose(
                    probabilities.sum(), 1.0
                )
            ):

                raise RuntimeError(
                    "Invalid GMM probabilities."
                )

            result["membership_probabilities"] = (
                probabilities.tolist()
            )

        return result

    def predict_all(
        self,
        booking,
        regression_model="random_forest",
        classification_model="selected_rf",
        clustering_model="kmeans"
    ):

        clean = self._validate(booking)

        self._validate_model(
            "regression", regression_model
        )

        self._validate_model(
            "classification", classification_model
        )

        self._validate_model(
            "clustering", clustering_model
        )

        return {
            "regression": self.predict_regression(
                clean, regression_model
            ),
            "classification": self.predict_classification(
                clean, classification_model
            ),
            "clustering": self.predict_clustering(
                clean, clustering_model
            )
        }
