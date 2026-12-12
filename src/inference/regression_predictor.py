
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from joblib import Parallel, delayed

# Bnesta5dem nafs preprocessing el training

sys.path.insert(
    0,
    str(
        Path(__file__).resolve().parents[1]
        / "preprocessing"
    )
)

from optimized_pipeline import (
    ROOT,
    prepare_features,
    EXPECTED,
)


# ==========================================
# 1. FINAL MODEL PATHS
# ==========================================

BASE = (
    ROOT / "outputs"
    / "milestone2" / "regression"
)

MODEL_PATHS = {
    "random_forest": (
        BASE / "tuning"
        / "random_forest"
        / "rf_optuna_pipeline.joblib"
    ),

    "xgboost": (
        BASE / "robustness"
        / "robust_xgb_training"
        / "XGB_Huber_20"
        / "pipeline.joblib"
    ),
}

REQUIRED_FEATURES = (
    list(EXPECTED["regression"])
    + ["Agent"]
)


# ==========================================
# 2. REGRESSION PREDICTOR
# ==========================================

class RegressionPredictor:

    def __init__(
        self,
        model_name="random_forest",
        n_jobs=8,
    ):

        if model_name not in MODEL_PATHS:

            raise ValueError(
                f"Unknown model: {model_name}"
            )

        self.model_name = model_name

        self.n_jobs = n_jobs

        path = MODEL_PATHS[model_name]

        if not path.is_file():

            raise FileNotFoundError(path)

        # El model loaded mara wa7da bas
        # Mesh ma3 kol prediction

        self.pipeline = joblib.load(path)

        self.model = self.pipeline.named_steps[
            "model"
        ]

        if model_name == "random_forest":

            assert len(
                self.model.estimators_
            ) == 300

            assert (
                self.model.min_samples_leaf == 1
            )

        else:

            assert self.model.get_params()[
                "objective"
            ] == "reg:pseudohubererror"

            assert self.model.get_params()[
                "huber_slope"
            ] == 20

            # CPU asra3 lel individual bookings

            self.model.set_params(
                device="cpu",
                n_jobs=n_jobs,
            )


    # ======================================
    # 3. INPUT VALIDATION
    # ======================================

    def prepare_input(self, bookings):

        if isinstance(bookings, dict):

            frame = pd.DataFrame([bookings])

        else:

            frame = pd.DataFrame(
                bookings
            ).copy()

        if frame.empty:

            raise ValueError(
                "No bookings provided."
            )

        missing = [
            feature
            for feature in REQUIRED_FEATURES
            if feature not in frame.columns
        ]

        if missing:

            raise ValueError(
                f"Missing features: {missing}"
            )

        # Bnet2aked en el booking valid

        count_columns = [
            "Adults",
            "Children",
            "Babies",
            "StaysInWeekendNights",
            "StaysInWeekNights",
        ]

        for column in count_columns:

            frame[column] = pd.to_numeric(
                frame[column],
                errors="raise",
            )

            values = frame[column].dropna()

            if not np.isfinite(values).all():

                raise ValueError(
                    f"Invalid value: {column}"
                )

            if (values < 0).any():

                raise ValueError(
                    f"Negative value: {column}"
                )

            if (values % 1 != 0).any():

                raise ValueError(
                    f"Non-integer count: {column}"
                )

        guests = frame[
            ["Adults", "Children", "Babies"]
        ].sum(
            axis=1,
            min_count=3,
        )

        nights = frame[
            [
                "StaysInWeekendNights",
                "StaysInWeekNights",
            ]
        ].sum(
            axis=1,
            min_count=2,
        )

        if (
            guests.eq(0) | nights.eq(0)
        ).any():

            raise ValueError(
                "Booking must contain guests "
                "and at least one night."
            )

        # Nafs feature engineering el training

        return prepare_features(
            "regression",
            frame,
        )


    # ======================================
    # 4. MEDIAN RANDOM FOREST
    # ======================================

    def _predict_random_forest(self, X):

        prepared = self.pipeline.named_steps[
            "preprocessor"
        ].transform(X)

        trees = self.model.estimators_

        # Sequential asra3 fel small batches

        if len(X) <= 100:

            predictions = [
                tree.predict(prepared)
                for tree in trees
            ]

        else:

            # Parallel asra3 fel large batches

            predictions = Parallel(
                n_jobs=self.n_jobs,
                prefer="threads",
                require="sharedmem",
            )(
                delayed(tree.predict)(prepared)
                for tree in trees
            )

        return np.median(
            np.column_stack(predictions),
            axis=1,
        )


    # ======================================
    # 5. ROBUST XGBOOST
    # ======================================

    def _predict_xgboost(self, X):

        predictions = self.pipeline.predict(X)

        # Negative ADR mesh allowed

        return np.maximum(
            predictions.astype(float),
            0.0,
        )


    # ======================================
    # 6. PUBLIC PREDICTION FUNCTION
    # ======================================

    def predict(self, bookings):

        X = self.prepare_input(bookings)

        if self.model_name == "random_forest":

            predictions = (
                self._predict_random_forest(X)
            )

        else:

            predictions = (
                self._predict_xgboost(X)
            )

        if not np.isfinite(predictions).all():

            raise RuntimeError(
                "Model returned invalid predictions."
            )

        return predictions


    def predict_one(self, booking):

        predictions = self.predict(booking)

        if len(predictions) != 1:

            raise ValueError(
                "Exactly one booking is required."
            )

        return float(predictions[0])
