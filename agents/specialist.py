import joblib
import numpy as np
import warnings
from typing import Sequence


class SpecialistAgent:
    """A wrapper for a specialist model.

    The model is expected to implement `predict_proba(X)` and accept a 2D array.
    """

    def __init__(self, model_path: str, feature_names: Sequence[str] | None = None):
        self.model_path = model_path
        self.feature_names = list(feature_names) if feature_names is not None else None
        self.model = self._load_model(model_path)

    def _load_model(self, path: str):
        try:
            # prefer joblib for sklearn/lightgbm objects
            m = joblib.load(path)
            return m
        except Exception as e:
            warnings.warn(f"Failed to load model at {path!r} with joblib: {e}. Falling back to dummy model.")

            # Fallback dummy model that returns uniform probabilities over 7 classes
            class Dummy:
                def predict_proba(self, X):
                    n = X.shape[0]
                    probs = np.ones((n, 7)) / 7.0
                    return probs

            return Dummy()

    def predict_proba(self, x: Sequence[float]):
        """Predict probability vector (length 7) for a single sample.

        Args:
            x: array-like of shape (n_features,) matching the specialist's expected inputs.

        Returns:
            np.ndarray shape (7,) probability vector.
        """
        arr = np.asarray(x, dtype=float)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)

        # If the model exposes n_features_in_, validate shape and warn if mismatch
        try:
            n_in = getattr(self.model, "n_features_in_", None)
            if n_in is not None and arr.shape[1] != n_in:
                warnings.warn(
                    f"Model expected {n_in} features but received input with {arr.shape[1]} features."
                )
        except Exception:
            pass

        # Primary: call predict_proba if available
        try:
            if hasattr(self.model, "predict_proba"):
                probs = np.asarray(self.model.predict_proba(arr))
                if probs.ndim == 2 and probs.shape[1] == 7:
                    return probs.ravel()
        except Exception as e:
            warnings.warn(f"predict_proba failed: {e}")

        # Secondary: call predict and try to coerce to probabilities
        try:
            if hasattr(self.model, "predict"):
                preds = np.asarray(self.model.predict(arr))
                # If predict returns probability matrix
                if preds.ndim == 2 and preds.shape[1] == 7:
                    return preds.ravel()
                # If predict returns single label
                if preds.ndim == 1 and preds.size == arr.shape[0]:
                    lbl = int(preds.ravel()[0])
                    if 0 <= lbl < 7:
                        one = np.zeros(7, dtype=float)
                        one[lbl] = 1.0
                        return one
        except Exception as e:
            warnings.warn(f"predict failed: {e}")

        # As a last resort, return uniform (but warn)
        warnings.warn("Falling back to uniform probability vector for specialist output.")
        return np.ones(7) / 7.0
