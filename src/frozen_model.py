"""Plain-JSON serialization and loading for the frozen 16-feature classifier

Avoids committing or loading pickle/joblib files while preserving the exact
IEEE-754 float64 preprocessing statistics, logistic weights, intercept, and
coefficient SHA-256 recorded in `reports/freeze.json`
"""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit


def coefficient_sha256(coef, intercept) -> str:
    """SHA-256 over the float64 weights and intercept"""
    coef_arr = np.asarray(coef, dtype=np.float64).reshape(1, -1)
    intercept_arr = np.asarray(intercept, dtype=np.float64).reshape(1)
    return hashlib.sha256(coef_arr.tobytes() + intercept_arr.tobytes()).hexdigest()


class FrozenLogisticModel:
    """Linear classifier and train-only prep, loaded from JSON"""

    def __init__(
        self,
        *,
        selected_features: list[str],
        medians: list[float],
        scaler_mean: list[float],
        scaler_scale: list[float],
        coef: list[float],
        intercept: float,
        threshold: float,
    ):
        n = len(selected_features)
        if not (len(medians) == len(scaler_mean) == len(scaler_scale) == len(coef) == n):
            raise ValueError('Frozen model parameter lengths do not match selected_features')
        if n == 0:
            raise ValueError('Frozen model must have at least one feature')
        self.selected_features = list(selected_features)
        self.medians_ = np.asarray(medians, dtype=np.float64)
        self.scaler_mean_ = np.asarray(scaler_mean, dtype=np.float64)
        self.scaler_scale_ = np.asarray(scaler_scale, dtype=np.float64)
        if np.any(self.scaler_scale_ <= 0):
            raise ValueError('Scaler scales must be strictly positive')
        # sklearn logistic shapes, so src/fixed_point.py can use the arrays directly
        self.coef_ = np.asarray([coef], dtype=np.float64)
        self.intercept_ = np.asarray([float(intercept)], dtype=np.float64)
        self.threshold = float(threshold)

    def hash_digest(self) -> str:
        return coefficient_sha256(self.coef_, self.intercept_)

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        """Median-impute and z-score the selected sensors with the train stats"""
        if not isinstance(X, pd.DataFrame):
            raise TypeError('X must be a pandas DataFrame with sensor column names.')
        missing = [c for c in self.selected_features if c not in X.columns]
        if missing:
            raise ValueError(f'Input missing frozen sensor columns: {missing[:5]}')
        values = X.loc[:, self.selected_features].to_numpy(dtype=np.float64, copy=True)
        nan_mask = np.isnan(values)
        if nan_mask.any():
            values[nan_mask] = np.take(self.medians_, np.where(nan_mask)[1])
        return (values - self.scaler_mean_) / self.scaler_scale_

    def decision_function(self, X_scaled: np.ndarray) -> np.ndarray:
        arr = np.asarray(X_scaled, dtype=np.float64)
        return arr @ self.coef_[0] + self.intercept_[0]

    def predict_proba(self, X_scaled: np.ndarray) -> np.ndarray:
        """[P(pass), P(fail)], same layout as sklearn's binary logistic"""
        p_fail = expit(self.decision_function(X_scaled))
        return np.column_stack([1.0 - p_fail, p_fail])


def export_frozen_model(bundle: dict, output_path: str | Path) -> dict:
    """Write a local Step 3/6 joblib bundle out as plain JSON"""
    prep = bundle['preprocessor']
    model = bundle['model']
    pipe = prep.pipeline_

    train_cols = list(prep.training_columns_)
    var_mask = pipe.named_steps['variance'].get_support()
    survivors = [c for c, keep in zip(train_cols, var_mask) if keep]
    sel_mask = pipe.named_steps['selector'].get_support()
    sel_indices = [i for i, keep in enumerate(sel_mask) if keep]
    selected_features = [survivors[i] for i in sel_indices]
    if selected_features != list(prep.selected_features_):
        raise ValueError('Selected feature order mismatch during export')

    imp_stats = pipe.named_steps['imputer'].statistics_
    col_to_median = {col: float(imp_stats[i]) for i, col in enumerate(train_cols)}
    scaler = pipe.named_steps['scaler']

    payload = {
        'format': 'secom_frozen_logistic_v1',
        'features': len(selected_features),
        'threshold': float(bundle['threshold']),
        'selected_features': selected_features,
        'medians': [col_to_median[col] for col in selected_features],
        'scaler_mean': [float(scaler.mean_[i]) for i in sel_indices],
        'scaler_scale': [float(scaler.scale_[i]) for i in sel_indices],
        'coef': [float(v) for v in np.asarray(model.coef_, dtype=np.float64).ravel()],
        'intercept': float(np.asarray(model.intercept_, dtype=np.float64).ravel()[0]),
        'coefficient_sha256': coefficient_sha256(model.coef_, model.intercept_),
        'note': (
            'Exact IEEE-754 float64 parameters from the original frozen '
            '16-feature logistic classifier (artifacts/step3_logistic_k16.joblib), '
            'so a fresh clone can match reports/freeze.json without pickle files'
        ),
    }
    output_path = Path(output_path)
    output_path.write_text(json.dumps(payload, indent=2) + '\n', encoding='utf-8')
    return payload


def load_frozen_model(
    params_path: str | Path,
    freeze_path: str | Path | None = None,
) -> FrozenLogisticModel:
    """Load the frozen model from JSON and check the coefficient SHA-256"""
    params_path = Path(params_path)
    data = json.loads(params_path.read_text(encoding='utf-8'))
    model = FrozenLogisticModel(
        selected_features=data['selected_features'],
        medians=data['medians'],
        scaler_mean=data['scaler_mean'],
        scaler_scale=data['scaler_scale'],
        coef=data['coef'],
        intercept=data['intercept'],
        threshold=data['threshold'],
    )
    actual_sha = model.hash_digest()
    if actual_sha != data.get('coefficient_sha256'):
        raise ValueError(
            f'Frozen parameter file hash mismatch: computed {actual_sha}, '
            f"recorded {data.get('coefficient_sha256')}"
        )
    if freeze_path is not None:
        freeze = json.loads(Path(freeze_path).read_text(encoding='utf-8'))
        chosen = freeze['chosen_classifier']
        if actual_sha != chosen['coefficient_sha256']:
            raise ValueError(
                f'Frozen parameter hash {actual_sha} does not match '
                f"reports/freeze.json ({chosen['coefficient_sha256']})"
            )
        if model.selected_features != chosen['selected_features']:
            raise ValueError('Frozen selected_features do not match reports/freeze.json')
        if abs(model.threshold - float(chosen['threshold'])) > 1e-9:
            raise ValueError('Frozen threshold does not match reports/freeze.json')
    return model
