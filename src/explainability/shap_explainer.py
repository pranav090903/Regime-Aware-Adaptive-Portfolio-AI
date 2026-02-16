import numpy as np
import pandas as pd
from src.utils.logger import get_logger

logger = get_logger("shap_explainer")


class SHAPExplainer:
    """
    SHAP-based feature attribution for portfolio allocation decisions.
    Explains WHY the model predicted certain returns / made specific allocations.
    """

    def __init__(self, model=None, feature_names=None):
        """
        Args:
            model: The prediction model (TFT, regime detector, etc.)
            feature_names: List of feature names for labeling
        """
        self.model = model
        self.feature_names = feature_names
        self.shap_values = None
        self.explainer = None

    def compute_shap_values(self, X, method="kernel"):
        """
        Compute SHAP values for the given feature matrix.

        Args:
            X: Feature matrix (DataFrame or ndarray)
            method: 'kernel', 'tree', or 'deep'

        Returns:
            SHAP values array
        """
        try:
            import shap

            if isinstance(X, pd.DataFrame):
                self.feature_names = X.columns.tolist()
                X_values = X.values
            else:
                X_values = X
                if self.feature_names is None:
                    self.feature_names = [f"feature_{i}" for i in range(X_values.shape[1])]

            logger.info(f"Computing SHAP values using {method} method...")

            if method == "kernel":
                # Sample background data for efficiency
                background = X_values[:min(100, len(X_values))]
                self.explainer = shap.KernelExplainer(
                    self._model_predict, background
                )
                self.shap_values = self.explainer.shap_values(
                    X_values[:min(500, len(X_values))]
                )

            elif method == "tree":
                self.explainer = shap.TreeExplainer(self.model)
                self.shap_values = self.explainer.shap_values(X_values)

            elif method == "deep":
                self.explainer = shap.DeepExplainer(
                    self.model, X_values[:100]
                )
                self.shap_values = self.explainer.shap_values(X_values)

            logger.info(f"SHAP values computed: shape={np.array(self.shap_values).shape}")
            return self.shap_values

        except ImportError:
            logger.warning("SHAP library not installed. Using fallback attribution.")
            return self._fallback_attribution(X)

    def get_feature_importance(self, top_n=10):
        """
        Get global feature importance ranking from SHAP values.

        Returns:
            DataFrame with feature names and importance scores
        """
        if self.shap_values is None:
            logger.warning("No SHAP values computed yet. Run compute_shap_values first.")
            return pd.DataFrame()

        shap_arr = np.array(self.shap_values)
        if shap_arr.ndim == 3:
            # Multi-output: average across outputs
            importance = np.mean(np.abs(shap_arr), axis=(0, 2))
        else:
            importance = np.mean(np.abs(shap_arr), axis=0)

        importance_df = pd.DataFrame({
            "feature": self.feature_names[:len(importance)],
            "importance": importance,
        }).sort_values("importance", ascending=False).head(top_n)

        return importance_df

    def explain_decision(self, step_idx, X):
        """
        Explain a specific allocation decision.

        Args:
            step_idx: Index of the decision to explain
            X: Feature matrix

        Returns:
            Dict with feature contributions for that decision
        """
        if self.shap_values is None:
            return self._fallback_single_explanation(step_idx, X)

        shap_arr = np.array(self.shap_values)

        if step_idx >= len(shap_arr):
            step_idx = len(shap_arr) - 1

        if shap_arr.ndim == 3:
            step_shap = shap_arr[step_idx, :, 0]
        else:
            step_shap = shap_arr[step_idx]

        contributions = {}
        for i, feat_name in enumerate(self.feature_names[:len(step_shap)]):
            contributions[feat_name] = float(step_shap[i])

        # Sort by absolute contribution
        sorted_contributions = dict(
            sorted(contributions.items(), key=lambda x: abs(x[1]), reverse=True)
        )

        return {
            "step": step_idx,
            "contributions": sorted_contributions,
            "top_positive": {k: v for k, v in sorted_contributions.items() if v > 0},
            "top_negative": {k: v for k, v in sorted_contributions.items() if v < 0},
        }

    def generate_explanation_text(self, step_idx, X):
        """
        Generate human-readable explanation for a decision.

        Returns:
            String explanation
        """
        explanation = self.explain_decision(step_idx, X)

        if not explanation.get("contributions"):
            return "Insufficient data for explanation."

        top_positive = list(explanation["top_positive"].items())[:3]
        top_negative = list(explanation["top_negative"].items())[:3]

        lines = [f"Decision Explanation (Step {step_idx}):"]

        if top_positive:
            lines.append("  Positive drivers:")
            for feat, val in top_positive:
                lines.append(f"    + {feat}: {val:+.4f}")

        if top_negative:
            lines.append("  Negative drivers:")
            for feat, val in top_negative:
                lines.append(f"    - {feat}: {val:+.4f}")

        return "\n".join(lines)

    def _model_predict(self, X):
        """Wrapper for model prediction (used by SHAP KernelExplainer)."""
        if self.model is None:
            return np.zeros(len(X))

        if hasattr(self.model, "predict"):
            return self.model.predict(X)
        elif callable(self.model):
            return self.model(X)
        else:
            return np.zeros(len(X))

    def _fallback_attribution(self, X):
        """
        Fallback feature attribution using permutation importance.
        Used when SHAP library is not available.
        """
        logger.info("Using fallback permutation-based attribution...")

        if isinstance(X, pd.DataFrame):
            X_values = X.values
            self.feature_names = X.columns.tolist()
        else:
            X_values = X
            if self.feature_names is None:
                self.feature_names = [f"feature_{i}" for i in range(X_values.shape[1])]

        # Compute correlation-based importance as fallback
        n_features = X_values.shape[1]
        importance = np.zeros(n_features)

        for i in range(n_features):
            # Use variance as proxy for importance
            importance[i] = np.var(X_values[:, i])

        # Normalize
        importance = importance / (importance.sum() + 1e-10)

        # Create pseudo-SHAP values
        self.shap_values = np.outer(np.ones(len(X_values)), importance)

        return self.shap_values

    def _fallback_single_explanation(self, step_idx, X):
        """Fallback explanation for a single decision."""
        if isinstance(X, pd.DataFrame):
            feature_names = X.columns.tolist()
            values = X.iloc[step_idx].values if step_idx < len(X) else X.iloc[-1].values
        else:
            n_features = X.shape[1]
            feature_names = self.feature_names or [f"feature_{i}" for i in range(n_features)]
            values = X[step_idx] if step_idx < len(X) else X[-1]

        contributions = {fn: float(v) for fn, v in zip(feature_names, values)}

        return {
            "step": step_idx,
            "contributions": contributions,
            "top_positive": {k: v for k, v in contributions.items() if v > 0},
            "top_negative": {k: v for k, v in contributions.items() if v < 0},
            "note": "Fallback attribution (SHAP not available)"
        }
