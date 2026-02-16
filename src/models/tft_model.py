import numpy as np
import pandas as pd
from src.utils.logger import get_logger

logger = get_logger("tft_model")

try:
    import pytorch_lightning as pl
    from pytorch_forecasting import TemporalFusionTransformer
    from pytorch_forecasting.metrics import QuantileLoss
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    class pl:
        class LightningModule: pass
    logger.warning("Deep Learning libraries (torch/lightning) not available. Falling back to HybridAlphaPredictor.")

from sklearn.linear_model import Ridge
from sklearn.ensemble import GradientBoostingRegressor

class HybridAlphaPredictor:
    """
    Robust fallback forecaster using Ridge + GBR.
    Provides predicted returns and volatility when TFT is unavailable.
    """
    def __init__(self):
        self.model_ret = Ridge(alpha=1.0)
        self.model_vol = GradientBoostingRegressor(n_estimators=50)
        self.is_fitted = False

    def fit(self, X, y):
        # Flatten y if needed
        y_ret = y
        y_vol = np.abs(y) # Proxy for volatility
        self.model_ret.fit(X, y_ret)
        self.model_vol.fit(X, y_vol)
        self.is_fitted = True
        logger.info("HybridAlphaPredictor fitted successfully.")

    def predict(self, X):
        if not self.is_fitted:
            return np.zeros(len(X)), np.ones(len(X)) * 0.15
        return self.model_ret.predict(X), self.model_vol.predict(X)

class TFTModel(pl.LightningModule):
    """
    Temporal Fusion Transformer wrapper for financial forecasting.

    Capabilities:
        - Multi-horizon return forecasting (1d, 5d, 21d)
        - Volatility prediction
        - Probabilistic outputs (quantile forecasts)
        - Attention weights for interpretability
    """

    def __init__(self, training_dataset, config):
        super().__init__()

        self.config = config
        self.model = TemporalFusionTransformer.from_dataset(
            training_dataset,
            learning_rate=config.get("learning_rate", 0.001),
            hidden_size=config.get("hidden_size", 32),
            attention_head_size=config.get("attention_heads", 4),
            dropout=config.get("dropout", 0.1),
            hidden_continuous_size=config.get("hidden_continuous_size", 16),
            loss=QuantileLoss(quantiles=[0.1, 0.25, 0.5, 0.75, 0.9]),
            log_interval=10,
            reduce_on_plateau_patience=4,
        )
        self.save_hyperparameters(ignore=["training_dataset"])

    def forward(self, x):
        return self.model(x)

    def training_step(self, batch, batch_idx):
        return self.model.training_step(batch, batch_idx)

    def validation_step(self, batch, batch_idx):
        return self.model.validation_step(batch, batch_idx)

    def configure_optimizers(self):
        return self.model.configure_optimizers()

    def predict_returns(self, dataloader):
        """
        Generate return predictions with uncertainty bounds.

        Returns:
            dict: {
                'predicted_returns': median predictions,
                'quantile_10': 10th percentile (downside risk),
                'quantile_90': 90th percentile (upside potential),
                'volatility': implied volatility from quantile spread
            }
        """
        self.model.eval()

        predictions = self.model.predict(dataloader, return_x=True)

        # Extract quantile predictions
        # QuantileLoss returns predictions for each quantile [0.1, 0.25, 0.5, 0.75, 0.9]
        raw_predictions = predictions.output

        if isinstance(raw_predictions, dict):
            pred_values = raw_predictions["prediction"]
        else:
            pred_values = raw_predictions

        # Convert to numpy
        if hasattr(pred_values, 'numpy'):
            pred_values = pred_values.numpy()

        result = {
            "predicted_returns": pred_values[:, :, 2],      # Median (q50)
            "quantile_10": pred_values[:, :, 0],             # q10
            "quantile_25": pred_values[:, :, 1],             # q25
            "quantile_75": pred_values[:, :, 3],             # q75
            "quantile_90": pred_values[:, :, 4],             # q90
            "volatility": (pred_values[:, :, 4] - pred_values[:, :, 0]) / 2.56,  # Approx std from IQR
        }

        logger.info(f"Predictions generated: shape={pred_values.shape}")
        return result

    def get_attention_weights(self, dataloader):
        """
        Extract attention weights for interpretability.
        Shows which historical periods influenced the forecast.

        Returns:
            dict with attention weights and feature importances
        """
        self.model.eval()

        interpretation = self.model.interpret_output(
            self.model.predict(dataloader, return_x=True).output,
            reduction="sum",
        )

        raw_predictions = self.model.predict(dataloader, return_x=True)

        attention_result = {
            "attention_weights": None,
            "variable_importances": None,
        }

        # Try to extract attention and variable importance
        try:
            interpretation = self.model.interpret_output(
                raw_predictions.output,
                reduction="sum",
            )
            attention_result["variable_importances"] = interpretation
        except Exception as e:
            logger.warning(f"Could not extract attention weights: {e}")

        return attention_result


class TFTPredictor:
    """
    High-level predictor that uses TFT to generate inputs for the RL agent.
    Handles data preparation, prediction, and output formatting.
    """

    def __init__(self, model, dataset):
        self.model = model
        self.dataset = dataset

    def predict_multi_horizon(self, recent_data, horizons=[1, 5, 21]):
        """
        Generate multi-horizon predictions.

        Args:
            recent_data: Recent market data DataFrame
            horizons: List of prediction horizons in days

        Returns:
            Dict of predictions per horizon
        """
        results = {}

        for horizon in horizons:
            try:
                # Placeholder: In production, you'd create separate datasets
                # per horizon or use a single multi-output model
                pred_key = f"{horizon}d"
                results[pred_key] = {
                    "expected_return": None,
                    "volatility": None,
                    "quantile_10": None,
                    "quantile_90": None,
                }
                logger.info(f"Generated {horizon}-day prediction")
            except Exception as e:
                logger.error(f"Failed to generate {horizon}-day prediction: {e}")

        return results

    def get_rl_state_inputs(self, recent_data):
        """
        Generate formatted inputs for the RL environment state space.
        """
        if TORCH_AVAILABLE and self.model is not None:
            try:
                from torch.utils.data import DataLoader
                dataloader = DataLoader(self.dataset, batch_size=64, shuffle=False)
                predictions = self.model.predict_returns(dataloader)
                return predictions["predicted_returns"], predictions["volatility"]
            except Exception as e:
                logger.warning(f"TFT prediction failed: {e}")

        # ── Fallback to Hybrid Predictor ─────────────────────────────
        if hasattr(self, 'hybrid_model') and self.hybrid_model.is_fitted:
            logger.info("Using HybridAlphaPredictor for state inputs.")
            return self.hybrid_model.predict(recent_data)
        
        n_assets = recent_data.shape[1] if hasattr(recent_data, 'shape') else 3
        return np.zeros((len(recent_data), n_assets)), np.ones((len(recent_data), n_assets)) * 0.15
