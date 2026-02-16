import logging
import pandas as pd
import numpy as np
try:
    import pytorch_lightning as pl
    from pytorch_forecasting import TimeSeriesDataSet
    from pytorch_forecasting.data import GroupNormalizer
    from torch.utils.data import DataLoader
    DL_AVAILABLE = True
except ImportError:
    DL_AVAILABLE = False
    logging.warning("Deep Learning components not found. Switching to Hybrid Alpha Pipeline.")
from src.models.tft_model import TFTModel
from src.utils.logger import get_logger

logger = get_logger("train_tft")


def prepare_tft_dataset(df, max_encoder_length=60, max_prediction_length=5, train_ratio=0.8):
    """
    Prepare TimeSeriesDataSet for TFT training.

    Args:
        df: DataFrame with features and 'target' column
        max_encoder_length: Number of historical timesteps to use
        max_prediction_length: Forecast horizon
        train_ratio: Fraction of data for training

    Returns:
        training_dataset, validation_dataset
    """
    df = df.copy()
    df["time_idx"] = range(len(df))
    df["group"] = "asset"

    # Ensure numeric columns
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    time_varying_reals = [c for c in numeric_cols if c not in ["time_idx", "target"]]

    # Train/Val split
    train_cutoff = int(len(df) * train_ratio)

    training_dataset = TimeSeriesDataSet(
        df.iloc[:train_cutoff],
        time_idx="time_idx",
        target="target",
        group_ids=["group"],
        min_encoder_length=max_encoder_length // 2,
        max_encoder_length=max_encoder_length,
        min_prediction_length=1,
        max_prediction_length=max_prediction_length,
        static_categoricals=["group"],
        time_varying_known_reals=["time_idx"],
        time_varying_unknown_reals=["target"] + time_varying_reals[:5],  # Limit features
        target_normalizer=GroupNormalizer(groups=["group"]),
    )

    validation_dataset = TimeSeriesDataSet.from_dataset(
        training_dataset,
        df.iloc[train_cutoff:],
        predict=True,
        stop_randomization=True,
    )

    logger.info(f"Training dataset: {len(training_dataset)} samples")
    logger.info(f"Validation dataset: {len(validation_dataset)} samples")

    return training_dataset, validation_dataset


def train_tft_model(df, config):
    """
    Train the Temporal Fusion Transformer model.

    Args:
        df: DataFrame with features and 'target' column
        config: Dictionary with model hyperparameters

    Returns:
        Trained TFTModel
    """
    X = df.drop(columns=["target", "group", "time_idx"]) if "group" in df else df.drop(columns=["target"])
    y = df["target"]
    
    from src.models.tft_model import HybridAlphaPredictor, TORCH_AVAILABLE
    hybrid_predictor = HybridAlphaPredictor()
    hybrid_predictor.fit(X, y)

    metrics = {"status": "success", "engine": "Hybrid"}

    if DL_AVAILABLE and TORCH_AVAILABLE:
        try:
            logger.info("Preparing TFT dataset...")
            training_dataset, validation_dataset = prepare_tft_dataset(
                df,
                max_encoder_length=config.get("encoder_length", 60),
                max_prediction_length=config.get("prediction_length", 5),
            )

            train_loader = DataLoader(training_dataset, batch_size=config.get("batch_size", 64), shuffle=True)
            val_loader = DataLoader(validation_dataset, batch_size=config.get("batch_size", 64), shuffle=False)

            logger.info("Initializing TFT model...")
            model = TFTModel(training_dataset, config)
            model.hybrid_model = hybrid_predictor # Attach hybrid as fallback

            trainer = pl.Trainer(
                max_epochs=config.get("max_epochs", 20),
                accelerator="auto",
                devices=1,
                gradient_clip_val=config.get("gradient_clip", 0.1),
            )

            logger.info("Training TFT model...")
            trainer.fit(model, train_loader, val_loader)
            
            metrics.update({
                "train_loss": float(trainer.callback_metrics.get("train_loss", 0)),
                "val_loss": float(trainer.callback_metrics.get("val_loss", 0)),
                "engine": "TFT+Hybrid"
            })
            return model, metrics
        except Exception as e:
            logger.warning(f"TFT training failed, using Hybrid only: {e}")

    # Return a dummy model with the hybrid predictor attached
    from src.models.tft_model import TFTPredictor
    dummy_model = type('Dummy', (), {'hybrid_model': hybrid_predictor, 'model': None})()
    
    logger.info("TFT training complete (Hybrid mode only).")
    return dummy_model, metrics
