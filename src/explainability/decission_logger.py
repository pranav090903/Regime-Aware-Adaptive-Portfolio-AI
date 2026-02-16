import numpy as np
import pandas as pd
import json
import os
from datetime import datetime
from src.utils.logger import get_logger

logger = get_logger("decision_logger")


class DecisionLogger:
    """
    Comprehensive decision logger for portfolio allocation tracking.
    Logs all allocation decisions, regime changes, risk events, and explanations.
    """

    def __init__(self):
        self.logs = []
        self.regime_changes = []
        self.risk_events = []
        self.allocation_history = []

    def log(self, step, weights, metadata=None):
        entry = {"timestamp": datetime.now().isoformat(), "step": step, "weights": weights.tolist() if hasattr(weights, 'tolist') else list(weights)}
        if metadata: entry.update(metadata)
        self.logs.append(entry)
        self.allocation_history.append(weights.copy() if hasattr(weights, 'copy') else weights)

    def log_batch(self, weights_history, regime_labels=None):
        for i, w in enumerate(weights_history):
            self.log(i, w, {"regime": int(regime_labels[i])} if regime_labels is not None and i < len(regime_labels) else None)
        return self

    def log_regime_change(self, step, old_regime, new_regime, details=None):
        """Log a regime transition event."""
        entry = {
            "timestamp": datetime.now().isoformat(),
            "step": step,
            "old_regime": int(old_regime),
            "new_regime": int(new_regime),
            "details": details or {},
        }
        self.regime_changes.append(entry)
        logger.info(f"Regime change at step {step}: {old_regime} → {new_regime}")

    def log_risk_event(self, step, event_type, details):
        """
        Log a risk management event.

        Args:
            step: Step number
            event_type: 'drawdown_breach', 'vol_spike', 'leverage_reduction', etc.
            details: Dict with event details
        """
        entry = {
            "timestamp": datetime.now().isoformat(),
            "step": step,
            "event_type": event_type,
            "details": details,
        }
        self.risk_events.append(entry)
        logger.warning(f"Risk event at step {step}: {event_type} - {details}")

    def get_summary(self):
        """Generate a summary of all logged decisions."""
        if not self.logs:
            return {"total_decisions": 0}

        weights_array = np.array([log["weights"] for log in self.logs])

        return {
            "total_decisions": len(self.logs),
            "total_regime_changes": len(self.regime_changes),
            "total_risk_events": len(self.risk_events),
            "avg_weights": np.mean(weights_array, axis=0).tolist(),
            "weight_std": np.std(weights_array, axis=0).tolist(),
            "max_turnover": self._calculate_max_turnover(weights_array),
            "avg_turnover": self._calculate_avg_turnover(weights_array),
        }

    def _calculate_max_turnover(self, weights_array):
        """Calculate maximum turnover across all rebalances."""
        if len(weights_array) < 2:
            return 0.0
        turnovers = np.sum(np.abs(np.diff(weights_array, axis=0)), axis=1)
        return float(np.max(turnovers))

    def _calculate_avg_turnover(self, weights_array):
        """Calculate average turnover across all rebalances."""
        if len(weights_array) < 2:
            return 0.0
        turnovers = np.sum(np.abs(np.diff(weights_array, axis=0)), axis=1)
        return float(np.mean(turnovers))

    def export(self, path="data/processed/decision_log.csv"):
        """Export decision log to CSV."""
        os.makedirs(os.path.dirname(path), exist_ok=True)
        pd.DataFrame(self.logs).to_csv(path, index=False)
        logger.info(f"Decision log exported to {path}")

    def export_full(self, output_dir="data/processed"):
        """Export all logs (decisions, regimes, risk events) to files."""
        os.makedirs(output_dir, exist_ok=True)

        # Decisions
        pd.DataFrame(self.logs).to_csv(
            os.path.join(output_dir, "decision_log.csv"), index=False
        )

        # Regime changes
        with open(os.path.join(output_dir, "regime_changes.json"), "w") as f:
            json.dump(self.regime_changes, f, indent=2)

        # Risk events
        with open(os.path.join(output_dir, "risk_events.json"), "w") as f:
            json.dump(self.risk_events, f, indent=2)

        # Summary
        summary = self.get_summary()
        with open(os.path.join(output_dir, "decision_summary.json"), "w") as f:
            json.dump(summary, f, indent=2)

        logger.info(f"All logs exported to {output_dir}")
