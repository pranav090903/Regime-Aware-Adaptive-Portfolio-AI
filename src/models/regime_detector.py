import numpy as np
from hmmlearn.hmm import GaussianHMM

class RegimeDetector:
    """
    Regime Detector using Hidden Markov Models (HMM).
    Replaces KMeans for more robust temporal regime switching detection.
    """

    def __init__(self, n_clusters=3):
        self.n_components = n_clusters
        self.model = GaussianHMM(
            n_components=n_clusters, 
            covariance_type="diag", 
            n_iter=1000, 
            random_state=42
        )
        self.regime_order = None

    def fit(self, features):
        """Fit the HMM model and determine regime ordering by volatility."""
        # Ensure features is 2D
        if len(features.shape) == 1:
            features = features.values.reshape(-1, 1)
        
        self.model.fit(features)
        
        # Sort regimes by variance (average variance across features) to ensure 
        # consistency: 0 = Low Vol, 1 = Mid, 2 = High Vol
        # Core logic: average over all dimensions except the first (n_components)
        # to ensure we get exactly one value per regime.
        variances = np.mean(self.model.covars_, axis=tuple(range(1, self.model.covars_.ndim)))
        self.regime_order = np.argsort(variances).tolist()
        
    def predict(self, features):
        """Predict regimes and remap to sorted labels."""
        if self.regime_order is None:
            raise ValueError("Model must be fitted before prediction.")
            
        raw_labels = self.model.predict(features)
        
        # Remap labels: raw_labels -> sorted_labels
        # mapping = {original_index: rank}
        mapping = {int(old_idx): int(new_idx) for new_idx, old_idx in enumerate(self.regime_order)}
        return np.array([mapping[int(label)] for label in raw_labels])
