import numpy as np
import gymnasium as gym
from gymnasium import spaces
from src.utils.logger import get_logger

logger = get_logger("rl_environment")


class PortfolioEnv(gym.Env):
    """
    Custom Gymnasium environment for portfolio allocation.

    State Space:
        - Predicted returns (from TFT or historical)
        - Predicted volatility
        - Regime probability
        - Current portfolio weights
        - Current drawdown level
        - Rolling correlation features

    Action Space:
        - Continuous portfolio weights (softmax-normalized)

    Reward Function:
        Reward = Portfolio Return - λ₁ * Volatility - λ₂ * Drawdown - λ₃ * Turnover
    """

    metadata = {"render_modes": ["human"]}

    def __init__(
        self,
        returns,
        features,
        regime_labels=None,
        predicted_returns=None,
        predicted_volatility=None,
        lookback=60,
        reward_config=None,
        transaction_cost=0.0005,
        max_leverage=1.5,
        target_volatility=0.08,
    ):
        super().__init__()

        self.returns = returns.values if hasattr(returns, 'values') else returns
        self.features = features.values if hasattr(features, 'values') else features
        self.n_assets = self.returns.shape[1]
        self.n_steps = len(self.returns)
        self.lookback = lookback
        self.transaction_cost = transaction_cost
        self.max_leverage = max_leverage
        self.target_volatility = target_volatility

        # Optional predicted inputs (from TFT)
        self.predicted_returns = predicted_returns
        self.predicted_volatility = predicted_volatility

        # Regime labels (from regime detector)
        if regime_labels is not None:
            self.regime_labels = regime_labels if isinstance(regime_labels, np.ndarray) else np.array(regime_labels)
        else:
            self.regime_labels = np.zeros(self.n_steps)

        # Reward shaping coefficients
        self.reward_config = reward_config or {
            "lambda_volatility": 0.5,
            "lambda_drawdown": 1.0,
            "lambda_turnover": 0.1,
        }

        # ─── State Space ──────────────────────────────────────────────
        # State components:
        #   - Asset returns (n_assets)
        #   - Rolling volatility per asset (n_assets)
        #   - Rolling momentum per asset (n_assets)
        #   - Predicted returns (n_assets) if available
        #   - Predicted volatility (n_assets) if available
        #   - Regime one-hot (3)
        #   - Current weights (n_assets)
        #   - Current drawdown (1)
        #   - Portfolio volatility (1)
        #   - Correlation features (n_assets * (n_assets - 1) / 2)

        n_corr_features = self.n_assets * (self.n_assets - 1) // 2
        base_features = self.n_assets * 3  # returns + vol + momentum
        pred_features = self.n_assets * 2 if predicted_returns is not None else 0
        regime_features = 3  # one-hot for 3 regimes
        portfolio_features = self.n_assets + 2  # weights + drawdown + port_vol

        self.state_dim = base_features + pred_features + regime_features + portfolio_features + n_corr_features

        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf,
            shape=(self.state_dim,),
            dtype=np.float32,
        )

        # ─── Action Space ─────────────────────────────────────────────
        # Continuous weights, will be softmax-normalized
        self.action_space = spaces.Box(
            low=-1.0, high=1.0,
            shape=(self.n_assets,),
            dtype=np.float32,
        )

        # ─── Internal State ───────────────────────────────────────────
        self.current_step = 0
        self.current_weights = np.ones(self.n_assets) / self.n_assets
        self.equity = 1.0
        self.peak_equity = 1.0
        self.equity_history = [1.0]
        self.weights_history = []
        self.rewards_history = []

    def reset(self, seed=None, options=None):
        """Reset the environment."""
        super().reset(seed=seed)

        self.current_step = self.lookback
        self.current_weights = np.ones(self.n_assets) / self.n_assets
        self.equity = 1.0
        self.peak_equity = 1.0
        self.equity_history = [1.0]
        self.weights_history = []
        self.rewards_history = []

        obs = self._get_observation()
        info = {"equity": self.equity, "step": self.current_step}
        return obs, info

    def step(self, action):
        """Execute one step in the environment."""
        # Normalize action to valid portfolio weights (softmax)
        new_weights = self._normalize_weights(action)

        # Calculate turnover (transaction cost impact)
        turnover = np.sum(np.abs(new_weights - self.current_weights))

        # Get daily return for this step
        daily_returns = self.returns[self.current_step]

        # Portfolio return = weighted sum - transaction costs
        portfolio_return = np.dot(new_weights, daily_returns) - self.transaction_cost * turnover

        # Update equity
        self.equity *= (1 + portfolio_return)
        self.peak_equity = max(self.peak_equity, self.equity)
        self.equity_history.append(self.equity)

        # Calculate drawdown
        drawdown = (self.equity - self.peak_equity) / self.peak_equity

        # Calculate portfolio volatility (annualized)
        if len(self.equity_history) > 20:
            equity_arr = np.array(self.equity_history[-20:])
            port_returns = np.diff(equity_arr) / equity_arr[:-1]
            port_vol = np.std(port_returns) * np.sqrt(252)
        else:
            port_vol = 0.0

        # ─── Reward Function ──────────────────────────────────────────
        reward = (
            portfolio_return
            - self.reward_config["lambda_volatility"] * max(port_vol - self.target_volatility, 0)
            - self.reward_config["lambda_drawdown"] * abs(min(drawdown, 0))
            - self.reward_config["lambda_turnover"] * turnover
        )

        # Update state
        self.current_weights = new_weights
        self.weights_history.append(new_weights.copy())
        self.rewards_history.append(reward)
        self.current_step += 1

        # Check termination
        terminated = self.current_step >= self.n_steps - 1
        truncated = False

        # Emergency stop if drawdown exceeds 50%
        if drawdown < -0.50:
            terminated = True
            reward -= 1.0  # Penalty for catastrophic loss

        obs = self._get_observation()
        info = {
            "equity": self.equity,
            "drawdown": drawdown,
            "portfolio_return": portfolio_return,
            "turnover": turnover,
            "port_vol": port_vol,
            "step": self.current_step,
        }

        return obs, reward, terminated, truncated, info

    def _get_observation(self):
        """Construct the observation vector from current market state."""
        idx = self.current_step
        window = self.returns[max(0, idx - self.lookback):idx]

        # --- Base features ---
        # Current returns
        current_returns = self.returns[min(idx, self.n_steps - 1)]

        # Rolling volatility (annualized)
        if len(window) > 1:
            rolling_vol = np.std(window, axis=0) * np.sqrt(252)
        else:
            rolling_vol = np.zeros(self.n_assets)

        # Rolling momentum
        if len(window) >= 20:
            momentum = np.mean(window[-20:], axis=0) - np.mean(window[-60:], axis=0)
        else:
            momentum = np.zeros(self.n_assets)

        state_parts = [current_returns, rolling_vol, momentum]

        # --- Predicted features (from TFT) ---
        if self.predicted_returns is not None and idx < len(self.predicted_returns):
            state_parts.append(self.predicted_returns[idx])
        elif self.predicted_returns is not None:
            state_parts.append(np.zeros(self.n_assets))

        if self.predicted_volatility is not None and idx < len(self.predicted_volatility):
            state_parts.append(self.predicted_volatility[idx])
        elif self.predicted_volatility is not None:
            state_parts.append(np.zeros(self.n_assets))

        # --- Regime one-hot ---
        if idx < len(self.regime_labels):
            regime = int(self.regime_labels[idx])
        else:
            regime = 0
        regime_onehot = np.zeros(3)
        regime_onehot[min(regime, 2)] = 1.0
        state_parts.append(regime_onehot)

        # --- Portfolio state ---
        state_parts.append(self.current_weights)

        # Drawdown
        drawdown = (self.equity - self.peak_equity) / (self.peak_equity + 1e-10)
        state_parts.append(np.array([drawdown]))

        # Portfolio volatility
        if len(self.equity_history) > 20:
            equity_arr = np.array(self.equity_history[-20:])
            port_returns = np.diff(equity_arr) / (equity_arr[:-1] + 1e-10)
            port_vol = np.std(port_returns) * np.sqrt(252)
        else:
            port_vol = 0.0
        state_parts.append(np.array([port_vol]))

        # --- Correlation features ---
        if len(window) > 5:
            corr_matrix = np.corrcoef(window.T)
            corr_features = corr_matrix[np.triu_indices(self.n_assets, k=1)]
            corr_features = np.nan_to_num(corr_features, nan=0.0)
        else:
            n_corr = self.n_assets * (self.n_assets - 1) // 2
            corr_features = np.zeros(n_corr)

        state_parts.append(corr_features)

        state = np.concatenate([np.atleast_1d(s).flatten() for s in state_parts]).astype(np.float32)

        # Pad or trim to match expected state dimension
        if len(state) < self.state_dim:
            state = np.pad(state, (0, self.state_dim - len(state)))
        elif len(state) > self.state_dim:
            state = state[:self.state_dim]

        return np.nan_to_num(state, nan=0.0, posinf=1.0, neginf=-1.0)

    def _normalize_weights(self, action):
        """Convert raw action to valid portfolio weights using softmax."""
        # Softmax normalization for positive weights
        exp_action = np.exp(action - np.max(action))
        weights = exp_action / (exp_action.sum() + 1e-10)

        # Apply leverage constraint
        total_exposure = np.sum(np.abs(weights))
        if total_exposure > self.max_leverage:
            weights *= self.max_leverage / total_exposure

        return weights

    def render(self, mode="human"):
        """Print current state."""
        dd = (self.equity - self.peak_equity) / self.peak_equity
        print(f"Step {self.current_step}: Equity={self.equity:.4f}, "
              f"DD={dd:.4f}, Weights={np.round(self.current_weights, 4)}")
