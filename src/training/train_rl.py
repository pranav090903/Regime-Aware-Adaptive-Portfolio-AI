import numpy as np
from src.rl.rl_environment import PortfolioEnv
from src.rl.rl_agent import PPOPortfolioAgent, SACPortfolioAgent
from src.utils.logger import get_logger
from src.utils.config_loader import load_config

logger = get_logger("train_rl")


def create_rl_environment(returns, features, regime_labels=None,
                           predicted_returns=None, predicted_volatility=None,
                           config=None):
    """
    Create and configure the portfolio RL environment.

    Args:
        returns: DataFrame of asset returns
        features: DataFrame of engineered features
        regime_labels: Array of regime labels from detector
        predicted_returns: Optional TFT predicted returns
        predicted_volatility: Optional TFT predicted volatility
        config: Configuration dictionary

    Returns:
        PortfolioEnv instance
    """
    if config is None:
        config = load_config("config/config.yml")

    risk_cfg = load_config("config/risk_config.yaml")

    reward_config = {
        "lambda_volatility": config.get("rl", {}).get("lambda_volatility", 0.5),
        "lambda_drawdown": config.get("rl", {}).get("lambda_drawdown", 1.0),
        "lambda_turnover": config.get("rl", {}).get("lambda_turnover", 0.1),
    }

    env = PortfolioEnv(
        returns=returns,
        features=features,
        regime_labels=regime_labels,
        predicted_returns=predicted_returns,
        predicted_volatility=predicted_volatility,
        lookback=60,
        reward_config=reward_config,
        transaction_cost=risk_cfg.get("transaction_cost_override", 0.0005),
        max_leverage=risk_cfg.get("max_leverage", 1.5),
        target_volatility=risk_cfg.get("target_volatility", 0.08),
    )

    logger.info(f"RL Environment created: {env.n_assets} assets, "
                f"{env.n_steps} steps, state_dim={env.state_dim}")
    return env


def train_ppo_agent(returns, features, regime_labels=None,
                     predicted_returns=None, predicted_volatility=None,
                     total_timesteps=100_000, config=None):
    """
    Train a PPO agent for portfolio allocation.

    Args:
        returns: DataFrame of asset returns
        features: DataFrame of engineered features
        regime_labels: Optional regime labels
        predicted_returns: Optional TFT predictions
        predicted_volatility: Optional TFT vol predictions
        total_timesteps: Number of training timesteps
        config: Configuration dictionary

    Returns:
        Trained PPOPortfolioAgent, evaluation results
    """
    if config is None:
        config = load_config("config/config.yml")

    env = create_rl_environment(
        returns, features, regime_labels,
        predicted_returns, predicted_volatility, config
    )

    rl_config = {
        "learning_rate": config.get("rl", {}).get("learning_rate", 3e-4),
        "gamma": config.get("rl", {}).get("gamma", 0.99),
        "gae_lambda": 0.95,
        "clip_range": 0.2,
        "n_steps": min(2048, len(returns) - 61),  # Don't exceed episode length
        "batch_size": config.get("rl", {}).get("batch_size", 64),
        "n_epochs": 10,
        "ent_coef": 0.01,
        "vf_coef": 0.5,
        "max_grad_norm": 0.5,
        "total_timesteps": total_timesteps,
        "policy_network": [128, 128, 64],
    }

    agent = PPOPortfolioAgent(env, rl_config)
    training_stats = agent.train(total_timesteps)

    # Evaluate
    eval_results = agent.evaluate(n_episodes=3)

    # Save model
    agent.save("models/trained_rl/ppo_portfolio")

    logger.info(f"PPO Training Complete:")
    logger.info(f"  Mean Reward: {eval_results['mean_reward']:.4f}")
    logger.info(f"  Mean Final Equity: {eval_results['mean_equity']:.4f}")

    return agent, eval_results


def train_sac_agent(returns, features, regime_labels=None,
                     predicted_returns=None, predicted_volatility=None,
                     total_timesteps=100_000, config=None):
    """
    Train a SAC agent for portfolio allocation.
    """
    if config is None:
        config = load_config("config/config.yml")

    env = create_rl_environment(
        returns, features, regime_labels,
        predicted_returns, predicted_volatility, config
    )

    sac_config = {
        "learning_rate": config.get("rl", {}).get("learning_rate", 3e-4),
        "gamma": config.get("rl", {}).get("gamma", 0.99),
        "tau": 0.005,
        "batch_size": config.get("rl", {}).get("batch_size", 64),
        "buffer_size": 100_000,
        "learning_starts": 1000,
        "total_timesteps": total_timesteps,
        "policy_network": [256, 256],
    }

    agent = SACPortfolioAgent(env, sac_config)
    training_stats = agent.train(total_timesteps)

    agent.save("models/trained_rl/sac_portfolio")

    return agent, training_stats


def generate_rl_allocations(agent, env, returns):
    """
    Generate portfolio allocations using a trained RL agent.

    Args:
        agent: Trained RL agent (PPO or SAC)
        env: Portfolio environment
        returns: Returns DataFrame for the allocation period

    Returns:
        weights_history: List of allocation arrays
        equity_history: List of equity values
    """
    obs, info = env.reset()
    done = False

    weights_history = []
    equity_history = [1.0]

    while not done:
        action = agent.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(action)

        weights_history.append(env.current_weights.copy())
        equity_history.append(info.get("equity", equity_history[-1]))
        done = terminated or truncated

    logger.info(f"RL Allocation complete: Final equity = {equity_history[-1]:.4f}")

    return weights_history, equity_history


if __name__ == "__main__":
    from src.data.downloader import download_data
    from src.data.validator import validate_data
    from src.data.feature_builder import build_features
    from src.models.regime_detector import RegimeDetector

    logger.info("=" * 60)
    logger.info("  RL Training Pipeline")
    logger.info("=" * 60)

    # Load data
    tickers = ["SPY", "AGG", "GLD"]
    prices = download_data(tickers, "2015-01-01", "2025-01-01")
    validate_data(prices)
    features, returns = build_features(prices)

    # Regime detection
    config = load_config("config/config.yml")
    model_cfg = load_config("config/model_config.yaml")
    regime_detector = RegimeDetector(model_cfg["regime_detection"]["n_clusters"])
    regime_detector.fit(features)
    regime_labels = regime_detector.predict(features)

    # Train PPO
    agent, results = train_ppo_agent(
        returns, features, regime_labels,
        total_timesteps=50_000, config=config
    )

    print(f"\nTraining Results:")
    print(f"  Mean Reward: {results['mean_reward']:.4f}")
    print(f"  Mean Equity: {results['mean_equity']:.4f}")
