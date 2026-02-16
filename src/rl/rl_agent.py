import numpy as np
import os
from src.rl.rl_environment import PortfolioEnv
from src.utils.logger import get_logger

logger = get_logger("rl_agent")


class PPOPortfolioAgent:
    """
    PPO-based portfolio allocation agent using Stable-Baselines3.
    Wraps SB3's PPO with portfolio-specific configuration.
    """

    def __init__(self, env, config=None):
        self.env = env
        self.config = config or {
            "learning_rate": 3e-4,
            "gamma": 0.99,
            "gae_lambda": 0.95,
            "clip_range": 0.2,
            "n_steps": 2048,
            "batch_size": 64,
            "n_epochs": 10,
            "ent_coef": 0.01,
            "vf_coef": 0.5,
            "max_grad_norm": 0.5,
            "total_timesteps": 100_000,
            "policy_network": [128, 128, 64],
        }
        self.model = None
        self._build_model()

    def _build_model(self):
        """Initialize the PPO model with custom policy network."""
        try:
            from stable_baselines3 import PPO
            from stable_baselines3.common.vec_env import DummyVecEnv

            # Wrap environment
            vec_env = DummyVecEnv([lambda: self.env])

            policy_kwargs = {
                "net_arch": {
                    "pi": self.config["policy_network"],
                    "vf": self.config["policy_network"],
                }
            }

            self.model = PPO(
                "MlpPolicy",
                vec_env,
                learning_rate=self.config["learning_rate"],
                gamma=self.config["gamma"],
                gae_lambda=self.config["gae_lambda"],
                clip_range=self.config["clip_range"],
                n_steps=self.config["n_steps"],
                batch_size=self.config["batch_size"],
                n_epochs=self.config["n_epochs"],
                ent_coef=self.config["ent_coef"],
                vf_coef=self.config["vf_coef"],
                max_grad_norm=self.config["max_grad_norm"],
                policy_kwargs=policy_kwargs,
                verbose=1,
            )
            logger.info("PPO model initialized successfully.")

        except ImportError:
            logger.warning("stable-baselines3 not installed. Using fallback agent.")
            self.model = None

    def train(self, total_timesteps=None):
        """Train the PPO agent."""
        timesteps = total_timesteps or self.config["total_timesteps"]

        if self.model is None:
            logger.warning("No SB3 model available. Running fallback training.")
            return self._fallback_train()

        logger.info(f"Training PPO agent for {timesteps} timesteps...")
        self.model.learn(total_timesteps=timesteps)
        logger.info("PPO training complete.")

        return self._get_training_stats()

    def predict(self, observation, deterministic=True):
        """Predict portfolio weights given an observation."""
        if self.model is not None:
            action, _ = self.model.predict(observation, deterministic=deterministic)
            return action
        else:
            return self._fallback_predict(observation)

    def save(self, path="models/trained_rl/ppo_portfolio"):
        """Save the trained model."""
        os.makedirs(os.path.dirname(path), exist_ok=True)
        if self.model is not None:
            self.model.save(path)
            logger.info(f"Model saved to {path}")
        else:
            logger.warning("No model to save (fallback mode).")

    def load(self, path="models/trained_rl/ppo_portfolio"):
        """Load a pre-trained model."""
        try:
            from stable_baselines3 import PPO
            self.model = PPO.load(path, env=self.env)
            logger.info(f"Model loaded from {path}")
        except Exception as e:
            logger.error(f"Failed to load model: {e}")

    def evaluate(self, n_episodes=5):
        """Evaluate the agent over multiple episodes."""
        if self.model is None:
            return self._fallback_evaluate(n_episodes)

        logger.info(f"Evaluating agent over {n_episodes} episodes...")

        episode_rewards = []
        episode_equities = []

        for ep in range(n_episodes):
            obs, info = self.env.reset()
            done = False
            total_reward = 0

            while not done:
                action = self.predict(obs)
                obs, reward, terminated, truncated, info = self.env.step(action)
                total_reward += reward
                done = terminated or truncated

            episode_rewards.append(total_reward)
            episode_equities.append(info.get("equity", 1.0))
            logger.info(f"  Episode {ep+1}: Reward={total_reward:.4f}, Final Equity={info.get('equity', 1.0):.4f}")

        results = {
            "mean_reward": np.mean(episode_rewards),
            "std_reward": np.std(episode_rewards),
            "mean_equity": np.mean(episode_equities),
            "std_equity": np.std(episode_equities),
            "episode_rewards": episode_rewards,
            "episode_equities": episode_equities,
        }

        logger.info(f"Evaluation complete: Mean Reward={results['mean_reward']:.4f}, "
                     f"Mean Equity={results['mean_equity']:.4f}")
        return results

    def _get_training_stats(self):
        """Extract training statistics from the model."""
        return {
            "total_timesteps": self.model.num_timesteps if self.model else 0,
            "learning_rate": self.config["learning_rate"],
            "gamma": self.config["gamma"],
        }

    # ─── Fallback Methods (when SB3 not installed) ────────────────────

    def _fallback_train(self):
        """Simple momentum-based fallback when SB3 is not available."""
        logger.info("Running fallback training (momentum-based heuristic)...")

        obs, info = self.env.reset()
        done = False
        total_reward = 0

        while not done:
            action = self._fallback_predict(obs)
            obs, reward, terminated, truncated, info = self.env.step(action)
            total_reward += reward
            done = terminated or truncated

        logger.info(f"Fallback training complete: Total Reward={total_reward:.4f}")
        return {"total_reward": total_reward, "mode": "fallback"}

    def _fallback_predict(self, observation):
        """
        Heuristic-based prediction fallback.
        Uses inverse volatility weighting from observation.
        """
        n_assets = self.env.n_assets

        # Extract rolling volatility from observation
        # State layout: [returns(n), vol(n), momentum(n), ...]
        vol_start = n_assets
        vol_end = 2 * n_assets

        if len(observation) > vol_end:
            volatilities = observation[vol_start:vol_end]
            volatilities = np.maximum(volatilities, 1e-6)
            inv_vol = 1.0 / volatilities
            weights = inv_vol / inv_vol.sum()
        else:
            weights = np.ones(n_assets) / n_assets

        # Convert to action space range [-1, 1]
        action = weights * 2 - 1
        return action.astype(np.float32)

    def _fallback_evaluate(self, n_episodes):
        """Evaluate fallback agent."""
        logger.info(f"Evaluating fallback agent over {n_episodes} episodes...")

        episode_rewards = []
        episode_equities = []

        for ep in range(n_episodes):
            obs, info = self.env.reset()
            done = False
            total_reward = 0

            while not done:
                action = self._fallback_predict(obs)
                obs, reward, terminated, truncated, info = self.env.step(action)
                total_reward += reward
                done = terminated or truncated

            episode_rewards.append(total_reward)
            episode_equities.append(info.get("equity", 1.0))

        return {
            "mean_reward": np.mean(episode_rewards),
            "std_reward": np.std(episode_rewards),
            "mean_equity": np.mean(episode_equities),
            "std_equity": np.std(episode_equities),
            "mode": "fallback",
        }


class SACPortfolioAgent:
    """
    SAC-based portfolio allocation agent (optional alternative to PPO).
    Better for continuous control tasks.
    """

    def __init__(self, env, config=None):
        self.env = env
        self.config = config or {
            "learning_rate": 3e-4,
            "gamma": 0.99,
            "tau": 0.005,
            "batch_size": 256,
            "buffer_size": 1_000_000,
            "learning_starts": 1000,
            "total_timesteps": 100_000,
            "policy_network": [256, 256],
        }
        self.model = None
        self._build_model()

    def _build_model(self):
        """Initialize SAC model."""
        try:
            from stable_baselines3 import SAC
            from stable_baselines3.common.vec_env import DummyVecEnv

            vec_env = DummyVecEnv([lambda: self.env])

            policy_kwargs = {
                "net_arch": self.config["policy_network"],
            }

            self.model = SAC(
                "MlpPolicy",
                vec_env,
                learning_rate=self.config["learning_rate"],
                gamma=self.config["gamma"],
                tau=self.config["tau"],
                batch_size=self.config["batch_size"],
                buffer_size=self.config["buffer_size"],
                learning_starts=self.config["learning_starts"],
                policy_kwargs=policy_kwargs,
                verbose=1,
            )
            logger.info("SAC model initialized successfully.")

        except ImportError:
            logger.warning("stable-baselines3 not installed. SAC unavailable.")
            self.model = None

    def train(self, total_timesteps=None):
        """Train the SAC agent."""
        timesteps = total_timesteps or self.config["total_timesteps"]

        if self.model is None:
            logger.error("SAC model not available.")
            return {}

        logger.info(f"Training SAC agent for {timesteps} timesteps...")
        self.model.learn(total_timesteps=timesteps)
        logger.info("SAC training complete.")
        return {"total_timesteps": self.model.num_timesteps}

    def predict(self, observation, deterministic=True):
        """Predict portfolio weights."""
        if self.model is not None:
            action, _ = self.model.predict(observation, deterministic=deterministic)
            return action
        return np.ones(self.env.n_assets) / self.env.n_assets

    def save(self, path="models/trained_rl/sac_portfolio"):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        if self.model:
            self.model.save(path)

    def load(self, path="models/trained_rl/sac_portfolio"):
        try:
            from stable_baselines3 import SAC
            self.model = SAC.load(path, env=self.env)
        except Exception as e:
            logger.error(f"Failed to load SAC model: {e}")
