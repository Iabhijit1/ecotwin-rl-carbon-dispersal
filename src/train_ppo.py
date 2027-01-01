import json
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.env_checker import check_env
from stable_baselines3.common.monitor import Monitor

try:
    from src.ecotwin_env import EcoTwinEnv
except ImportError:
    from ecotwin_env import EcoTwinEnv

GRID_SIZE = 10
MAX_STEPS = 50
TOTAL_TIMESTEPS = 20_000
EVAL_EPISODES = 5
SEED = 42
MODEL_DIR = Path("models")
MODEL_PATH = MODEL_DIR / "ppo_ecotwin"
SUMMARY_PATH = MODEL_DIR / "ppo_eval_summary.json"


def evaluate_model(model: PPO, env: EcoTwinEnv, num_episodes: int = 5):
    """Evaluate a trained PPO agent on fixed episode seeds."""
    episode_rewards = []
    episode_mean_carbons = []
    episode_final_carbons = []
    action_counts = {0: 0, 1: 0, 2: 0, 3: 0}

    for episode in range(num_episodes):
        obs, _ = env.reset(seed=episode)
        terminated = False
        truncated = False
        total_reward = 0.0
        carbons = []

        while not (terminated or truncated):
            action, _ = model.predict(obs, deterministic=True)
            action_int = int(action)
            action_counts[action_int] += 1

            obs, reward, terminated, truncated, info = env.step(action_int)
            total_reward += reward
            carbons.append(info["mean_carbon"])

        episode_rewards.append(total_reward)
        episode_mean_carbons.append(float(np.mean(carbons)))
        episode_final_carbons.append(carbons[-1])

    return {
        "policy": "PPO (MlpPolicy)",
        "total_timesteps": TOTAL_TIMESTEPS,
        "num_episodes": num_episodes,
        "avg_total_reward": float(np.mean(episode_rewards)),
        "avg_mean_carbon": float(np.mean(episode_mean_carbons)),
        "avg_final_carbon": float(np.mean(episode_final_carbons)),
        "action_counts": {str(k): v for k, v in action_counts.items()},
    }


def main():
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    # Validate custom environment before training
    check_target = EcoTwinEnv(grid_size=GRID_SIZE, max_steps=MAX_STEPS)
    check_env(check_target, warn=True)
    check_target.close()

    train_env = Monitor(EcoTwinEnv(grid_size=GRID_SIZE, max_steps=MAX_STEPS))
    model = PPO(
        policy="MlpPolicy",
        env=train_env,
        learning_rate=3e-4,
        n_steps=512,
        batch_size=64,
        n_epochs=10,
        gamma=0.99,
        seed=SEED,
        verbose=1,
    )

    model.learn(total_timesteps=TOTAL_TIMESTEPS)
    model.save(str(MODEL_PATH))
    train_env.close()

    # Evaluate on the same seed scheme used in src/run_baseline.py
    eval_env = EcoTwinEnv(grid_size=GRID_SIZE, max_steps=MAX_STEPS)
    metrics = evaluate_model(model, eval_env, num_episodes=EVAL_EPISODES)
    eval_env.close()

    SUMMARY_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    print("EcoTwin PPO Training Complete")
    print("-" * 60)
    print(f"Saved model       : {MODEL_PATH}.zip")
    print(f"Saved metrics     : {SUMMARY_PATH}")
    print(f"Avg Total Reward  : {metrics['avg_total_reward']:.2f}")
    print(f"Avg Mean Carbon   : {metrics['avg_mean_carbon']:.2f}")
    print(f"Avg Final Carbon  : {metrics['avg_final_carbon']:.2f}")
    print(f"Action Counts     : {metrics['action_counts']}")


if __name__ == "__main__":
    main()
