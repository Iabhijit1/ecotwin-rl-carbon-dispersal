import numpy as np

try:
    from src.ecotwin_env import EcoTwinEnv
except ImportError:
    from ecotwin_env import EcoTwinEnv


def evaluate_policy(env, policy_fn, num_episodes: int = 5):
    """Run episodes under a given policy and return summary metrics."""
    episode_rewards = []
    episode_mean_carbons = []
    episode_final_carbons = []

    for episode in range(num_episodes):
        obs, _ = env.reset(seed=episode)
        terminated = False
        truncated = False
        total_reward = 0.0
        carbons = []

        while not (terminated or truncated):
            action = policy_fn(env, obs)
            obs, reward, terminated, truncated, info = env.step(action)
            total_reward += reward
            carbons.append(info["mean_carbon"])

        episode_rewards.append(total_reward)
        episode_mean_carbons.append(float(np.mean(carbons)))
        episode_final_carbons.append(carbons[-1])

    return {
        "avg_total_reward": float(np.mean(episode_rewards)),
        "avg_mean_carbon": float(np.mean(episode_mean_carbons)),
        "avg_final_carbon": float(np.mean(episode_final_carbons)),
    }


def main():
    env = EcoTwinEnv(grid_size=10, max_steps=50)

    policies = {
        "No Intervention (Action 0)": lambda e, _: 0,
        "Random Action Policy": lambda e, _: int(e.action_space.sample()),
    }

    print("EcoTwin Baseline Evaluation (5 episodes, 50 steps/episode)")
    print("-" * 60)

    for name, policy in policies.items():
        env.action_space.seed(42)
        metrics = evaluate_policy(env, policy, num_episodes=5)
        print(f"{name}:")
        print(f"  Avg Total Reward  : {metrics['avg_total_reward']:.2f}")
        print(f"  Avg Mean Carbon   : {metrics['avg_mean_carbon']:.2f}")
        print(f"  Avg Final Carbon  : {metrics['avg_final_carbon']:.2f}")
        print("-" * 60)

    env.close()


if __name__ == "__main__":
    main()
