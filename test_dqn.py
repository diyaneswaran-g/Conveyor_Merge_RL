import torch
import statistics

from env.merge_env import MergeEnv
# from env.merge_env_heavy import MergeEnv
from agents.dqn_agent import DQNAgent


def evaluate_dqn(episodes=100):

    # Create the environment and agent.
    env = MergeEnv()
    agent = DQNAgent()

    # Load the saved model weights.
    # If the model was trained on GPU/Colab, map it to CPU for local testing.
    best_path = "models/best_dqn.pth"

    best_checkpoint = torch.load(
        best_path,
        map_location=torch.device("cpu")
    )

    # If the checkpoint contains a full state_dict, use it directly.
    if isinstance(best_checkpoint, dict) and "state_dict" in best_checkpoint:
        best_checkpoint = best_checkpoint["state_dict"]

    # Load the best checkpoint into the agent for evaluation.
    agent.model.load_state_dict(best_checkpoint)

    # Disable exploration so the policy uses its learned actions.
    agent.epsilon = 0

    # Run multiple evaluation episodes.
    throughputs = []
    rewards = []

    for _ in range(episodes):
        state = env.reset()
        total_reward = 0
        throughput = 0
        while True:
            action = agent.select_action(state)
            next_state, reward, done, _ = env.step(action)
            state = next_state
            total_reward += reward
            if reward > 0:
                throughput += 1
            if done:
                break
        throughputs.append(throughput)
        rewards.append(total_reward)

    return {
        "avg_throughput": sum(throughputs)/len(throughputs),
        "max_throughput": max(throughputs),
        "avg_reward": sum(rewards)/len(rewards),
        "std_throughput": statistics.stdev(throughputs)
    }


if __name__ == "__main__":
    results = evaluate_dqn()
    print()
    print("Average Throughput:", results["avg_throughput"])
    print("Maximum Throughput:", results["max_throughput"])
    print("Average Reward:", results["avg_reward"])
    print("Std Throughput:", results["std_throughput"])