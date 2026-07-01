import pickle
import statistics

from env.merge_env import MergeEnv
from agents.q_learning_agent import QLearningAgent


def evaluate_q(episodes=100):

    # Create environment
    env = MergeEnv()

    # Create agent
    agent = QLearningAgent()

    # Load trained Q-table
    with open(
        "models/q_table.pkl",
        "rb"
    ) as f:
        agent.q_table = pickle.load(f)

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
    results = evaluate_q()
    print()
    print("Average Throughput:", results["avg_throughput"])
    print("Maximum Throughput:", results["max_throughput"])
    print("Average Reward:", results["avg_reward"])
    print("Std Throughput:", results["std_throughput"])