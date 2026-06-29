import pickle

from env.merge_env import MergeEnv
from agents.q_learning_agent import QLearningAgent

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

episodes = 100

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

print()
print("Average Throughput:",
      sum(throughputs)/len(throughputs))
print("Maximum Throughput:",
      max(throughputs))
print("Average Reward:",
      sum(rewards)/len(rewards))