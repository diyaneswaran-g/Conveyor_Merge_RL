import pickle

# from env.merge_env import MergeEnv
from env.merge_env_heavy import MergeEnv
from agents.q_learning_agent import QLearningAgent

# Create environment
env = MergeEnv()

# Create agent
agent = QLearningAgent()

# Load trained Q-table
with open(
    "models/q_Learning_heavy_table.pkl",
    
    "rb"
) as f:
    agent.q_Learning_heavy_table = pickle.load(f)

state = env.reset()

total_reward = 0
throughput = 0

while True:

    # exploit only
    action = agent.get_action(
        state,
        training=False
    )

    next_state, reward, done, _ = env.step(action)

    state = next_state

    total_reward += reward

    if reward > 0:
        throughput += 1

    if done:
        break

print()
print("========== Q LEARNING TEST ==========")
print("Throughput :", throughput)
print("Reward     :", total_reward)
print("Final LQ   :", env.left_queue)
print("Final RQ   :", env.right_queue)