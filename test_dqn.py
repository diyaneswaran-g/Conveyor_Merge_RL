import torch

from env.merge_env import MergeEnv
# from env.merge_env_heavy import MergeEnv
from agents.dqn_agent import DQNAgent

# Create the environment and agent.
env = MergeEnv()
agent = DQNAgent()

# Load the saved model weights.
# If the model was trained on GPU/Colab, map it to CPU for local testing.
model_path = "models/dqn_model.pth"
best_path = "models/best_dqn.pth"

checkpoint = torch.load(
    model_path,
    map_location=torch.device("cpu")
)
best_checkpoint = torch.load(
    best_path,
    map_location=torch.device("cpu")
)

# If the checkpoint contains a full state_dict, use it directly.
# If it contains a wrapped object, you can change this line if needed.
if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
    checkpoint = checkpoint["state_dict"]

if isinstance(best_checkpoint, dict) and "state_dict" in best_checkpoint:
    best_checkpoint = best_checkpoint["state_dict"]

# Compare the two models by checking parameter names and values.
print("Comparing", model_path, "and", best_path)
print("-" * 40)

common_keys = set(checkpoint.keys()) & set(best_checkpoint.keys())
missing_in_best = set(checkpoint.keys()) - set(best_checkpoint.keys())
missing_in_model = set(best_checkpoint.keys()) - set(checkpoint.keys())

print("Shared parameter keys:", len(common_keys))
print("Missing in best checkpoint:", len(missing_in_best))
print("Missing in base checkpoint:", len(missing_in_model))

# Load the best checkpoint into the agent for evaluation.
agent.model.load_state_dict(best_checkpoint)

# Disable exploration so the policy uses its learned actions.
agent.epsilon = 0

# Run multiple evaluation episodes.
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
print("Average Throughput:",      sum(throughputs)/len(throughputs))
print("Maximum Throughput:",      max(throughputs))
print("Average Reward:",      sum(rewards)/len(rewards))