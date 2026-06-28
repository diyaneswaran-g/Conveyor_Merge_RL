import time

from env.merge_env import MergeEnv
from agents.dqn_agent import DQNAgent

# Create the environment and agent.
env = MergeEnv()
agent = DQNAgent()

# Number of training episodes.
# EPISODES = 1000
# EPISODES = 200
EPISODES = 50

# Track the best results seen so far.
best_reward = -999999
best_throughput = 0

# Optional: measure elapsed time for progress tracking.
start_time = time.time()

# print(
#     "Training Time:",
#     time.time()-start
# )

print("Training Time:", round(time.time() - start_time, 2))

for episode in range(EPISODES):

    # Reset the environment for a new episode.
    state = env.reset()

    total_reward = 0
    throughput = 0

    # Run one episode step by step.
    while True:

        # Choose an action using the current policy.
        action = agent.select_action(state)

        # Apply the action in the environment.
        next_state, reward, done, _ = env.step(action)

        # Save experience to replay memory.
        agent.remember(
            state,
            action,
            reward,
            next_state,
            done
        )

        # Train the network from replay memory.
        #agent.replay()
        # Train every 4 environment steps.
        if env.time % 4 == 0:
            agent.replay()

        # Move to the next state.
        state = next_state

        total_reward += reward

        # Count successful throughput events.
        if reward > 0:
            throughput += 1

        # Stop when the episode ends.
        if done:
            break

    # Reduce exploration over time.
    agent.decay()

    # Update best results seen so far.
    best_reward = max(
        best_reward,
        total_reward
    )

    best_throughput = max(
        best_throughput,
        throughput
    )

    # Print progress every 10 episodes (and the first one).
    if episode == 0 or episode % 10 == 0:

        elapsed = time.time() - start_time
        print(
            f"Episode={episode:4d}",
            f"Reward={total_reward:8.2f}",
            f"Throughput={throughput:3d}",
            f"Epsilon={agent.epsilon:.3f}",
            f"Elapsed={elapsed:6.1f}s",
            flush=True
        )


print()
print("================================")
print("DQN Training Finished")
print("================================")
print("Replay Memory :", len(agent.memory))
print("Best Reward   :", best_reward)
print("Best Throughput:", best_throughput)



















































# import pickle
# from agents.dqn_agent import DQNAgent

# a = DQNAgent()

# print(a.model)























































# from agents.dqn_agent import DQNAgent

# agent = DQNAgent()

# with open(
#     "models/q_table.pkl",
#     "wb"
# ) as f:
#     pickle.dump(
#         dict(agent.q_table),
#         f
#     )

















































# import torch
# print(torch.__version__)
# print(torch.cuda.is_available())