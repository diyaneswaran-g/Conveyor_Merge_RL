import pickle

from env.merge_env import MergeEnv
# from env.merge_env_heavy import MergeEnv
from agents.q_learning_agent import QLearningAgent

env = MergeEnv()
agent = QLearningAgent()

reward_history = []
throughput_history = []
epsilon_history = []

episodes = 1000

best_reward = -999999

for episode in range(episodes):

    state = env.reset()

    total_reward = 0
    throughput = 0

    while True:

        action = agent.select_action(state)

        next_state, reward, done, _ = env.step(action)

        agent.update(
            state,
            action,
            reward,
            next_state
        )

        state = next_state

        total_reward += reward

        if reward > 0:
            throughput += 1

        if done:
            break

    agent.decay()



    reward_history.append(total_reward)
    throughput_history.append(throughput)
    epsilon_history.append(agent.epsilon)

    if total_reward > best_reward:
        best_reward = total_reward

    if episode % 100 == 0:
        print(
            f"Episode={episode}",
            f"Reward={total_reward:.2f}",
            f"Throughput={throughput}",
            f"Epsilon={agent.epsilon:.3f}"
        )

print()
print("Training completed")
print("Q-table size:", len(agent.q_table))
print("Best reward:", best_reward)



with open("reward_history.pkl","wb") as f:
    pickle.dump(reward_history,f)

with open("throughput_history.pkl","wb") as f:
    pickle.dump(throughput_history,f)

with open("epsilon_history.pkl","wb") as f:
    pickle.dump(epsilon_history,f)




with open(
    "models/q_table.pkl",
    "wb"
) as f:

    pickle.dump(
        dict(agent.q_table),
        f
    )