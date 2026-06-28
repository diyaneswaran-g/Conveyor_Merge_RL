from env.merge_env import MergeEnv
from agents.q_learning_agent import QLearningAgent


env = MergeEnv()
agent = QLearningAgent()


# -----------------------
# TRAIN
# -----------------------
print("Training...")

for episode in range(1000):

    state = env.reset()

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

        if done:
            break

    agent.decay()


# -----------------------
# TEST
# -----------------------
print("\nTesting trained policy...\n")

agent.epsilon = 0

state = env.reset()

total_reward = 0
throughput = 0

while True:

    action = agent.select_action(state)

    state, reward, done, _ = env.step(action)

    total_reward += reward

    if reward > 0:
        throughput += 1

    if done:
        break


print("%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%")
print("TRAINED Q-LEARNING")
print("%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%")
print("Throughput :", throughput)
print("Reward     :", round(total_reward,2))
print("Final LQ   :", env.left_queue)
print("Final RQ   :", env.right_queue)
print("Q-table    :", len(agent.q_table))