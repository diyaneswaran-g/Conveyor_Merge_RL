# from env.merge_env import MergeEnv
# from baselines.Controller import LongestQueueController

# env = MergeEnv()
# controller = LongestQueueController()

# state = env.reset()

# total_reward = 0
# throughput = 0

# while True:

#     action = controller.select_action(env)

#     state, reward, done, _ = env.step(action)

#     total_reward += reward

#     if reward > 0:
#         throughput += 1

#     if done:
#         break

# print()
# print("Throughput:", throughput)
# print("Reward:", total_reward)
# print("Final LQ:", env.left_queue)
# print("Final RQ:", env.right_queue)

from env.merge_env import MergeEnv
# from env.merge_env_heavy import MergeEnv
from baselines.controller import (
    AlternatingController,
    FixedPriorityController,
    LongestQueueController
)


def evaluate(controller, name, print_output=True):

    env = MergeEnv()

    state = env.reset()
    visited = {tuple(state.tolist())}

    total_reward = 0
    throughput = 0

    while True:

        action = controller.select_action(env)

        state, reward, done, _ = env.step(action)
        visited.add(tuple(state.tolist()))

        total_reward += reward

        if reward > 0:
            throughput += 1

        if done:
            break

    if print_output:
        print()
        print("==============")
        print(name)
        print("==============")
        print("Throughput :", throughput)
        print("Reward     :", round(total_reward, 2))
        print("Final LQ   :", env.left_queue)
        print("Final RQ   :", env.right_queue)
        print("Unique states:", len(visited))
        print()

    return throughput, total_reward


if __name__ == "__main__":

    evaluate(
        AlternatingController(),
        "Alternating"
    )

    evaluate(
        FixedPriorityController(),
        "Fixed Priority"
    )

    evaluate(
        LongestQueueController(),
        "Longest Queue First"
    )