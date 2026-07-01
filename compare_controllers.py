import pickle
import statistics

from baselines.controller import (
    AlternatingController,
    FixedPriorityController,
    LongestQueueController
)

from evaluate import evaluate
from test_q import evaluate_q
from test_dqn import evaluate_dqn

results = {}


def run_controller(controller, name, episodes=100):

    throughputs = []
    rewards = []

    for _ in range(episodes):

        throughput, reward = evaluate(
            controller,
            name,
            print_output=False
        )

        throughputs.append(throughput)
        rewards.append(reward)

    return {

        "avg_throughput":
            sum(throughputs) / len(throughputs),

        "max_throughput":
            max(throughputs),

        "avg_reward":
            sum(rewards) / len(rewards),

        "std_throughput":
            statistics.stdev(throughputs)
    }


print("Running Alternating...")
results["Alternating"] = run_controller(
    AlternatingController(),
    "Alternating"
)

print("Running Fixed Priority...")
results["Fixed Priority"] = run_controller(
    FixedPriorityController(),
    "Fixed Priority"
)

print("Running Longest Queue...")
results["Longest Queue"] = run_controller(
    LongestQueueController(),
    "Longest Queue"
)

print("Running Q Learning...")
results["Q Learning"] = evaluate_q(
    episodes=100
)

print("Running DQN...")
results["DQN"] = evaluate_dqn(
    episodes=100
)

with open(
    "controller_results.pkl",
    "wb"
) as f:

    pickle.dump(
        results,
        f
    )

print()
print("================================")
print("RESULTS")
print("================================")

for k, v in results.items():

    print()
    print(k)
    print(v)
