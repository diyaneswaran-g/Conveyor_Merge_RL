import pickle
import matplotlib.pyplot as plt

with open(
    "controller_results.pkl",
    "rb"
) as f:

    results = pickle.load(f)

controllers = list(results.keys())

throughput = [

    results[x]["avg_throughput"]
    for x in controllers
]

reward = [

    results[x]["avg_reward"]
    for x in controllers
]

plt.figure(figsize=(8, 5))

plt.bar(
    controllers,
    throughput
)

plt.ylabel(
    "Average Throughput"
)

plt.title(
    "Controller Comparison"
)

plt.grid()

plt.savefig(
    "controller_throughput.png",
    dpi=300
)

plt.show()

plt.figure(figsize=(8, 5))

plt.bar(
    controllers,
    reward
)

plt.ylabel(
    "Average Reward"
)

plt.title(
    "Average Reward Comparison"
)

plt.grid()

plt.savefig(
    "controller_reward.png",
    dpi=300
)

plt.show()

plt.savefig(
    "plots/epsilon_decay.png",
    dpi=300
)

plt.show()