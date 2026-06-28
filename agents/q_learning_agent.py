import random
from collections import defaultdict


class QLearningAgent:

    def __init__(self):

        self.alpha = 0.1
        self.gamma = 0.95

    
        self.epsilon = 1.0
        self.epsilon_decay = 0.995
        self.epsilon_min = 0.01

        self.q_table = defaultdict(
            lambda: [0.0, 0.0, 0.0]
        )

    def get_state_key(self, state):

        return tuple(state)

    def select_action(self, state):

        state = self.get_state_key(state)

        if random.random() < self.epsilon:
            return random.randint(0, 2)

        return self.q_table[state].index(
            max(self.q_table[state])
        )

    def update(
        self,
        state,
        action,
        reward,
        next_state
    ):

        state = self.get_state_key(state)
        next_state = self.get_state_key(next_state)

        current = self.q_table[state][action]

        future = max(
            self.q_table[next_state]
        )

        self.q_table[state][action] = (
            current
            + self.alpha *
            (
                reward
                + self.gamma * future
                - current
            )
        )

    def decay(self):

        self.epsilon = max(
            self.epsilon_min,
            self.epsilon * self.epsilon_decay
        )