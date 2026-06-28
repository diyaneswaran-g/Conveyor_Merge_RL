import torch
import torch.nn as nn
import torch.optim as optim
import random
from collections import deque
import numpy as np


##### The neural network #####

class DQN(nn.Module):

    def __init__(self):

        super().__init__()

        self.network = nn.Sequential(

            nn.Linear(7, 64),
            nn.ReLU(),

            nn.Linear(64, 64),
            nn.ReLU(),

            nn.Linear(64, 3)
        )

    def forward(self, x):
        return self.network(x)

#####  DQN Agent #####

class DQNAgent:

    def __init__(self):

        self.gamma = 0.95

        self.epsilon = 1.0
        self.epsilon_decay = 0.995
        self.epsilon_min = 0.01

        # self.batch_size = 64
        self.batch_size = 32


        self.memory = deque(maxlen=10000)

        self.model = DQN()

        self.optimizer = optim.Adam(
            self.model.parameters(),
            lr=0.001
        )

        self.loss_fn = nn.MSELoss()

    ##### Action selection  #####

    def select_action(self, state):

        if random.random() < self.epsilon:
            return random.randint(0, 2)

        state = torch.FloatTensor(state).unsqueeze(0)

        with torch.no_grad():
            q = self.model(state)

        return torch.argmax(q).item()
    
    ##### Storing experience #####

    def remember(
        self,
        state,
        action,
        reward,
        next_state,
        done
    ):

        self.memory.append(
            (
                state,
                action,
                reward,
                next_state,
                done
            )
        )


    # ##### Training function #####

    # def replay(self):

    #     if len(self.memory) < self.batch_size:
    #         return

    #     batch = random.sample(
    #         self.memory,
    #         min(self.batch_size, len(self.memory))
    #     )

    #     for (
    #         state,
    #         action,
    #         reward,
    #         next_state,
    #         done
    #     ) in batch:

    #         state = torch.FloatTensor(state)
    #         next_state = torch.FloatTensor(next_state)

    #         target = reward

    #         if not done:
    #             with torch.no_grad():
    #                 target += (
    #                     self.gamma *
    #                     torch.max(
    #                         self.model(next_state)
    #                     ).item()
    #                 )

    #         prediction = self.model(state)

    #         target_vector = prediction.clone()

    #         target_vector[action] = target

    #         loss = self.loss_fn(
    #             prediction,
    #             target_vector
    #         )

    #         self.optimizer.zero_grad()
    #         loss.backward()
    #         self.optimizer.step()


    def replay(self):

        # if len(self.memory) < self.batch_size:
        #     return
        if len(self.memory) < 1000:
            return


        batch = random.sample(
            self.memory,
            self.batch_size
        )

        # states = torch.FloatTensor(
        #     [x[0] for x in batch]
        # )

        # states = torch.FloatTensor(
        # [x[0] for x in batch]
        # )

        states = torch.FloatTensor(
       np.array([x[0] for x in batch])
        )

        actions = torch.LongTensor(
        np.array([x[1] for x in batch])
        )

        rewards = torch.FloatTensor(
            np.array([x[2] for x in batch])
        )

        next_states = torch.FloatTensor(
        np.array([x[3] for x in batch])
        )

        dones = torch.FloatTensor(
            np.array([x[4] for x in batch])
        )

        current_q = self.model(states)

        current_q = current_q.gather(
            1,
            actions.unsqueeze(1)
        ).squeeze()

        with torch.no_grad():

            next_q = self.model(
                next_states
            ).max(1)[0]

        target_q = rewards + (
            self.gamma *
            next_q *
            (1 - dones)
        )

        loss = self.loss_fn(
            current_q,
            target_q
        )

        self.optimizer.zero_grad()

        loss.backward()

        self.optimizer.step()




    ##### Epsilon decay #####

    def decay(self):

        self.epsilon = max(
            self.epsilon_min,
            self.epsilon *
            self.epsilon_decay
        )
