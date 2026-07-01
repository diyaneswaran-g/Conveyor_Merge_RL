import random
import numpy as np


class MergeEnv:

    def __init__(self):

        self.max_queue = 20

        self.left_queue = 0
        self.right_queue = 0

        self.output_busy = 0
        self.downstream_blocked = 0

        self.previous_action = 2

        self.left_wait = 0
        self.right_wait = 0

        self.time = 0

        self.merge_timer = 0
        self.merge_time = 2

        #self.merge_timer = 0

        # # update merge occupancy
        # if self.merge_timer > 0:
        #     self.merge_timer -= 1

        # if self.merge_timer > 0:
        #     self.output_busy = 1
        # else:
        #     self.output_busy = 0

    def reset(self):

        self.left_queue = 0
        self.right_queue = 0

        self.output_busy = 0
        self.downstream_blocked = 0

        self.previous_action = 2

        self.left_wait = 0
        self.right_wait = 0

        self.time = 0
        
        self.merge_timer = 0

        return self.get_state()

    def get_state(self):

        return np.array([
            self.left_queue,
            self.right_queue,
            self.output_busy,
            self.downstream_blocked,
            self.previous_action,
            self.left_wait,
            self.right_wait
        ])

    # def step(self, action):

    #     reward = 0
    #     done = False

    #     return self.get_state(), reward, done, {}
    def step(self, action):

        self.time += 1
        reward = 0
        done = False

        # update merge occupancy
        if self.merge_timer > 0:
            self.merge_timer -= 1

        if self.merge_timer > 0:
            self.output_busy = 1
        else:
            self.output_busy = 0
        

        # random arrivals
        if random.random() < 0.15:
            self.left_queue = min(
                self.left_queue + 1,
                self.max_queue
            )

        if random.random() < 0.15:
            self.right_queue = min(
                self.right_queue + 1,
                self.max_queue
            )

        # Random downstream blockage
        if random.random() < 0.05:
            self.downstream_blocked = 1

        if self.downstream_blocked == 1:
            
            if random.random() < 0.30:
                self.downstream_blocked = 0 

        # Update waiting counters
        if self.left_queue > 0:
            self.left_wait += 1
        else:
            self.left_wait = 0

        if self.right_queue > 0:
            self.right_wait += 1
        else:
            self.right_wait = 0

        ## Execute action   ##

        # release left
        if action == 0:

            # if self.left_queue > 0 and self.output_busy == 0:
            if (self.left_queue > 0 and self.output_busy == 0 and self.downstream_blocked == 0):

                self.left_queue -= 1
                self.output_busy = 1
                #reward += 5
                #self.output_busy = 1
                self.merge_timer = self.merge_time
                reward += 5
            
            else:
                reward -= 10

        # release right
        elif action == 1:

            # if self.right_queue > 0 and self.output_busy == 0:
            if (self.right_queue > 0 and self.output_busy == 0 and self.downstream_blocked == 0):
                self.right_queue -= 1
                #self.output_busy = 1
                #reward += 5
                self.output_busy = 1
                self.merge_timer = self.merge_time
                reward += 5
                
            else:
                reward -= 10

        # wait
        else:
            reward -= 1
        
        # Queue waiting penalty
        reward -= 0.1 * (
            self.left_queue +
            self.right_queue
        )
        
        
        # Starvation penalty
        if self.left_wait > 10:
            reward -= 2

        if self.right_wait > 10:
            reward -= 2

        # Save previous action
        self.previous_action = action

        # Episode termination
        if self.time >= 200:
            done = True
        #     # DEBUG
        # print(
        #     f"time={self.time}",
        #     f"timer={self.merge_timer}",
        #     f"busy={self.output_busy}",
        #     f"LQ={self.left_queue}",
        #     f"RQ={self.right_queue}",
        #     f"action={action}",
        #     f"reward={reward:.2f}"
        # )    



        # # output becomes free again
        # self.output_busy = 0



        


        return (
            self.get_state(),
            reward,
            done,
            {}
        )



# if __name__ == "__main__":

#     env = MergeEnv()

#     s = env.reset()

#     print(s)

if __name__ == "__main__":

    env = MergeEnv()

    state = env.reset()

    for i in range(20):

        action = random.randint(0, 2)

        next_state, reward, done, _ = env.step(action)

        # print(
        #     "step:", i,
        #     "action:", action,
        #     "state:", next_state,
        #     "reward:", reward
        # )
        print(
            f"step={i:2d}",
            f"action={action}",
            f"LQ={env.left_queue}",
            f"RQ={env.right_queue}",
            f"busy={env.output_busy}",
            f"blocked={env.downstream_blocked}",
            f"reward={reward:.2f}"
            )