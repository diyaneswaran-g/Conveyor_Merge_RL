class AlternatingController:

    def __init__(self):
        self.next = 0

    def select_action(self, env):

        if env.output_busy:
            return 2

        if env.downstream_blocked:
            return 2

        if env.left_queue == 0 and env.right_queue == 0:
            return 2

        if env.left_queue > 0 and env.right_queue == 0:
            return 0

        if env.right_queue > 0 and env.left_queue == 0:
            return 1

        action = self.next
        self.next = 1 - self.next

        return action


class FixedPriorityController:

    def select_action(self, env):

        if env.output_busy:
            return 2

        if env.downstream_blocked:
            return 2

        if env.left_queue > 0:
            return 0

        if env.right_queue > 0:
            return 1

        return 2


class LongestQueueController:

    def select_action(self, env):

        if env.output_busy:
            return 2

        if env.downstream_blocked:
            return 2

        if env.left_queue == 0 and env.right_queue == 0:
            return 2

        if env.left_queue >= env.right_queue:
            if env.left_queue > 0:
                return 0

        if env.right_queue > 0:
            return 1

        return 2


__all__ = [
    "AlternatingController",
    "FixedPriorityController",
    "LongestQueueController",
]
