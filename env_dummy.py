import numpy as np

class DummyCARLAEnv:
    def __init__(self):
        self.action_space = 9
        self.state_shape = (4, 84, 84)

    def reset(self):
        return np.random.rand(4, 84, 84).astype(np.float32)

    def step(self, action):
        next_state = np.random.rand(4, 84, 84).astype(np.float32)

        reward = np.random.random()
        done = np.random.rand() > 0.95

        return next_state, reward, done, {}