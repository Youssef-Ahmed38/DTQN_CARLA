import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np

from model import DTQN

class Agent:
    def __init__(self):
        self.q_net = DTQN()
        self.target_net = DTQN()

        self.target_net.load_state_dict(self.q_net.state_dict())

        self.optimizer = optim.Adam(self.q_net.parameters(), lr=1e-3)
        self.loss_fn = nn.MSELoss()

        self.gamma = 0.99

    def act(self, state):
        state = torch.FloatTensor(state).unsqueeze(0)

        q_values = self.q_net(state)
        return torch.argmax(q_values).item()

    def train_step(self, batch):
        state, action, reward, next_state, done = batch

        state = torch.FloatTensor(state)
        next_state = torch.FloatTensor(next_state)
        action = torch.LongTensor(action)
        reward = torch.FloatTensor(reward)
        done = torch.FloatTensor(done)

        q_values = self.q_net(state)
        q_value = q_values.gather(1, action.unsqueeze(1)).squeeze()

        next_q = self.target_net(next_state).max(1)[0]
        expected_q = reward + self.gamma * next_q * (1 - done)

        loss = self.loss_fn(q_value, expected_q.detach())

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        return loss.item()