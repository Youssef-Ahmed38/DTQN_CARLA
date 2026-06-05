from env_dummy import DummyCARLAEnv
from replay_buffer import ReplayBuffer
from agent import Agent
import numpy as np

env = DummyCARLAEnv()
agent = Agent()
buffer = ReplayBuffer()

episodes = 1000
seq_len = 4

for ep in range(episodes):

    state = env.reset()
    episode_reward = 0

    state_seq = [state for _ in range(seq_len)]

    for t in range(200):

        action = agent.act(np.array(state_seq))

        next_state, reward, done, _ = env.step(action)

        next_state_seq = state_seq[1:] + [next_state]

        buffer.push(state_seq, action, reward, next_state_seq, done)

        state_seq = next_state_seq
        episode_reward += reward

        if buffer.size() > 64:
            batch = buffer.sample(64)
            loss = agent.train_step(batch)

        if done:
            break

    print(f"Episode {ep} | Reward: {episode_reward}")