"""
smoke_test.py
-------------
Quick sanity check that the project is wired correctly.

What it does
------------
1.  Imports every module.
2.  Builds the DTQN and prints its parameter count.
3.  Runs a forward pass on a random tensor.
4.  Optionally connects to a running CARLA server (--with-carla)
    and spawns/destroys 5 background vehicles to validate the env.

It does NOT train or run a full episode.
"""

import argparse
import numpy as np
import torch

from config       import cfg
from models       import build_model
from replay_buffer import ReplayBuffer


def test_models() -> None:
    print("\n[1/3] Testing model forward pass ...")
    bsz = 2
    dummy = torch.zeros(bsz, cfg.FRAME_STACK, cfg.RESIZED_DIM, cfg.RESIZED_DIM,
                        device=cfg.DEVICE)
    for name in ("dqn", "dtqn"):
        m = build_model(name)
        q = m(dummy)
        nparams = sum(p.numel() for p in m.parameters())
        assert q.shape == (bsz, cfg.N_ACTIONS), f"bad output: {q.shape}"
        print(f"   {name.upper():5s} ok   #params={nparams/1e6:6.2f}M   "
              f"Q={q.shape}")


def test_buffer() -> None:
    print("\n[2/3] Testing replay buffer ...")
    buf = ReplayBuffer(capacity=100)
    fake_s = np.zeros((cfg.FRAME_STACK, cfg.RESIZED_DIM, cfg.RESIZED_DIM),
                       dtype=np.uint8)
    for i in range(80):
        buf.push(fake_s, i % cfg.N_ACTIONS, float(i), fake_s, i % 5 == 0)
    s, a, r, ns, d = buf.sample(batch_size=cfg.BATCH_SIZE)
    assert s.shape == (cfg.BATCH_SIZE, cfg.FRAME_STACK,
                        cfg.RESIZED_DIM, cfg.RESIZED_DIM)
    print(f"   buffer size = {len(buf)}, sampled batch shape = {s.shape}")


def test_carla() -> None:
    print("\n[3/3] Testing CARLA connection ...")
    from carla_env import CarlaEnv
    env = CarlaEnv(num_vehicles=5, num_pedestrians=5, max_steps=10)
    obs = env.reset()
    assert obs.shape == (cfg.FRAME_STACK, cfg.RESIZED_DIM, cfg.RESIZED_DIM)
    print(f"   initial obs shape: {obs.shape}, dtype: {obs.dtype}")

    # Take a couple of "coast" actions
    for _ in range(5):
        obs, r, done, info = env.step(0)
    print(f"   ran 5 steps    last reward = {r:.3f}   done = {done}")
    env.close()
    print("   CARLA round-trip OK")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--with-carla", action="store_true",
                    help="Also exercise the live CarlaEnv (requires running sim)")
    args = ap.parse_args()

    test_models()
    test_buffer()
    if args.with_carla:
        test_carla()
    print("\nAll smoke tests passed.")


if __name__ == "__main__":
    main()
