# DTQN-CARLA: Deep Transformer Q-Networks for Autonomous Vehicle Control

A faithful reference implementation of

> **Ben ELallid, Benamar, Bagaa, Mrani** — *"Enhancing Autonomous Vehicle control in complex scenarios with Deep Transformer Reinforcement Learning"*  
> *Engineering Applications of Artificial Intelligence* **158** (2025) 111483.

The paper proposes **DTQN** — a Deep Q-Network whose state encoder combines a
small CNN (for per-frame spatial features) with a Transformer encoder (for
temporal dependencies across stacked frames). This repo trains and evaluates
both the proposed DTQN and the DQN baseline on the **CARLA 0.9.10** simulator
in dense-intersection scenarios.

---

## 1. Project layout

```

## 2. System view

```mermaid
flowchart LR
    A[CARLA camera and state] --> B[CNN spatial encoder]
    B --> C[Transformer temporal encoder]
    C --> D[DTQN action values]
    D --> E[Vehicle control]
    E --> A
```

## Reproducibility

Use `requirements.txt`, review the simulator version in the configuration, run `smoke_test.py` before training, and keep checkpoints outside version control. Compare the DTQN and DQN baselines using the evaluation script rather than relying on a single training curve.
dtqn_carla/
├── config.py            # all hyperparameters (Table 2 of the paper)
├── carla_env.py         # CARLA wrapper (Gym-style), traffic + sensors + reward
├── models.py            # CNN, Transformer encoder, DTQN, DQN
├── replay_buffer.py     # uniform experience replay
├── agent.py             # epsilon-greedy + Bellman update + target net
├── train.py             # training loop (Section 6.1)
├── test.py              # 3-intersection × 5-density evaluation (Section 6.2)
├── smoke_test.py        # quick sanity check
├── utils.py             # logging + plotting helpers
├── requirements.txt
├── checkpoints/         # model weights are saved here
├── logs/                # per-episode JSONL logs
└── results/             # generated PNG figures + JSON eval results
```

---

## 2. Architecture summary (paper §4)

```
                 (4, 84, 84)               (1, 3136)                  (1, 3136)
state s_t  ─►  CNN feat. extractor  ─►   per-frame feature  ─►  Transformer  ─►  FC(512) ─► Q(s,·)
                3 Conv layers                                     encoder            ReLU       9 outputs
              (32 → 64 → 64 filters,                              4-head MHA
               strides 4, 2, 1, no pooling)                       FFN=512
```

Key numbers reproduced from Table 2:

| Parameter            | Value |
|----------------------|-------|
| Learning rate        | 1e-3 |
| Episodes             | 3000 |
| Batch size           | 64 |
| Gamma                | 0.99 |
| Epsilon start / end  | 1.0 / 0.01 |
| Replay buffer size   | 10 000 |
| Embedding dim        | 3136 |
| Attention heads      | 4 |
| FFN hidden dim       | 512 |
| Collision penalty    | -100 |
| Speed limit          | 30 m/s |

Action space (Table 1, 9 discrete actions) is encoded in `config.ACTIONS`.

Reward (Eq. 4): `R_t1` (collision penalty) + `R_t2` (goal-progress) + `R_t3`
(speed) + `R_t4`+`R_t5` (lane/off-road) + `R_t6` (goal-reached bonus).

---

## 3. Installation

### 3.1  Install CARLA 0.9.10

Download the **CARLA 0.9.10** package from the official releases page:
<https://github.com/carla-simulator/carla/releases/tag/0.9.10>

```bash
# Linux example
tar -xzf CARLA_0.9.10.tar.gz -C ~/carla_0.9.10
cd ~/carla_0.9.10
./ImportAssets.sh     # one-time
```

### 3.2  Install the CARLA Python API

CARLA 0.9.10 ships a Python 3.7 `.egg`. The cleanest way is to add it to
`PYTHONPATH`, or install via pip if you prefer:

```bash
# Option A - PYTHONPATH (preferred)
export PYTHONPATH="$PYTHONPATH:~/carla_0.9.10/PythonAPI/carla/dist/carla-0.9.10-py3.7-linux-x86_64.egg"
export PYTHONPATH="$PYTHONPATH:~/carla_0.9.10/PythonAPI/carla"

# Option B - install the .whl shipped in the package (if present)
pip install ~/carla_0.9.10/PythonAPI/carla/dist/carla-0.9.10-cp37-cp37m-manylinux_2_27_x86_64.whl
```

> **Important:** CARLA 0.9.10's Python API is built for **Python 3.7**.
> If you must use a newer Python you have two options:
> 1. upgrade CARLA (e.g. 0.9.13 ships 3.8 / 3.10 wheels) and keep this code as-is;
> 2. or rebuild the egg from source against your interpreter.
> Newer CARLAs are backward-compatible with the API we use here.

### 3.3  Create the Python environment

```bash
# Conda (recommended - matches CARLA 0.9.10's Python 3.7 wheel)
conda create -n dtqn python=3.7 -y
conda activate dtqn

# Project deps
pip install -r requirements.txt
```

If you have a CUDA-capable GPU, install the matching torch build, e.g.

```bash
pip install torch==1.10.1+cu113 torchvision==0.11.2+cu113 \
            -f https://download.pytorch.org/whl/cu113/torch_stable.html
```

### 3.4  Verify

```bash
python smoke_test.py                  # models + buffer only (no CARLA needed)
```

Once CARLA is running you can also do:

```bash
# Terminal 1
./CarlaUE4.sh -world-port=2000 -quality-level=Epic

# Terminal 2
python smoke_test.py --with-carla     # full round-trip incl. env reset/step
```

---

## 4. Training

In **terminal 1**, start the simulator (it must be live for the duration of
training):

```bash
./CarlaUE4.sh -world-port=2000 -quality-level=Epic
```

In **terminal 2**, train the proposed model:

```bash
python train.py --model dtqn
```

Train the DQN baseline (for the apples-to-apples comparison shown in Fig. 7):

```bash
python train.py --model dqn
```

Outputs:

* `checkpoints/dtqn_ep{100,200,...,3000}.pt`
* `logs/dtqn_train.jsonl` — one JSON line per episode
* `results/training_curves.png` — running-mean reward (paper Fig. 7)

Resuming from a checkpoint:

```bash
python train.py --model dtqn --resume checkpoints/dtqn_ep1500.pt
```

---

## 5. Evaluation (reproduces Section 6.2 / Fig. 8 + Fig. 9)

Once you have trained checkpoints for both DQN and DTQN:

```bash
python test.py \
    --dqn_ckpt  checkpoints/dqn_ep3000.pt \
    --dtqn_ckpt checkpoints/dtqn_ep3000.pt \
    --repeats 10
```

This runs:

* 3 intersections (Town04 training, Town04 alternate, Town03)
* 5 density levels — (50, 50), (100, 100), (140, 140), (200, 200), (220, 220)
* 10 repeats per (intersection, density)
* For each episode records **travel delay** (s) and **collision count**.

Generated artefacts:

* `results/dqn_eval.json`, `results/dtqn_eval.json` — raw numbers
* `results/travel_inter{1,2,3}.png` — Fig. 9 (a, c, e)
* `results/collision_inter{1,2,3}.png` — Fig. 9 (b, d, f)

---

## 6. Customising the experiment

Every knob lives in `config.py`. Common edits:

* **Faster smoke run**: drop `NUM_EPISODES`, `MAX_STEPS_PER_EP`,
  `NUM_VEHICLES`, `NUM_PEDESTRIANS`.
* **Different reward weights**: tweak `C_COLLISION`, `R_OFFROAD`, `R_GOAL_REACHED`.
* **Different CARLA host/port**: change `CARLA_HOST` / `CARLA_PORT`.
* **Headless server**: launch CARLA with
  `./CarlaUE4.sh -RenderOffScreen` and set `NO_RENDERING_MODE = True`.

---

## 7. Troubleshooting

| Symptom | Likely cause / fix |
|---------|-------------------|
| `RuntimeError: time-out connecting to simulator` | Simulator not running or wrong port. Start `./CarlaUE4.sh -world-port=2000` first. |
| `Failed to spawn ego vehicle` | All spawn points occupied. Try a different `--town` or `client.reload_world()`. |
| `out of memory` on GPU | DTQN is ~44 M params with 3136-dim attention. Lower `BATCH_SIZE`, or move to `cpu` via `cfg.DEVICE`. |
| Walkers don't move | CARLA navigation mesh missing — the town wasn't imported with `ImportAssets.sh`. |
| Slow training | Ensure `SYNCHRONOUS_MODE=True` and `FIXED_DELTA_SECONDS=0.2`; set `-quality-level=Low` on the sim. |
| ImportError: `carla` | `PYTHONPATH` not set; see step 3.2. |

---

## 8. Citation

```bibtex
@article{benelallid2025dtqn,
  title   = {Enhancing Autonomous Vehicle control in complex scenarios
             with Deep Transformer Reinforcement Learning},
  author  = {Ben ELallid, Badr and Benamar, Nabil and Bagaa, Miloud and Mrani, Nabil},
  journal = {Engineering Applications of Artificial Intelligence},
  volume  = {158},
  pages   = {111483},
  year    = {2025},
  doi     = {10.1016/j.engappai.2025.111483}
}
```

---

## 9. License

The code in this repository is an independent re-implementation provided for
research and educational use. The CARLA simulator and Python API are licensed
under the MIT License by the CARLA team.
