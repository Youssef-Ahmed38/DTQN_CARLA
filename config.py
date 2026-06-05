"""
config.py
----------
Centralized configuration for the DTQN-CARLA project.

All values are taken from Table 2 of:
    Ben ELallid et al., "Enhancing Autonomous Vehicle control in complex
    scenarios with Deep Transformer Reinforcement Learning",
    Engineering Applications of Artificial Intelligence 158 (2025) 111483.
"""

import os
import torch


class Config:
    # -----------------------------------------------------------------
    # General
    # -----------------------------------------------------------------
    SEED = 42
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

    # File paths
    PROJECT_ROOT  = os.path.dirname(os.path.abspath(__file__))
    CHECKPOINT_DIR = os.path.join(PROJECT_ROOT, "checkpoints")
    LOG_DIR        = os.path.join(PROJECT_ROOT, "logs")
    RESULT_DIR     = os.path.join(PROJECT_ROOT, "results")

    # -----------------------------------------------------------------
    # CARLA simulator
    # -----------------------------------------------------------------
    CARLA_HOST       = "127.0.0.1"
    CARLA_PORT       = 2000
    CARLA_TIMEOUT    = 20.0     # seconds
    CARLA_TOWN       = "Town04"  # training town (paper Fig.8a/b)
    CARLA_TEST_TOWNS = ["Town04", "Town04", "Town03"]   # 3 test intersections

    SYNCHRONOUS_MODE = True
    FIXED_DELTA_SECONDS = 0.2   # 5 fps  (paper §5)
    NO_RENDERING_MODE   = False

    # -----------------------------------------------------------------
    # Image / state space
    # -----------------------------------------------------------------
    IMG_WIDTH    = 800   # camera capture resolution
    IMG_HEIGHT   = 600
    RESIZED_DIM  = 84    # resized to 84x84 (paper §4)
    FRAME_STACK  = 4     # k = 4 consecutive frames (paper §4)
    CHANNELS     = 1     # grayscale

    # -----------------------------------------------------------------
    # Traffic configuration (paper §5)
    # -----------------------------------------------------------------
    NUM_VEHICLES        = 200
    NUM_PEDESTRIANS     = 100
    PEDESTRIAN_CROSSWALK_PCT = 0.80   # 80 % of pedestrians use crosswalks
    SAFE_DISTANCE_M     = 2.5         # min distance to leading vehicle
    SPEED_LIMIT_MPS     = 30.0        # m/s   (V_limit)

    # Density scenarios for testing (paper §6.2)
    TEST_DENSITIES = [
        (50,  50),
        (100, 100),
        (140, 140),
        (200, 200),
        (220, 220),
    ]

    # -----------------------------------------------------------------
    # Reward function constants
    # -----------------------------------------------------------------
    C_COLLISION       = -100.0   # collision penalty
    R_OFFROAD         = -0.05    # per-step off-road
    R_OTHERLANE       = -0.05    # per-step wrong lane
    R_GOAL_REACHED    = 100.0
    DEST_THRESHOLD_M  = 5.0      # how close counts as "arrived"

    # -----------------------------------------------------------------
    # Discrete action space (Table 1 of the paper)
    #     (steer, throttle, brake)
    # -----------------------------------------------------------------
    ACTIONS = [
        ( 0.0, 0.0, 0.0),   # 0  Coast
        (-0.5, 0.5, 0.0),   # 1  Turn left & accelerate
        ( 0.5, 0.5, 0.0),   # 2  Turn right & accelerate
        ( 0.0, 1.0, 0.0),   # 3  Full forward
        ( 0.0, 0.0, 0.5),   # 4  Brake
        (-0.05, 0.5, 0.0),  # 5  Slight turn left & accelerate
        ( 0.05, 0.5, 0.0),  # 6  Slight turn right & accelerate
        ( 0.0, 0.5, 0.0),   # 7  Maintain forward
        ( 0.0, 0.6, 0.0),   # 8  Accelerate moderately
    ]
    N_ACTIONS = len(ACTIONS)   # 9

    # -----------------------------------------------------------------
    # Model architecture
    # -----------------------------------------------------------------
    # CNN (paper §4 / Fig.4)  - matches DQN-style 32/64/64 filters that
    # produce the 20x20, 9x9, 7x7 feature maps reported in the paper.
    CNN_FILTERS = (32, 64, 64)
    CNN_KERNELS = (8, 4, 3)
    CNN_STRIDES = (4, 2, 1)
    CNN_FEATURE_DIM = 3136          # 7 * 7 * 64

    # Transformer encoder (Table 2)
    TRANSFORMER_EMBED_DIM   = CNN_FEATURE_DIM   # 3136
    TRANSFORMER_NUM_HEADS   = 4
    TRANSFORMER_FFN_DIM     = 512               # hidden dim
    TRANSFORMER_NUM_LAYERS  = 1
    TRANSFORMER_DROPOUT     = 0.1

    # Q-head fully connected size (paper Fig.1: 1x512 -> 1x9)
    FC_HIDDEN = 512

    # -----------------------------------------------------------------
    # Reinforcement-learning hyper-parameters (Table 2)
    # -----------------------------------------------------------------
    LEARNING_RATE        = 1e-3
    NUM_EPISODES         = 3000
    BATCH_SIZE           = 64
    GAMMA                = 0.99
    EPS_START            = 1.0
    EPS_END              = 0.01
    EPS_DECAY_EPISODES   = 1500    # linear decay over this many episodes
    REPLAY_MEMORY_SIZE   = 10_000
    MAX_STEPS_PER_EP     = 800

    TARGET_UPDATE_EVERY  = 1000    # gradient steps between hard target sync
    LEARN_START_AFTER    = 1_000   # populate buffer before learning
    LEARN_EVERY          = 4       # gradient step every N env steps

    # Logging / checkpointing
    LOG_EVERY_EP   = 1
    SAVE_EVERY_EP  = 100
    SCORE_WINDOW   = 100           # running-mean window used in plot

    # -----------------------------------------------------------------
    # Evaluation
    # -----------------------------------------------------------------
    EVAL_EPISODES_PER_DENSITY = 10
    EVAL_REPEATS              = 10  # 10 repeats per density (paper §6.2)


cfg = Config()

# Make sure output dirs exist
for d in (cfg.CHECKPOINT_DIR, cfg.LOG_DIR, cfg.RESULT_DIR):
    os.makedirs(d, exist_ok=True)
