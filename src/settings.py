import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # code_review/ (this file: code_review/src/)

# Data: one file per location, <DATA_DIR>/<location>.json (first 80 % of the sessions of each location)
DATA_DIR = os.path.join(ROOT, 'data', 'train')
VAL_DIR = os.path.join(os.path.dirname(DATA_DIR), 'val')     # last 20 %: validation split (test.py); it was used to
                                                             # choose among training variants, so it is not a test set
LOCATIONS = list(range(1, 13))

ANCHOR_POSITIONS = {
    1: (-0.75, 1.50),
    2: ( 0.75, 1.50),
    3: (-0.75, 0.00),
    4: ( 0.75, 0.00),
    5: (-0.57, -0.30),
    6: ( 0.57, -0.30),
}
ANCHORS = list(ANCHOR_POSITIONS)

C = 299702547
DWT_TIME_UNIT = 1 / (499.2e6 * 128.0)
UINT32 = 1 << 32

# Multi-seed training: one independent run per seed (train.py / test.py --seeds)
SEEDS = list(range(10))

# Outputs of one run (train.py / test.py / plot_training_curve.py --run NAME): runs/NAME/{models, log, result}
RUNS_DIR = os.path.join(ROOT, 'runs')


def run_dir(run, sub):
    """runs/<run>/<sub> (sub: 'models' | 'log' | 'result'), created if missing."""
    d = os.path.join(RUNS_DIR, run, sub)
    os.makedirs(d, exist_ok=True)
    return d

# DQN
BATCH_SIZE = 64
GAMMA = 0.9
TAU = 0.005
MEMORY_SIZE = 3000
MEMORY_SIZE_ALL_LEAVES = 15000   # train.py --all-leaves: 5 transitions per step -> same number of steps kept
MAX_STEP = 50

# Stage 1
EPISODES = 500
ANCHOR_DROP_PROB = 0.0
EPS_START = 1.0
EPS_END = 0.01
EPS_DECAY = 10000
LR = 1e-4

# Stage 2 (fine-tuning)
FINETUNE_EPISODES = 300
FINETUNE_DROP_PROB = 0.2
FINETUNE_EPS_START = 0.3
FINETUNE_LR = 5e-5

# Reward
BETA = 5.0              # azimuth error scale (deg)
ANGLE_KNEES = ((10.0, -0.25), (30.0, -1.0))   # Rangle beyond BETA: linear 0 -> -0.25 at 10 deg -> -1 at 30 deg, -1 beyond
FAIL_MEMORY = 20       # --fail-memory: a primary failure is remembered over this many steps (state slot 1 -> 0)
GEOM_SCALE = 1.0       # R_geom weight: the blind-zone penalty is in [-GEOM_SCALE, 0] (0.5 tried: C_geom05)
GEOM_EPS = 0.3          # R_geom blind zone: |q| > 1 - GEOM_EPS / baseline (m) is penalized
LEAF_FAIL = -2.0        # leaf fail while some other leaf of the primary works (default, Rbest off; --best: Rbest-based);
                        # = the worst success (GEOM_SCALE * -1 + Rangle -1), so localizing with any working pair is never worse
PRIMARY_FAIL = -2.5     # primary fail, and leaf fail when no leaf of the primary works (the primary was a bad choice)
