# src/depressor/utils/seed.py
import os
import random
import numpy as np

def set_global_seed(seed: int = 42) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    # Torch/TF seeding is done in model phases to avoid hard dependency here.
