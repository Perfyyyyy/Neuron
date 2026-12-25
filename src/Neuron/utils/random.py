import random
import numpy as np

def _checkSeed(seed):
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)) or not 0 <= seed < 2 ** 32:
        raise ValueError('seed must be an integer from 0 to 2**32 - 1')
    return int(seed)

def seedEverything(seed):
    seed = _checkSeed(seed)
    random.seed(seed)
    np.random.seed(seed)
    return np.random.default_rng(seed)

def spawnSeeds(seed, count):
    states = np.random.SeedSequence(_checkSeed(seed)).generate_state(count)
    return [int(s) for s in states]