import numpy as np

def spawn_child_rngs(rng, num_seeds):
  # In numpy 1.25+, we can just say rng.spawn(num_seeds)
  return [np.random.default_rng(seed) for seed in rng.bit_generator._seed_seq.spawn(num_seeds)]
