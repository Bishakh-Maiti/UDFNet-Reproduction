"""Verbatim port of ``UDFNet-Original/utils/utils.set_seed`` (verified identical RNG states in
tests/test_trainer_equivalence.py::test_set_seed_port_matches_original)."""
import random

import numpy as np
import torch


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
