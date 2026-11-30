"""Port of ``UDFNet-Original/utils/utils.save_checkpoint`` / ``load_checkpoint``.

``save_checkpoint`` is verbatim: ``checkpoint.pt`` is overwritten every epoch and copied to ``model_best.pt`` when the
epoch improved the tuning metric. ``load_checkpoint`` adds ``map_location`` and ``weights_only=True`` (implementation
only: the saved state contains tensors, numbers and plain containers, so loading is identical; ``weights_only`` avoids
unpickling arbitrary objects). The released lossy resume is NOT reproduced (Phase 4A decision 1).
"""
import os
import shutil

import torch


def save_checkpoint(state, is_best, checkpoint_path, filename="checkpoint.pt"):
    filename = os.path.join(checkpoint_path, filename)
    torch.save(state, filename)
    if is_best:
        shutil.copyfile(filename, os.path.join(checkpoint_path, "model_best.pt"))


def load_checkpoint(model, path, map_location=None):
    best_checkpoint = torch.load(path, map_location=map_location, weights_only=True)
    model.load_state_dict(best_checkpoint["state_dict"])
    return best_checkpoint
