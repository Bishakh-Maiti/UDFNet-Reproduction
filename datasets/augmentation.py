"""Offline x3 augmentation of the released code (data_aug_single_batch), regenerated lazily and exactly.

Spec: docs/PHASE3A_DATASET_SPEC.md, Sec. 2.4 and 4.

Original per-pixel operations, in call order (data_loader.py ``data_aug_single_batch``)::

    noise     = np.random.normal(0.0, 0.02, size=hsi.shape)
    noise_sar = np.random.normal(0.0, 0.02, size=sar.shape)
    variants  = [hsi, np.flip(hsi + noise, axis=1), np.rot90(hsi, k=k)]     (same for sar with noise_sar)
    k         = np.random.randint(4)            # drawn after both noise arrays, shared by both modalities
    outputs cast to float32 (labels repeated x3, int8)

Lazy mechanism: an ``AugmentationStream`` walks its pixels in a fixed order with ``numpy.random.RandomState(seed)``
(the same MT19937 stream as ``np.random.seed(seed)`` + ``np.random.*``). Before each pixel it records
``get_state()`` (which includes MT19937's cached second Gaussian) and then performs exactly that pixel's three draws
to advance the stream. A sample is regenerated on demand by ``set_state()`` + the same draws, so every sample is a
pure function of (pixel position in stream, variant) and equals one sequential materialised pass bit for bit,
regardless of access order or batching. ``k`` is recorded during the walk (identical to the regenerated value) so the
rotation variant does not need to regenerate the noise.

Streams (spec Sec. 4.2): clean training subset ``RandomState(aug_seed)``; clean validation subset
``RandomState([aug_seed, 1])``; released-code diagnostic ``RandomState(aug_seed)`` over all labelled pixels.
"""
import numpy as np

NOISE_LEVEL = 0.02   # data_aug_single_batch: noise_level = 0.02
N_VARIANTS = 3       # [original, flip(+noise), rot90(k)]


def _draw(rs, hsi_shape, sar_shape):
    noise = rs.normal(0.0, NOISE_LEVEL, size=hsi_shape)
    noise_sar = rs.normal(0.0, NOISE_LEVEL, size=sar_shape)
    k = rs.randint(4)
    return noise, noise_sar, k


class AugmentationStream(object):
    """RNG-state snapshots for ``n_pixels`` pixels walked in order with ``RandomState(seed)``."""

    def __init__(self, seed, n_pixels, hsi_shape, sar_shape):
        self.seed = seed
        self.hsi_shape = tuple(hsi_shape)
        self.sar_shape = tuple(sar_shape)
        rs = np.random.RandomState(seed)
        self.states = []
        self.k = np.empty(n_pixels, dtype=np.int64)
        for t in range(n_pixels):
            self.states.append(rs.get_state())
            _, _, self.k[t] = _draw(rs, self.hsi_shape, self.sar_shape)

    def __len__(self):
        return len(self.states)

    def variant(self, t, hsi, sar, v):
        """Augmented (hsi, sar) for pixel ``t`` of this stream and variant ``v`` in {0, 1, 2}; float32, HWC."""
        if hsi.shape != self.hsi_shape or sar.shape != self.sar_shape:
            raise ValueError(f"patch shapes {hsi.shape}/{sar.shape} differ from stream shapes "
                             f"{self.hsi_shape}/{self.sar_shape}")
        if v == 0:
            h, s = hsi, sar
        elif v == 1:
            rs = np.random.RandomState()
            rs.set_state(self.states[t])
            noise, noise_sar, _ = _draw(rs, self.hsi_shape, self.sar_shape)
            h, s = np.flip(hsi + noise, axis=1), np.flip(sar + noise_sar, axis=1)
        elif v == 2:
            k = int(self.k[t])
            h, s = np.rot90(hsi, k=k), np.rot90(sar, k=k)
        else:
            raise ValueError(f"variant must be 0, 1 or 2, got {v}")
        return np.array(h, dtype=np.float32), np.array(s, dtype=np.float32)

    def regenerate_k(self, t):
        """Re-draw ``k`` from the stored state (used by tests to prove the cached k is the regenerated one)."""
        rs = np.random.RandomState()
        rs.set_state(self.states[t])
        return int(_draw(rs, self.hsi_shape, self.sar_shape)[2])


def materialize_sequential(seed, hsi_patches, sar_patches, labels):
    """Reference: ONE sequential pass over the pixels with ``np.random.seed(seed)``-equivalent stream, producing the
    same arrays as ``data_aug_single_batch`` (float32 patches, int8 labels). Used by tests only."""
    rs = np.random.RandomState(seed)
    Xh, Xl, y = [], [], []
    for hsi, sar, label in zip(hsi_patches, sar_patches, labels):
        Xh.append(hsi); Xl.append(sar); y.append(label)
        noise, noise_sar, k = _draw(rs, hsi.shape, sar.shape)
        Xh.append(np.flip(hsi + noise, axis=1)); Xl.append(np.flip(sar + noise_sar, axis=1))
        Xh.append(np.rot90(hsi, k=k)); Xl.append(np.rot90(sar, k=k))
        y.extend([label, label])
    return np.array(Xh, dtype=np.float32), np.array(Xl, dtype=np.float32), np.array(y, dtype=np.int8)
