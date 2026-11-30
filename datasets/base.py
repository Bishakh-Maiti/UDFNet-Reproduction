"""Lazy patch datasets over a zero-padded, normalised scene (spec Sec. 2.3, 3, 4).

Items follow the released ``main.CustomDataset`` convention::

    {'HSI': float32 (L, S, S), 'SAR': float32 (R, S, S), 'labels': int64 in 1..K (the trainer subtracts 1, as
     main.py does), 'indexes': int64 position of the sample in its dataset (used by the ranking-loss History)}

Patches are cut in HWC layout (``padded[i:i+S, j:j+S, :]``) and transposed to CHW only here, which equals the
original ``X.permute(0, 3, 1, 2)``.
"""
import numpy as np
import torch
from torch.utils.data import Dataset

from .augmentation import N_VARIANTS
from .preprocessing import extract_patch


class SceneCubes(object):
    """Normalised, zero-padded float32 cubes of one scene (HWC) plus patch geometry."""

    def __init__(self, hsi_padded, radar_padded, patch_size):
        if hsi_padded.shape[:2] != radar_padded.shape[:2]:
            raise ValueError("HSI and radar cubes are not co-registered")
        self.hsi = hsi_padded
        self.radar = radar_padded
        self.patch_size = int(patch_size)
        self.margin = (self.patch_size - 1) // 2

    @property
    def hsi_bands(self):
        return self.hsi.shape[2]

    @property
    def radar_bands(self):
        return self.radar.shape[2]

    def patch(self, row, col):
        """(hsi, radar) HWC patches centred on UNPADDED pixel (row, col)."""
        return (extract_patch(self.hsi, row, col, self.patch_size),
                extract_patch(self.radar, row, col, self.patch_size))


def _to_item(h, s, label, index):
    return {"HSI": torch.from_numpy(np.ascontiguousarray(np.transpose(h, (2, 0, 1)), dtype=np.float32)),
            "SAR": torch.from_numpy(np.ascontiguousarray(np.transpose(s, (2, 0, 1)), dtype=np.float32)),
            "labels": torch.tensor(int(label), dtype=torch.long),
            "indexes": torch.tensor(int(index), dtype=torch.long)}


class AugmentedPatchDataset(Dataset):
    """Augmented samples; sample ``n`` = (pixel ``pixel_of[n]`` of the stream, variant ``variant_of[n]``)."""

    def __init__(self, cubes, coords, labels, stream, pixel_of, variant_of):
        self.cubes = cubes
        self.coords = np.asarray(coords, dtype=np.int64)          # stream pixel t -> (row, col)
        self.pixel_labels = np.asarray(labels, dtype=np.int64)    # stream pixel t -> label 1..K
        self.stream = stream
        self.pixel_of = np.asarray(pixel_of, dtype=np.int64)
        self.variant_of = np.asarray(variant_of, dtype=np.int64)
        if len(self.coords) != len(stream):
            raise ValueError("one stream state per pixel is required")

    @classmethod
    def all_variants(cls, cubes, coords, labels, stream):
        """Pixel-major layout [p0v0, p0v1, p0v2, p1v0, ...] -- the layout of data_aug_single_batch's output."""
        n = len(coords)
        return cls(cubes, coords, labels, stream, np.repeat(np.arange(n), N_VARIANTS),
                   np.tile(np.arange(N_VARIANTS), n))

    def __len__(self):
        return len(self.pixel_of)

    def sample_arrays(self, n):
        """(hsi HWC float32, sar HWC float32, label) of sample n."""
        t, v = int(self.pixel_of[n]), int(self.variant_of[n])
        r, c = self.coords[t]
        h, s = self.cubes.patch(r, c)
        h, s = self.stream.variant(t, h, s, v)
        return h, s, int(self.pixel_labels[t])

    @property
    def labels(self):
        return self.pixel_labels[self.pixel_of]

    def source_pixels(self):
        """(row, col) of the ORIGINAL pixel behind every sample (for leakage checks)."""
        return self.coords[self.pixel_of]

    def __getitem__(self, n):
        h, s, y = self.sample_arrays(n)
        return _to_item(h, s, y, n)


class PixelPatchDataset(Dataset):
    """Un-augmented patches of a list of pixels (test / evaluation sets)."""

    def __init__(self, cubes, coords, labels):
        self.cubes = cubes
        self.coords = np.asarray(coords, dtype=np.int64)
        self.pixel_labels = np.asarray(labels, dtype=np.int64)

    def __len__(self):
        return len(self.coords)

    @property
    def labels(self):
        return self.pixel_labels

    def source_pixels(self):
        return self.coords

    def sample_arrays(self, n):
        r, c = self.coords[n]
        h, s = self.cubes.patch(r, c)
        return np.array(h, dtype=np.float32), np.array(s, dtype=np.float32), int(self.pixel_labels[n])

    def __getitem__(self, n):
        h, s, y = self.sample_arrays(n)
        return _to_item(h, s, y, n)
