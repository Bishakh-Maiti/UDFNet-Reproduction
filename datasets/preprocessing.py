"""Preprocessing operations of the released UDFNet code (UDFNet-Original/data_loader.py, main_test.py).

Every function here either is a verbatim port or is proven equivalent to one (tests/test_datasets.py compares them
with the original functions compiled from the original files). Spec: docs/PHASE3A_DATASET_SPEC.md, Sec. 2.

* ``minmax_normalize``      verbatim (data_loader.py / main_test.py): global over the whole array, in the array's dtype
* ``addZeroPadding``        verbatim (data_loader.py version: float32 output array)
* ``create_pos_without_zero``  same row-major order as ``createPosWithoutZero``
* ``normalized_padded_cube``   ``addZeroPadding(minmax_normalize(a), margin)`` evaluated in row chunks; bit-identical,
                               without materialising a full-size normalised copy (needed for Berlin)
* ``split_by_class_counts``    verbatim port of the FIRST (shadowed) ``splitTrainTestSet`` (data_loader.py line 49),
                               used only by the released-code diagnostic
"""
import numpy as np
from sklearn.utils import shuffle


def minmax_normalize(array):
    amin = np.min(array)
    amax = np.max(array)
    return (array - amin) / (amax - amin)


def addZeroPadding(X, margin=2):
    newX = np.zeros((
        X.shape[0] + 2 * margin,
        X.shape[1] + 2 * margin,
        X.shape[2]), dtype=np.float32)  # Use float32
    newX[margin:X.shape[0] + margin, margin:X.shape[1] + margin, :] = X
    return newX


def create_pos_without_zero(gt):
    """(N, 2) array of (row, col) for gt > 0, in the row-major order of ``createPosWithoutZero``."""
    r, c = np.nonzero(np.asarray(gt) > 0)
    return np.stack([r, c], axis=1)


def normalized_padded_cube(array, margin, rows_per_chunk=64):
    """``addZeroPadding(minmax_normalize(array), margin)`` without a full normalised copy.

    ``amin``/``amax`` are the global numpy scalars of the whole array (as in ``minmax_normalize``); each row chunk
    is ``(array[rows] - amin) / (amax - amin)`` -- the same elementwise operations with the same operand dtypes, so
    every value is bit-identical to the unchunked formula -- and is written into a float32 zero-padded array (the
    same float64->float32 assignment cast as ``addZeroPadding``). A 2-D input (Trento LiDAR) is normalised as 2-D
    and then given a trailing channel axis, the original's normalise-then-``reshape((H, W, 1))`` order.

    Returns ``(padded_float32_cube, info)`` with the normalisation scalars and the normalised dtype.
    """
    amin = np.min(array)
    amax = np.max(array)
    H, W = array.shape[:2]
    C = 1 if array.ndim == 2 else array.shape[2]
    out = np.zeros((H + 2 * margin, W + 2 * margin, C), dtype=np.float32)
    norm_dtype = None
    for r0 in range(0, H, rows_per_chunk):
        chunk = (array[r0:r0 + rows_per_chunk] - amin) / (amax - amin)
        norm_dtype = chunk.dtype
        if chunk.ndim == 2:
            chunk = chunk.reshape((chunk.shape[0], W, 1))
        out[margin + r0:margin + r0 + chunk.shape[0], margin:margin + W, :] = chunk
    info = {"min": float(amin), "max": float(amax), "source_dtype": str(array.dtype),
            "normalized_dtype": str(norm_dtype)}
    return out, info


def extract_patch(padded, row, col, window):
    """``zeroPaddingX[i:i + windowSize, j:j + windowSize, :]`` (createImgCubeGenerator), HWC, for unpadded (row, col)."""
    return padded[row:row + window, col:col + window, :]


def split_by_class_counts(X, gt, test_samples_per_class, randomState):
    """Verbatim port of the FIRST ``splitTrainTestSet`` in data_loader.py (shadowed in the original module by the
    later ratio-based definition, which is why the released ``build_datasets`` cannot run as published)."""
    X_train, X_test, gt_train, gt_test = [], [], [], []
    for label, test_count in test_samples_per_class.items():
        # Find the indices of the current class
        indices = np.where(gt == label)[0]
        # Shuffle indices
        indices = shuffle(indices, random_state=randomState)
        # Split according to the specified number of test samples
        test_indices = indices[:test_count]
        train_indices = indices[test_count:]
        # Append to the train/test lists
        X_train.append(X[train_indices])
        X_test.append(X[test_indices])
        gt_train.append(gt[train_indices])
        gt_test.append(gt[test_indices])

    # Concatenate all class-specific splits
    X_train = np.concatenate(X_train)
    X_test = np.concatenate(X_test)
    gt_train = np.concatenate(gt_train)
    gt_test = np.concatenate(gt_test)

    # Shuffle the train and test sets to mix the classes
    X_train, gt_train = shuffle(X_train, gt_train, random_state=randomState)
    X_test, gt_test = shuffle(X_test, gt_test, random_state=randomState)

    return X_train, X_test, gt_train, gt_test
