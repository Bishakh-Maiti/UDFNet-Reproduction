"""Recovery of the fixed Trento train/test pixel coordinates from the MFT patch files (audit Sec. H.1).

The fixed Trento split (Table 4: 819 train / 29,395 test) is distributed only as MFT patch files
(HSI_Tr/HSI_Te: N x 11 x 11 x 63, LIDAR_Tr/LIDAR_Te: N x 11 x 11 x 1, TrLabel/TeLabel) without pixel coordinates.
Procedure (identical to the verified audit procedure):

1. Normalise the full scene the way MFT stored its patches -- HSI per-band min-max, LiDAR (configured channel)
   global min-max -- ONLY to locate the patches. Model inputs use the released global min-max (preprocessing.py).
2. For every MFT patch, candidate pixels = labelled pixels whose centre spectrum is within 1e-6 (GPU if available).
3. Accept a pixel only if its allgrd label equals the MFT label AND the full zero-padded 11x11 HSI patch AND LiDAR
   patch both match within 1e-6. Exactly one pixel must be accepted, otherwise the recovery fails.
4. Verify: all coordinates unique; train/test disjoint; train u test == all labelled pixels; per-class counts equal
   the configured (paper) counts.

The result is cached in ``data_cache/trento_split.npz`` (git-ignored) with SHA-256 of all input files. On load, the
SHA-256 of the three full-scene files is re-checked and the MFT files' sizes and SHA-256 recorded at recovery time are
compared by size (the 1.8 GB MFT test file is not re-hashed on every load); any mismatch triggers recovery again.
"""
import hashlib
import json
import os

import numpy as np
import scipy.io as sio

from utils.config import resolve_repo_path

MFT_FILES = {"hsi_train": "HSI_Tr.mat", "hsi_test": "HSI_Te.mat", "lidar_train": "LIDAR_Tr.mat",
             "lidar_test": "LIDAR_Te.mat", "y_train": "TrLabel.mat", "y_test": "TeLabel.mat"}
MATCH_TOL = 1e-6
CACHE_VERSION = 1


class TrentoSplitError(RuntimeError):
    pass


def sha256_file(path, block=1 << 22):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(block), b""):
            h.update(b)
    return h.hexdigest()


def _scene_files(p):
    return {"hsi": p["hsi"], "radar": p["radar"], "labels": p["labels"]}


def _mft_files(p):
    return {k: os.path.join(p["mft_dir"], f) for k, f in MFT_FILES.items()}


def recover(cfg, device=None, log=print):
    """Run the recovery and return (train_coords, test_coords, provenance). Raises TrentoSplitError on failure."""
    import torch
    d, p = cfg["dataset"], cfg["dataset"]["paths"]
    ch, S = int(p["radar_channel"]), int(d["patch_size"])
    m = (S - 1) // 2
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    hsi = sio.loadmat(p["hsi"])[p["hsi_key"]].astype(np.float64)
    lid = sio.loadmat(p["radar"])[p["radar_key"]].astype(np.float64)[..., ch]
    gt = sio.loadmat(p["labels"])[p["labels_key"]].astype(np.int64)
    mn = hsi.min((0, 1), keepdims=True); mx = hsi.max((0, 1), keepdims=True)
    cube = (hsi - mn) / (mx - mn)                                   # MFT-style per-band (matching only)
    lc = (lid - lid.min()) / (lid.max() - lid.min())
    padh = np.pad(cube, ((m, m), (m, m), (0, 0))); padl = np.pad(lc, m)
    lab_r, lab_c = np.nonzero(gt)
    P = torch.tensor(cube[lab_r, lab_c], device=device, dtype=torch.float64)
    files = _mft_files(p)
    out, stats = {}, {}
    for tag in ("train", "test"):
        hp = sio.loadmat(files["hsi_" + tag])["Data"]
        lp = sio.loadmat(files["lidar_" + tag])["Data"]
        y = sio.loadmat(files["y_" + tag])["Data"].ravel().astype(np.int64)
        if hp.shape[1:] != (S, S, hsi.shape[2]) or lp.shape[1:] != (S, S, 1):
            raise TrentoSplitError(f"unexpected MFT {tag} patch shapes {hp.shape} / {lp.shape}")
        coords, n_ties, worst = [], 0, 0.0
        for s in range(0, len(y), 2048):
            dist = torch.cdist(torch.tensor(hp[s:s + 2048, m, m, :], device=device, dtype=torch.float64), P)
            dist = dist.cpu().numpy()
            for k in range(dist.shape[0]):
                g = s + k
                cand = np.nonzero(dist[k] < MATCH_TOL)[0]
                n_ties += int(len(cand) > 1)
                ok = []
                for j in cand:
                    r, c = lab_r[j], lab_c[j]
                    if gt[r, c] != y[g]:
                        continue
                    eh = np.abs(padh[r:r + S, c:c + S] - hp[g]).max()
                    el = np.abs(padl[r:r + S, c:c + S] - lp[g, :, :, 0]).max()
                    if eh < MATCH_TOL and el < MATCH_TOL:
                        ok.append((r, c, max(eh, el)))
                if len(ok) != 1:
                    raise TrentoSplitError(f"MFT {tag} sample {g}: {len(ok)} full-patch matches (need exactly 1)")
                coords.append(ok[0][:2]); worst = max(worst, ok[0][2])
        out[tag] = np.array(coords, dtype=np.int64)
        stats[tag] = {"n": len(y), "samples_with_tied_centre": n_ties, "max_full_patch_abs_err": float(worst)}
        log(f"[trento_split] {tag}: {len(y)} patches matched; {n_ties} tied centres resolved; "
            f"max full-patch |err| {worst:.2e}")
        del hp, lp
    verify(out["train"], out["test"], gt, d)
    prov = {"version": CACHE_VERSION, "radar_channel": ch, "patch_size": S, "match_tol": MATCH_TOL,
            "match_stats": stats,
            "scene_sha256": {k: sha256_file(v) for k, v in _scene_files(p).items()},
            "mft_sha256": {k: sha256_file(v) for k, v in files.items()},
            "mft_size": {k: os.path.getsize(v) for k, v in files.items()}}
    return out["train"], out["test"], prov


def verify(train, test, gt, dcfg):
    """Fail loudly unless the recovered sets satisfy every audit-H.1 property."""
    K = int(dcfg["num_classes"])
    tr = set(map(tuple, train.tolist())); te = set(map(tuple, test.tolist()))
    lab = set(zip(*[a.tolist() for a in np.nonzero(gt)]))
    problems = []
    if len(tr) != len(train) or len(te) != len(test):
        problems.append("duplicate coordinates")
    if tr & te:
        problems.append(f"{len(tr & te)} pixels in both train and test")
    if (tr | te) != lab:
        problems.append("train u test != all labelled pixels")
    trc = np.bincount(gt[train[:, 0], train[:, 1]], minlength=K + 1)[1:].tolist()
    tec = np.bincount(gt[test[:, 0], test[:, 1]], minlength=K + 1)[1:].tolist()
    if trc != list(dcfg["expected_train_counts"]):
        problems.append(f"train counts {trc} != {dcfg['expected_train_counts']}")
    if tec != list(dcfg["expected_test_counts"]):
        problems.append(f"test counts {tec} != {dcfg['expected_test_counts']}")
    if problems:
        raise TrentoSplitError("; ".join(problems))


def load_or_recover(cfg, log=print):
    """Return (train_coords, test_coords, provenance), using the verified cache when its inputs are unchanged."""
    p = cfg["dataset"]["paths"]
    path = resolve_repo_path(p["split_cache"])
    if os.path.isfile(path):
        z = np.load(path, allow_pickle=False)
        prov = json.loads(str(z["provenance"]))
        fresh = (prov.get("version") == CACHE_VERSION and prov.get("radar_channel") == int(p["radar_channel"])
                 and prov.get("scene_sha256") == {k: sha256_file(v) for k, v in _scene_files(p).items()}
                 and prov.get("mft_size") == {k: os.path.getsize(v) for k, v in _mft_files(p).items()})
        if fresh:
            gt = sio.loadmat(p["labels"])[p["labels_key"]].astype(np.int64)
            verify(z["train"], z["test"], gt, cfg["dataset"])
            prov["cache"] = "loaded"
            return z["train"], z["test"], prov
        log("[trento_split] cache inputs changed -> recovering again")
    log("[trento_split] recovering fixed-split coordinates from MFT patch files (one-off, may take minutes)")
    train, test, prov = recover(cfg, log=log)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez(path, train=train, test=test, provenance=np.array(json.dumps(prov)))
    prov["cache"] = "created"
    return train, test, prov
