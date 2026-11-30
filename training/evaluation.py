"""Inference and metrics on evaluation sets (port of ``main_test.mainqmf`` prediction semantics).

* model in eval mode (BatchNorm running statistics), batches of ``eval.batch_size`` (200, as released), in the
  dataset's fixed row-major pixel order (no shuffling, no RNG);
* prediction = argmax of the FUSED logits + 1 (labels 1..K), as released; HSI-only and radar-only argmax are stored
  as well for analysis;
* run under ``torch.no_grad()`` -- the released mainqmf did not, which only changes memory use, not outputs;
* coverage is asserted: one prediction per evaluation pixel, unique coordinates.
"""
import numpy as np
import torch
from torch.utils.data import DataLoader

from utils.metrics import classification_metrics


def predict(model, dataset, batch_size, device):
    loader = DataLoader(dataset, batch_size=int(batch_size), shuffle=False, num_workers=0)
    model.eval()
    fused, hsi_p, sar_p, labels = [], [], [], []
    with torch.no_grad():
        for batch in loader:
            out = model(batch["HSI"].to(device), batch["SAR"].to(device))
            fused.append(out[0].argmax(dim=1).cpu().numpy() + 1)
            hsi_p.append(out[1].argmax(dim=1).cpu().numpy() + 1)
            sar_p.append(out[2].argmax(dim=1).cpu().numpy() + 1)
            labels.append(batch["labels"].numpy())
    coords = np.asarray(dataset.source_pixels(), dtype=np.int64)
    res = {"coords": coords, "y_true": np.concatenate(labels).astype(np.int64),
           "y_pred": np.concatenate(fused).astype(np.int64), "y_pred_hsi": np.concatenate(hsi_p).astype(np.int64),
           "y_pred_radar": np.concatenate(sar_p).astype(np.int64)}
    n = len(dataset)
    if not (len(res["y_pred"]) == len(res["y_true"]) == len(coords) == n):
        raise RuntimeError("evaluation coverage mismatch")
    if len(np.unique(coords[:, 0] * 100000 + coords[:, 1])) != n:
        raise RuntimeError("evaluation set contains duplicate pixels")
    return res


def evaluate(model, dataset, batch_size, device, num_classes):
    pred = predict(model, dataset, batch_size, device)
    m = classification_metrics(pred["y_true"], pred["y_pred"], num_classes)
    m["hsi_only"] = classification_metrics(pred["y_true"], pred["y_pred_hsi"], num_classes)
    m["radar_only"] = classification_metrics(pred["y_true"], pred["y_pred_radar"], num_classes)
    return pred, m


def save_predictions(path, pred):
    np.savez_compressed(path, **pred)
