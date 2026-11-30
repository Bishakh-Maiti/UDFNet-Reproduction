"""Classification head (paper Fig. 1 "Classifier"), ported verbatim from the released code.

A single head is shared by both modalities in the released model (the paper's Fig. 1 draws one box per branch; the
parameter count in Table 9 confirms sharing). ``self.dropout`` is constructed but never used in ``forward`` -- kept
for fidelity (it has no parameters or buffers).
"""
import torch.nn as nn
import torch.nn.functional as F


class Classifier(nn.Module):
    def __init__(self, hidden_size, num_classes):
        super(Classifier, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc1 = nn.Linear(hidden_size * 2, hidden_size)
        self.fc2 = nn.Linear(hidden_size, num_classes)
        self.dropout = nn.Dropout()

    def forward(self, x):
        x = self.avg_pool(x)
        x = x.view(x.size(0), -1)
        out = self.fc2(F.relu(self.fc1(x)))
        return out
