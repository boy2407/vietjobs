"""T24 — mục tiêu mềm theo nhóm và loss chống nhiễu nhãn."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from vietjobs.dl import extra as XF


def _df():
    return pd.DataFrame({"job_title": ["a", "a", "a", "b"], "description": ["d"] * 4,
                         "requirements_text": ["r"] * 4})


def test_soft_targets_are_group_label_shares():
    soft = XF.group_soft_targets(_df(), np.array([0, 0, 1, 2]), 3)
    assert np.allclose(soft[:3], [2 / 3, 1 / 3, 0])
    assert np.allclose(soft[3], [0, 0, 1])          # tin đứng một mình giữ one-hot
    assert np.allclose(soft.sum(1), 1)


def test_noisy_losses_match_their_definitions():
    torch = pytest.importorskip("torch")
    from vietjobs.dl.train_dl import NoisyLabelLoss
    logits = torch.tensor([[2.0, 0.0, -1.0], [0.0, 1.0, 0.0]])
    y = torch.tensor([0, 2])
    p = torch.softmax(logits, 1)
    ce = torch.nn.functional.cross_entropy(logits, y)
    rce = (-4.0 * (1 - p[torch.arange(2), y])).neg().mean()
    assert torch.isclose(NoisyLabelLoss("sce", 3)(logits, y), 0.1 * ce + rce)
    gce = ((1 - p[torch.arange(2), y] ** 0.7) / 0.7).mean()
    assert torch.isclose(NoisyLabelLoss("gce", 3)(logits, y), gce)
    onehot = torch.nn.functional.one_hot(y, 3).float()   # mềm = cứng khi phân bố là one-hot
    assert torch.isclose(NoisyLabelLoss("sce", 3)(logits, onehot), NoisyLabelLoss("sce", 3)(logits, y))
