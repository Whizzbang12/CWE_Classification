"""Class-weighted cross-entropy (the loss of the study) and focal loss (the loss of the MoEVD router)."""

import numpy as np
import torch
from sklearn.utils.class_weight import compute_class_weight


def balanced_weights(label_ids, num_classes):
    return torch.tensor(compute_class_weight("balanced", classes=np.arange(num_classes), y=np.asarray(label_ids)), dtype=torch.float32)


def inverse_frequency_alpha(label_ids, num_classes):
    """MoEVD: alpha = 1 / (share of the class), normalized to sum 1. Here the values follow the class index."""
    counts = np.bincount(np.asarray(label_ids), minlength=num_classes).astype(float)
    inverse = np.where(counts > 0, len(label_ids) / np.maximum(counts, 1), 0.0)
    return torch.tensor(inverse / inverse.sum(), dtype=torch.float32)


class WeightedCrossEntropy:
    def __init__(self, weights):
        self.weights = weights

    def __call__(self, logits, labels):
        return torch.nn.functional.cross_entropy(logits, labels, weight=self.weights.to(logits.device, logits.dtype))


class FocalLoss:
    """Multi-class focal loss, summed over the batch as in the MoEVD router script."""

    def __init__(self, alpha, gamma=1.0):
        self.alpha, self.gamma = alpha, gamma

    def __call__(self, logits, labels):
        log_probability = torch.log_softmax(logits.float(), dim=1).gather(1, labels[:, None]).squeeze(1)
        alpha = self.alpha.to(logits.device)[labels]
        return (-alpha * (1 - log_probability.exp()) ** self.gamma * log_probability).sum()
