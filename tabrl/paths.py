"""Loss paths: how the teacher's Q_T reaches the student. loss(q_all, qT, m) -> per-batch loss, weighted by
weight * g in the student; m = rows whose teacher outputs exist.

    margin : DQfD large-margin loss on the teacher's greedy action (Hester et al. 2018); only the ranking passes
    mse    : mean_a (Q(s, a) - Q_T(s, a))^2; the teacher's values pass
"""
import torch.nn.functional as F


def masked_mean(x, m):
    return (x * m).sum() / m.sum().clamp(min=1.0)


class Margin:
    def __init__(self, weight=1.0, margin=0.8):
        self.weight, self.margin = weight, margin

    def loss(self, q_all, qT, m):
        a_t = qT.argmax(1)
        bonus = self.margin * (1 - F.one_hot(a_t, q_all.shape[1]).to(q_all.dtype))
        return masked_mean((q_all + bonus).max(1).values - q_all.gather(1, a_t[:, None])[:, 0], m)


class MSE:
    def __init__(self, weight=0.1):
        self.weight = weight

    def loss(self, q_all, qT, m):
        return masked_mean(((q_all - qT) ** 2).mean(1), m)


PATHS = {"margin": Margin, "mse": MSE}
