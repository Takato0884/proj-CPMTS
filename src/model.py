"""The prediction model: an MLP on [stimulus embedding, one-hot rater]."""
import math

import torch
from torch import nn
from torch.nn import functional as F


class MLP(nn.Module):
    """`members` independent copies of a 3-layer MLP, trained side by side for the ensemble.

    Initialisation is that of nn.Linear. Input: (members, batch, in_dim).
    """

    def __init__(self, in_dim, hidden_dim, out_dim, dropout=0.0, members=1):
        super().__init__()
        self.dropout = dropout
        self.weights, self.biases = nn.ParameterList(), nn.ParameterList()
        for n_in, n_out in ((in_dim, hidden_dim), (hidden_dim, hidden_dim), (hidden_dim, out_dim)):
            bound = 1 / math.sqrt(n_in)
            self.weights.append(nn.Parameter(torch.empty(members, n_in, n_out).uniform_(-bound, bound)))
            self.biases.append(nn.Parameter(torch.empty(members, 1, n_out).uniform_(-bound, bound)))

    def forward(self, x, sample_dropout=False):
        """sample_dropout keeps dropout on outside training (Monte Carlo dropout)."""
        for i, (weight, bias) in enumerate(zip(self.weights, self.biases)):
            x = torch.baddbmm(bias, x, weight)
            if i < 2:
                x = F.dropout(F.relu(x), self.dropout, training=self.training or sample_dropout)
        return x


def cpm_loss(prob, target):
    """Squared gap between Cross-CP and Pred-CP (Eq. 3), one value per member."""
    pred_cp = (prob * prob).sum(-1).mean(-1)
    cross_cp = prob.gather(-1, target.unsqueeze(-1)).squeeze(-1).mean(-1)
    return (cross_cp - pred_cp) ** 2
