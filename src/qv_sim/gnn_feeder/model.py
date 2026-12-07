"""Two message-passing layers with one small action head."""
import numpy as np
import torch
from torch import nn


def features(frame, previous, age_slots=1):
    n = len(frame["ids"])
    actions = np.full(n, 24, dtype=np.int64)
    interference = np.zeros(n, dtype=np.float32)
    ages = np.full(n, 1., dtype=np.float32)
    for i, sid in enumerate(frame["ids"]):
        if sid in previous:
            actions[i], interference[i] = previous[sid]
            ages[i] = min(1., age_slots / 10)
    node = np.column_stack([frame["base"], np.eye(25, dtype=np.float32)[actions],
                            np.log10(np.maximum(interference, 1e-12)).clip(-12, 8) / 12, ages])
    source = frame["edges"][0]
    power = np.zeros(n, dtype=np.float32)
    active = actions != 24
    power[active] = np.array([1., .5, .25])[actions[active] % 3]
    edge = np.column_stack([frame["edge_base"], power[source], ages[source]])
    return node.astype(np.float32), edge.astype(np.float32)


class FeederGNN(nn.Module):
    def __init__(self, node_features=45, hidden=32):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(node_features, hidden), nn.ReLU())
        self.messages = nn.ModuleList([
            nn.Sequential(nn.Linear(2 * hidden + 4, hidden), nn.ReLU(), nn.Linear(hidden, hidden))
            for _ in range(2)])
        self.updates = nn.ModuleList([
            nn.Sequential(nn.Linear(2 * hidden, hidden), nn.ReLU(), nn.LayerNorm(hidden))
            for _ in range(2)])
        self.head = nn.Linear(hidden, 25)

    def forward(self, node, edges, edge_features):
        state = self.encoder(node)
        source, target = edges
        for message, update in zip(self.messages, self.updates):
            aggregate = torch.zeros_like(state)
            # Chunking keeps edge activations small on a 4 GB GPU.
            for start in range(0, source.numel(), 8192):
                sl = slice(start, start + 8192)
                value = message(torch.cat([state[source[sl]], state[target[sl]], edge_features[sl]], dim=1))
                aggregate.index_add_(0, target[sl], value)
            counts = torch.bincount(target, minlength=len(state)).clamp_min(1).to(state.dtype).unsqueeze(1)
            state = update(torch.cat([state, aggregate / counts], dim=1))
        return self.head(state)


def tensors(frame, previous, device, age_slots=1):
    node, edge = features(frame, previous, age_slots)
    return (torch.as_tensor(node, device=device),
            torch.as_tensor(frame["edges"], dtype=torch.long, device=device),
            torch.as_tensor(edge, device=device))


def policy_orders(logits, sample):
    """Plackett-Luce permutations using Gumbel ranking and exact log probabilities."""
    priority = logits[:, :24].max(dim=1).values - logits[:, 24]
    zero = logits.sum() * 0
    if not sample:
        order = torch.argsort(priority, descending=True, stable=True)
        candidates = torch.argsort(logits, dim=1, descending=True, stable=True)
        return order.cpu().numpy(), candidates.cpu().numpy(), zero
    def permutation(scores):
        uniform = torch.rand_like(scores).clamp(1e-7, 1 - 1e-7)
        ranking = torch.argsort(scores - torch.log(-torch.log(uniform)), dim=-1, descending=True)
        ordered = scores.gather(-1, ranking)
        denominator = torch.logcumsumexp(ordered.flip(-1), dim=-1).flip(-1)
        return ranking, (ordered - denominator).sum()
    order, log_priority = permutation(priority)
    candidates, log_actions = permutation(logits)
    # One contextual graph decision includes both sampled permutations.
    return order.detach().cpu().numpy(), candidates.detach().cpu().numpy(), log_priority + log_actions
