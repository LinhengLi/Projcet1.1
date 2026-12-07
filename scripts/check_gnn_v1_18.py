"""Run on the target device to check reservations and GNN gradients."""
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from qv_sim.gnn_feeder.decoder import decode
from qv_sim.gnn_feeder.model import FeederGNN, policy_orders
import torch


def main():
    frame = dict(gateways=np.array([0, 0, 1, 1]), epfd=np.full((4, 8, 90), .4))
    scores = np.tile(np.arange(25, 0, -1, dtype=float), (4, 1))
    order = np.arange(4)
    rankings = np.argsort(-scores, axis=1, kind="stable")
    actions, timed_out = decode(frame, scores, order, rankings, seconds=60)
    assert not timed_out
    active = actions != 24
    fractions = np.array([1., .5, .25])
    budget = np.zeros(90)
    for i in np.flatnonzero(active):
        budget += frame["epfd"][i, actions[i] // 3] * fractions[actions[i] % 3]
    assert np.all(budget <= .95 + 1e-12)
    for gateway in [0, 1]:
        channels = actions[active & (frame["gateways"] == gateway)] // 3
        assert len(channels) == len(set(channels))
    off, expired = decode(frame, scores, order, rankings, seconds=0)
    assert expired and np.all(off == 24)
    model = FeederGNN()
    node = torch.randn(4, 45)
    edges = torch.tensor([[0, 1, 2, 3], [1, 0, 3, 2]])
    features = torch.randn(4, 4)
    logits = model(node, edges, features)
    assert logits.shape == (4, 25) and torch.isfinite(logits).all()
    _, permutation, log_probability = policy_orders(logits, sample=True)
    assert all(sorted(row) == list(range(25)) for row in permutation.tolist())
    (-log_probability / 4).backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    print("Synthetic resource budget, deadline, tensor shapes and gradients passed.")


if __name__ == "__main__":
    main()
