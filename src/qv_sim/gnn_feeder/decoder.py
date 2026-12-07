"""Deterministic gateway occupancy and atomic linear EPFD reservations."""
from time import perf_counter
import numpy as np
from qv_sim.feeder import feeder_rates

FRACTIONS = np.array([1., .5, .25])


def decode(frame, scores, order, rankings, seconds=10., passes=2, protection_limit=.95):
    start = perf_counter()
    n = len(scores)
    actions = np.full(n, 24, dtype=np.int64)
    used = np.zeros((int(frame["gateways"].max()) + 1, 8), dtype=bool)
    budget = np.zeros(90)

    def contribution(i, action):
        if action == 24:
            return np.zeros(90)
        return frame["epfd"][i, action // 3] * FRACTIONS[action % 3]

    def commit(i, action):
        nonlocal budget
        old = actions[i]
        gateway = frame["gateways"][i]
        budget = budget - contribution(i, old) + contribution(i, action)
        if old != 24:
            used[gateway, old // 3] = False
        if action != 24:
            used[gateway, action // 3] = True
        actions[i] = action

    def feasible(i, action):
        old = actions[i]
        if action == 24:
            return True
        gateway, channel = frame["gateways"][i], action // 3
        if used[gateway, channel] and (old == 24 or old // 3 != channel):
            return False
        return bool(np.all(budget - contribution(i, old) + contribution(i, action) <= protection_limit + 1e-12))

    for i in order:
        if perf_counter() - start >= seconds:
            return actions, True
        for action in rankings[i]:
            if feasible(i, int(action)):
                commit(i, int(action))
                break
    for _ in range(passes):
        for i in order:
            if perf_counter() - start >= seconds:
                return actions, True
            old = actions[i]
            for action in rankings[i]:
                action = int(action)
                if scores[i, action] > scores[i, old] + 1e-8 and feasible(i, action):
                    commit(i, action)
                    break
        for gateway in range(len(used)):
            members = np.flatnonzero((frame["gateways"] == gateway) & (actions != 24))
            for left in range(len(members)):
                for right in range(left + 1, len(members)):
                    if perf_counter() - start >= seconds:
                        return actions, True
                    i, j = members[left], members[right]
                    ai, aj = actions[i], actions[j]
                    ni, nj = (aj // 3) * 3 + ai % 3, (ai // 3) * 3 + aj % 3
                    if scores[i, ni] + scores[j, nj] <= scores[i, ai] + scores[j, aj] + 1e-8:
                        continue
                    proposed = budget - contribution(i, ai) - contribution(j, aj) + contribution(i, ni) + contribution(j, nj)
                    if np.all(proposed <= protection_limit + 1e-12):
                        # Both occupied colors remain reserved at the same gateway.
                        actions[i], actions[j], budget = ni, nj, proposed
    return actions, False


def cts_scores(frame, rate_model):
    """CTS channel preference with demand-aware power/protection scheduling."""
    signal = frame["signal"]
    demand = frame["demand"]
    utility = np.empty((len(demand), 25))
    for channel in range(8):
        for level, fraction in enumerate(FRACTIONS):
            rates, _, _ = feeder_rates(signal[:, channel] * fraction, 1e8, rate_model)
            served = np.minimum(demand, rates / 1e9)
            utility[:, channel * 3 + level] = served + .02 * fraction
            utility[:, channel * 3 + level] += .05 * (frame["teacher"] == channel)
    utility[:, 24] = -.2
    order = np.argsort(-(utility[:, :24].max(axis=1) - utility[:, 24]), kind="stable")
    ranking = np.argsort(-utility, axis=1, kind="stable")
    return utility, order, ranking
