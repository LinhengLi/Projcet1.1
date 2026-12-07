"""Fixed-association CTS experiment for V1.12 (Liu et al., arXiv:2505.12429v1 IV-B)."""
import argparse
from collections import defaultdict, deque
from pathlib import Path

import numpy as np

from run_feeder_v1_12_joint import run


def conflict_graph(power, noise, threshold_db, groups):
    """Use the first power at which the weak-to-strong sum exceeds the limit."""
    budget = noise * 10**(threshold_db/10)
    directed = np.zeros_like(power, dtype=bool)
    for receiver, row in enumerate(power):
        interferers = np.delete(row, receiver)
        positive = np.sort(interferers[interferers > 0])
        boundary = np.searchsorted(np.cumsum(positive), budget, side='right')
        if boundary < len(positive):
            directed[receiver] = row >= positive[boundary]
    graph = directed | directed.T
    for group in groups:
        graph[np.ix_(group, group)] = True
    np.fill_diagonal(graph, False)
    return graph


def tabu_search(initial, groups, group_index, neighbors, rng, iterations, samples, tabu_length):
    current = initial.copy()
    tabu = deque([current.tobytes()], maxlen=tabu_length)
    for iteration in range(iterations):
        conflicts = [v for v, adj in enumerate(neighbors) if np.any(current[adj] == current[v])]
        if not conflicts:
            return current, iteration, 'zero_graph_conflicts'
        best = None
        best_delta = np.inf
        for _ in range(samples):
            x = int(rng.choice(conflicts))
            group = groups[group_index[x]]
            y = int(rng.choice(group[group != x]))
            proposed = current.copy()
            proposed[x], proposed[y] = current[y], current[x]
            if proposed.tobytes() in tabu:
                continue
            delta = 0
            for v in (x, y):
                adj = neighbors[v]
                delta += (np.count_nonzero(proposed[adj] == proposed[v])
                          - np.count_nonzero(current[adj] == current[v]))
            # The swapped pair has different colors before and after the move.
            if delta < best_delta:
                best, best_delta = proposed, delta
        if best is None:
            return current, iteration, 'all_sampled_moves_tabu'
        current = best
        tabu.append(current.tobytes())
    return current, iterations, 'iteration_limit'


def cts(power, noise, threshold_db, baseline, evaluate, *, seed):
    colors = 8
    initials, candidates, iterations, samples, tabu_length = 64, 8, 180, 24, 12
    rng = np.random.default_rng(seed)
    stations = defaultdict(list)
    for i, link in enumerate(baseline):
        stations[link['gateway_id']].append(i)
    real_groups = [np.array(group) for group in stations.values()]
    graph = conflict_graph(power, noise, threshold_db, real_groups)
    n = len(baseline)
    groups = []
    next_virtual = n
    for group in real_groups:
        vacancies = colors - len(group)
        groups.append(np.r_[group, np.arange(next_virtual, next_virtual+vacancies)])
        next_virtual += vacancies
    group_index = np.empty(next_virtual, dtype=int)
    for i, group in enumerate(groups):
        group_index[group] = i
    neighbors = [np.flatnonzero(row) for row in graph]
    neighbors.extend(np.empty(0, dtype=int) for _ in range(next_virtual-n))
    left, right = np.nonzero(np.triu(graph, k=1))

    def count_conflicts(assignment):
        return int(np.count_nonzero(assignment[left] == assignment[right]))

    population = []
    for _ in range(initials):
        assignment = np.empty(next_virtual, dtype=np.int8)
        for group in groups:
            assignment[group] = rng.permutation(colors)
        population.append((count_conflicts(assignment), assignment))
    population.sort(key=lambda item: item[0])

    outcomes = []
    for initial_conflicts, initial in population[:candidates]:
        assignment, moves, termination = tabu_search(
            initial, groups, group_index, neighbors, rng, iterations, samples, tabu_length,
        )
        for group in groups:
            if len(np.unique(assignment[group])) != colors:
                raise ValueError('Station colors must remain mutually exclusive')
        evaluation = evaluate(assignment[:n])
        metrics = evaluation[1]
        outcomes.append((assignment[:n], evaluation, dict(
            initial_graph_conflicts=initial_conflicts,
            final_graph_conflicts=count_conflicts(assignment),
            iterations=moves, termination=termination,
            failed_links=metrics['ngso']['all']['failed_links'],
            peak_hard_cap_ratio=metrics['peak_hard_cap_ratio'],
        )))
    winner = min(range(len(outcomes)), key=lambda i: outcomes[i][2]['failed_links'])
    assignment, evaluation, _ = outcomes[winner]
    diagnostics = dict(
        seed=seed, channel_count=colors, graph_frequency_hz=18.2e9, weak_cutoff_w=0,
        graph_edges=len(left), virtual_vertices=next_virtual-n,
        baseline_graph_conflicts=count_conflicts(np.array([x['channel'] for x in baseline])),
        initial_count=initials, candidate_count=candidates, iteration_limit=iterations,
        neighbors_per_iteration=samples, tabu_length=tabu_length,
        winner_index=winner, candidates=[outcome[2] for outcome in outcomes],
    )
    return assignment, evaluation, diagnostics


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--seed', type=int, default=20261202)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Output directory already exists')
    run(args.output, 0, 0, lambda *inputs: cts(*inputs, seed=args.seed))
