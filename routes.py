"""Направленная сеть дорог. Затраты хранятся целыми числами."""
import itertools
import random
import math
import numpy as np
from experiment import ROOT, save_json


def generate(seed=26226):
    rng = random.Random(seed)
    nodes = [(0,0), (2,1), (3,5), (-1,4), (-3,2), (-4,-1), (-1,-3), (3,-2)]
    roads = []
    for i, a in enumerate(nodes):
        row = []
        for j, b in enumerate(nodes):
            if i == j:
                row.append([0, 0, 0])
                continue
            kind = rng.randrange(3)  # местная улица, скоростная дорога, спокойная дорога
            km = math.dist(a, b)*(1, 1.35, 1.16)[kind]*rng.uniform(1, 1.15)
            speed = (17, 67, 30)[kind]
            minutes = 60*km/speed + (3, .5, 1.5)[kind]*rng.uniform(.8, 1.3)
            liters = km*(.13, .14, .062)[kind]*rng.uniform(.9, 1.1)
            row.append([round(10*km), round(10*minutes), round(1000*liters)])
        roads.append(row)
    return dict(seed=seed, nodes=nodes, units=["0.1 km", "0.1 min", "ml"], roads=roads)


def costs(pop, roads):
    circuit = np.pad(np.asarray(pop), ((0,0), (1,1)))
    return roads[circuit[:, :-1], circuit[:, 1:]].sum(axis=1)


def archive_indices(cost):
    # Лексикографическая сортировка: доминировать точку может только предшественник.
    order = np.lexsort((cost[:, 2], cost[:, 1], cost[:, 0]))
    keep, skyline = [], []
    for i in order:
        _, t, f = cost[i]
        if any(s <= t and v <= f for s, v in skyline):
            continue
        keep.append(i)
        skyline = [(s,v) for s,v in skyline if not (t <= s and f <= v)]
        skyline.append((t, f))
    return np.array(keep, dtype=int)


def exact(roads):
    tours = np.array(list(itertools.permutations(range(1, len(roads)))))
    values = costs(tours, roads)
    idx = archive_indices(values)
    return tours[idx], values[idx]


if __name__ == "__main__":
    save_json(ROOT / "roads.json", generate())
