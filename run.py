from functools import lru_cache
import numpy as np
import matplotlib.pyplot as plt
from experiment import ROOT, read_json, run_series, save_csv
from routes import costs, archive_indices, exact

ROADS = np.array(read_json(ROOT / "roads.json")["roads"])
N = len(ROADS)-1
SCALE = (N+1)*ROADS.max(axis=(0,1))


def rank_and_crowding(v):
    dom = ((v[:, None] <= v[None, :]).all(2) & (v[:, None] < v[None, :]).any(2))
    remaining = dom.sum(0)
    ranks = np.full(len(v), -1)
    distance = np.zeros(len(v))
    level = 0
    front = np.flatnonzero(remaining == 0)
    while len(front):
        ranks[front] = level
        for axis in range(3):
            order = front[np.argsort(v[front, axis], kind="stable")]
            vals = v[order, axis]
            span = vals[-1]-vals[0]
            if span:
                distance[order[[0,-1]]] = np.inf
                distance[order[1:-1]] += (vals[2:]-vals[:-2])/span
        remaining -= dom[front].sum(axis=0)
        front = np.flatnonzero((remaining == 0) & (ranks < 0))
        level += 1
    return ranks, distance


def varied(pop, preference, rng, c):
    size = len(pop)
    # preference хранит порядковый номер места: 0 — лучший кандидат.
    pair = rng.integers(size, size=(2, size, 2))
    win = np.take_along_axis(pair, preference[pair].argmin(2)[..., None], 2)
    a, b = pop[win[..., 0]]
    kids = a.copy()
    for i in range(size):
        if rng.random() < c["crossover"]:
            lo, hi = sorted(rng.choice(N+1, 2, replace=False))
            fixed = set(a[i, lo:hi])
            cyclic = np.roll(b[i], -hi)
            fill = [x for x in cyclic if x not in fixed]
            slots = list(range(hi, N)) + list(range(lo))
            kids[i, slots] = fill
        if rng.random() < c["mutation"]:
            lo, hi = sorted(rng.choice(N, 2, replace=False))
            kids[i, lo:hi+1] = kids[i, lo:hi+1][::-1]
    return kids


def preference(v, weight, rng):
    tie = rng.random(len(v))
    if weight is None:
        rank, crowd = rank_and_crowding(v)
        return np.lexsort((tie, -crowd, rank))
    return np.lexsort((tie, (v/SCALE) @ weight))


def update_archive(ap, av, pop, v):
    pp, vv = np.vstack([ap, pop]), np.vstack([av, v])
    idx = archive_indices(vv)
    return pp[idx], vv[idx]


def igd(front, reference):
    scaled = (reference[:, None] - front[None, :]) / np.maximum(1, np.ptp(reference, axis=0))
    return float(np.sqrt((scaled**2).sum(2)).min(axis=1).mean())


def simulate(method, rng, c):
    # Полный перебор требуется только для отчётной метрики; в селекции он не участвует.
    ref = reference()
    weights = [None] if method == "nsga" else np.asarray(c["weights"])
    size = c["population"]
    initial = np.array([rng.permutation(np.arange(1, N+1)) for _ in range(size)])
    vv = costs(initial, ROADS)
    pools = list(zip(np.split(initial, len(weights)), np.split(vv, len(weights)), weights))
    idx = archive_indices(vv)
    ap, av = initial[idx], vv[idx]
    trace = []
    for gen in range(c["generations"]+1):
        trace.append(dict(generation=gen, evaluations=size*(gen+1), score=igd(av, ref)))
        if gen == c["generations"]:
            break
        nxt = []
        for pop, v, w in pools:
            order = preference(v, w, rng)
            kids = varied(pop, np.argsort(order), rng, c)
            kv = costs(kids, ROADS)
            ap, av = update_archive(ap, av, kids, kv)
            pp, vv = np.vstack([pop, kids]), np.vstack([v, kv])
            take = preference(vv, w, rng)[:len(pop)]
            nxt.append((pp[take], vv[take], w))
        pools = nxt
    covered = len(set(map(tuple,av)) & set(map(tuple,ref))) / len(ref)
    return (dict(score=trace[-1]["score"], evaluations=trace[-1]["evaluations"],
                 front_size=len(av), coverage=covered), trace,
            dict(routes=ap.tolist(), objectives=av.tolist()))


@lru_cache(maxsize=1)
def reference():
    return exact(ROADS)[1]


def figures(out, rows, history, specimens, cfg):
    scale = np.array([10, 10, 1000])
    labels = ["Расстояние, км", "Время, мин", "Топливо, л"]
    ref = reference()/scale
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), constrained_layout=True)
    colors = {"nsga": "#187457", "weighted": "#bb4a29"}
    for ax, (i,j) in zip(axes, ((0,1),(0,2),(1,2))):
        ax.scatter(ref[:,i], ref[:,j], facecolors="none", edgecolors="#6c7077", s=72,
                   label="Точный фронт")
        ax.set(xlabel=labels[i], ylabel=labels[j])
        ax.grid(alpha=.22)
    reps = []
    for method in dict.fromkeys(r["method"] for r in rows):
        group = [r for r in rows if r["method"] == method]
        midpoint = np.median([r["score"] for r in group])
        m = min(group, key=lambda r: (abs(r["score"]-midpoint), r["seed"]))
        sol = next(s for s in specimens if (s["method"],s["seed"]) == (method,m["seed"]))
        obj = np.array(sol["objectives"])/scale
        for ax, (i,j) in zip(axes, ((0,1),(0,2),(1,2))):
            ax.scatter(obj[:,i], obj[:,j], color=colors[method], alpha=.7, s=22,
                       marker="+" if method=="nsga" else "x", label=cfg["methods"][method])
        for route, v in zip(sol["routes"], obj):
            reps.append(dict(method=method, seed=m["seed"], route="-".join(map(str,[0,*route,0])),
                             km=v[0], minutes=v[1], liters=v[2]))
    axes[0].legend(fontsize=8)
    fig.savefig(out / "front.png", dpi=150)
    plt.close(fig)
    save_csv(out / "representative_fronts.csv", reps)


if __name__ == "__main__":
    run_series(simulate, figures)
