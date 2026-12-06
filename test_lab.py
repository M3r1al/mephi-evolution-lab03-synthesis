import unittest
import numpy as np
from experiment import ROOT, read_json
from routes import archive_indices, costs, generate
from run import ROADS, N, rank_and_crowding, reference, simulate, varied


class RouteTests(unittest.TestCase):
    def test_dominance_with_ties(self):
        p = np.array([[1,4,2],[4,1,1],[2,5,3],[3,6,4],[1,4,2],[2,2,2]])
        rank, crowd = rank_and_crowding(p)
        np.testing.assert_array_equal(rank, [0,0,1,2,0,0])
        idx = archive_indices(p)
        self.assertEqual(set(map(tuple,p[idx])), set(map(tuple,p[rank==0])))
        self.assertEqual(len(idx), 3)
        self.assertFalse(np.isnan(crowd).any())

    def test_permutation_and_cost(self):
        self.assertEqual(generate()["roads"], ROADS.tolist())
        rng = np.random.default_rng(19)
        pop = np.array([rng.permutation(np.arange(1,N+1)) for _ in range(60)])
        kids = varied(pop, np.arange(len(pop)), rng, dict(crossover=1., mutation=1.))
        for route, v in zip(kids, costs(kids, ROADS)):
            self.assertEqual(sorted(route), list(range(1,N+1)))
            full = [0,*route,0]
            np.testing.assert_array_equal(v, sum(ROADS[i,j] for i,j in zip(full,full[1:])))

    def test_budget_and_reference(self):
        cfg = dict(read_json(ROOT/"config.json"), generations=2)
        for method in cfg["methods"]:
            r, _, s = simulate(method, np.random.default_rng(17), cfg)
            self.assertEqual(r["evaluations"], 3*cfg["population"])
            np.testing.assert_array_equal(costs(s["routes"], ROADS), s["objectives"])
        self.assertGreaterEqual(len(reference()),3)
