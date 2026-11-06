"""The connectome brain. Unit tests run on a TINY HAND-MADE connectome (eight
invented neurons in the real files' schemas); the checks against the real
FlyWire substrate are skipped until tools/connectome.py has built it."""
import os
import random
import tempfile
import unittest
from unittest import mock

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REAL_SUB = os.path.join(ROOT, 'data', 'connectome', 'substrate')

# id: (super_class, cell_class, top_nt)
NEURONS = {
    11: ('sensory', 'visual', 'acetylcholine'),
    12: ('sensory', 'olfactory', 'acetylcholine'),
    13: ('sensory', 'mechanosensory', 'acetylcholine'),
    14: ('central', '', 'acetylcholine'),
    15: ('central', '', 'gaba'),
    16: ('descending', '', 'acetylcholine'),
    17: ('motor', '', 'glutamate'),
    18: ('endocrine', '', ''),
}
# pre, post, neuropil, syn_count: visual -> central -> descending; a GABA
# neuron also onto the descending one; olfactory -> motor directly
EDGES = [(11, 14, 'A', 4), (14, 16, 'A', 3), (14, 16, 'B', 3), (15, 16, 'A', 2), (12, 17, 'A', 5),
         (13, 15, 'A', 1)]


def make_tiny(d):
    import pyarrow as pa
    import pyarrow.feather as feather
    from fishbowl.connectome import annotations, graph, substrate
    from fishbowl.connectome.provenance import ANNOTATIONS
    raw, proc, sub = (os.path.join(d, x) for x in ('raw', 'proc', 'sub'))
    os.makedirs(raw)
    t = pa.table({'pre_pt_root_id': pa.array([e[0] for e in EDGES], pa.int64()),
                  'post_pt_root_id': pa.array([e[1] for e in EDGES], pa.int64()),
                  'neuropil': pa.array([e[2] for e in EDGES], pa.string()),
                  'syn_count': pa.array([e[3] for e in EDGES], pa.int64()),
                  **{c: pa.array([0.5] * len(EDGES), pa.float64()) for c in
                     ('gaba_avg', 'ach_avg', 'glut_avg', 'oct_avg', 'ser_avg', 'da_avg')}})
    feather.write_feather(t, os.path.join(raw, 'conn.feather'), chunksize=3)
    np.save(os.path.join(raw, 'ids.npy'), np.array(sorted(NEURONS), np.uint64))
    cols = annotations.KEEP
    with open(os.path.join(raw, ANNOTATIONS['name']), 'w') as f:
        f.write('\t'.join(cols) + '\n')
        for rid, (sc, cc, nt) in NEURONS.items():
            row = {'root_id': str(rid), 'super_class': sc, 'cell_class': cc, 'top_nt': nt}
            f.write('\t'.join(row.get(c, '') for c in cols) + '\n')
    graph.build(os.path.join(raw, 'conn.feather'), os.path.join(raw, 'ids.npy'), proc, log=lambda *a: None)
    substrate.build(proc, raw, sub, log=lambda *a: None)
    return sub


class TinyConnectomeBrain(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.dir = make_tiny(cls.tmp.name)
        cls.env = mock.patch.dict(os.environ, {'CAMBRIAN_CONNECTOME_DIR': cls.dir})
        cls.env.start()
        from fishbowl.connectome import substrate
        cls.sub = substrate.load(cls.dir)

    @classmethod
    def tearDownClass(cls):
        cls.env.stop()
        cls.tmp.cleanup()

    def idx(self, rid):
        return self.sub.index_of(rid)

    def w(self, pre, post):
        return float(self.sub.W[self.idx(post), self.idx(pre)])

    def test_signs_and_normalization(self):
        self.assertAlmostEqual(self.w(14, 16), 6 / 8)       # ACh: +, 6 of 16's 8 input synapses
        self.assertAlmostEqual(self.w(15, 16), -2 / 8)      # GABA: -
        self.assertAlmostEqual(self.w(12, 17), 1.0)         # ACh onto a motor neuron
        self.assertEqual(self.w(16, 14), 0.0)               # direction kept
        self.assertEqual(self.sub.meta['inhibitory_edges'], 1)

    def test_pools(self):
        names = {k: sorted(int(self.sub.root_ids[i]) for i in v) for k, v in self.sub.pools.items()}
        self.assertEqual(names, {'visual': [11], 'olfactory': [12], 'mechanosensory': [13],
                                 'internal': [14, 15, 18], 'readout': [16, 17]})

    def brain(self, **kw):
        from fishbowl.connectome_brain import ConnectomeBrain
        b = ConnectomeBrain.random(random.Random(1))
        for k, v in kw.items():
            setattr(b, k, v)
        return b

    def test_founder_ports_are_of_their_kind(self):
        from fishbowl.connectome_brain import SENSE_POOL
        b = self.brain()
        self.assertEqual(b.port_sense.size, 81)
        for s, n in zip(b.port_sense, b.port_neuron):
            self.assertIn(n, self.sub.pools[SENSE_POOL[int(s)]])
        self.assertEqual(b.weights_ho.shape, (6, 2))
        self.assertEqual(b.energy_factor(), 1.0)

    def test_input_travels_real_paths_only(self):
        b = self.brain(gain=1.0, decay=0.5)
        b.port_sense = np.array([0], np.int16)              # light ...
        b.port_neuron = np.array([self.idx(11)], np.int32)  # ... into the photoreceptor
        b.port_weight = np.array([1.0])
        base = np.zeros(81); base[0] = 1.0
        b.steps = 1
        b.reset_hidden(); b._think(base)
        self.assertEqual(float(b.x[self.idx(14)]), 0.0)      # one hop needs a step
        self.assertTrue(np.all(b.hidden == 0.0))
        b.steps = 3
        b.reset_hidden(); b._think(base)
        self.assertGreater(float(b.x[self.idx(14)]), 0.0)    # visual -> central
        self.assertGreater(float(b.x[self.idx(16)]), 0.0)    # -> descending
        self.assertEqual(float(b.x[self.idx(17)]), 0.0)      # the motor neuron has no path from light
        self.assertEqual(float(b.x[self.idx(15)]), 0.0)

    def test_round_trip_and_clone(self):
        from fishbowl.connectome_brain import ConnectomeBrain
        b = self.brain()
        base = np.linspace(-1, 1, 81)
        d = b.to_dict()
        c = ConnectomeBrain.from_dict(d)
        self.assertTrue(np.allclose(b.clone()._think(base), c._think(base)))
        self.assertEqual(d['ports'][0][1] in NEURONS, True)  # saved as root ids
        k = b.clone(); k.weights_ho[0, 0] += 1.0
        self.assertNotEqual(k.weights_ho[0, 0], b.weights_ho[0, 0])

    def test_evolution_keeps_ports_in_their_pools(self):
        from fishbowl.connectome_brain import SENSE_POOL
        b, rng = self.brain(), random.Random(7)
        for _ in range(300):
            b.mutate(rng)
            if rng.random() < 0.1:
                b.grow_unit(rng)
            if rng.random() < 0.05:
                b.shrink_unit(rng)
        for s, n in zip(b.port_sense, b.port_neuron):
            self.assertIn(n, self.sub.pools[SENSE_POOL[int(s)]])
        self.assertTrue(1 <= b.steps <= 8 and 0.0 <= b.decay <= 0.99)
        self.assertFalse(b.duplicate_layer(rng) or b.grow_channel(rng))

    def test_genome_founds_and_saves_a_connectome_brain(self):
        from fishbowl import genome as G
        with mock.patch.dict(os.environ, {'CAMBRIAN_BRAIN': 'connectome'}):
            g = G.random_genome(random.Random(3))
        self.assertEqual(g.brain.kind, 'connectome')
        g2 = G.Genome.from_dict(g.to_dict())
        self.assertEqual(g2.brain.kind, 'connectome')
        self.assertTrue(np.array_equal(g2.brain.weights_ho, g.brain.weights_ho))
        with mock.patch.dict(os.environ, {'CAMBRIAN_BRAIN': ''}):
            self.assertEqual(getattr(G.random_genome(random.Random(3)).brain, 'kind', 'mosquito'), 'mosquito')


@unittest.skipUnless(os.path.exists(os.path.join(REAL_SUB, 'substrate.json')),
                     'real substrate not built (python tools/connectome.py download build)')
class RealSubstrate(unittest.TestCase):
    def test_real_substrate(self):
        from fishbowl.connectome import substrate
        s = substrate.load(REAL_SUB)
        self.assertEqual(s.n, 139255)
        self.assertEqual(s.edges, 15091983)
        self.assertEqual(s.meta['pools']['readout'], 1413)
        self.assertGreater(s.meta['inhibitory_edges'], 0)
        rows = np.abs(s.W).sum(axis=1).A.ravel()
        has_in = np.diff(np.asarray(s.W.indptr)) > 0
        self.assertTrue(np.allclose(rows[has_in], 1.0, atol=1e-4))   # normalized inputs


if __name__ == '__main__':
    unittest.main()
