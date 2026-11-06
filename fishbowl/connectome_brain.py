"""A brain made of the real adult fly connectome (FlyWire FAFB v783).

The wiring is fixed and is real data: 139,255 neurons, 15,091,983 connections
(fishbowl/connectome/substrate.py). What evolves is only how the organism
plugs into it -- the same things a body's development decides, not the brain:

  ports     each of its 81 senses enters through real sensory neurons OF ITS
            KIND (light -> photoreceptors, scent -> olfactory receptor
            neurons, its own turning -> mechanosensory neurons; signals with
            no sense organ -- hunger, memory -- enter central neurons). A
            port is (sense, neuron, weight); evolution adds, drops, re-binds
            and re-weights ports. `weights_ih` is the ports seen as a
            (ports x senses) matrix, for the code that prices senses.
  readout   its six motor outputs read the descending and motor neurons --
            the brain's own way out to the body -- through evolved weights
            (`weights_ho`, `bias_o`), exactly as the old brain's readout.
  gain,     its global dynamics (assumptions, so they evolve): synaptic gain,
  decay,    per-step retention, and how many network steps one look lasts
  steps     (one step per synapse hop; slower thinking costs looks).

Dynamics (provisional_connectome_dynamics, signed): per network step,
    x <- decay * x + (1 - decay) * tanh(gain * W x + ports)
with W the substrate's signed, input-normalized synapse counts. Its "hidden"
units, for the code that reads them (sleep distillation, wasting, the tree),
are the readout neurons' activity.

Its price: the fly's whole brain IS the reference brain the thinking price
was set for (BRAIN_SHARE of resting burn, controller.py), so its energy
factor is 1; its CPU time is priced as every brain's is, by its real
multiply-adds against the look's deadline (organism.py).
"""
from __future__ import annotations

import math
import random
from typing import Any

import numpy as np

from .connectome import substrate as _sub
from .controller import (BASE_INPUTS, BASE_OUTPUTS, HEAVY_TAIL_MAX, HEAVY_TAIL_P,
                         HEAVY_TAIL_SCALE, MosquitoBrain, TREE_HIDDEN)

# Which pool each of the 81 senses enters (by index; controller.py's order).
# Computed from the camera by an organ -> visual; scent -> olfactory; its own
# movement and eye position -> mechanosensory (proprioceptive, vestibular);
# body state, learned values and memories -> internal (central neurons).
MODALITY = {
    'visual': (0, 1, 2, 3, 4, 12, 13, 23, 24, 37, 38, 39, 44, 45, 49, 50, 51, 52, 57, 58, 59,
               60, 61, 63, 71, 72, 73, 74, 76, 77, 78, 79, 80),
    'olfactory': (25, 26, 27, 34, 35, 36),
    'mechanosensory': (5, 6, 7, 14, 15, 64, 65, 68, 69),
    'internal': (8, 9, 10, 11, 16, 17, 18, 19, 20, 21, 22, 28, 29, 30, 31, 32, 33, 40, 41, 42, 43,
                 46, 47, 48, 53, 54, 55, 56, 62, 66, 67, 70, 75),
}
SENSE_POOL = {i: pool for pool, idx in MODALITY.items() for i in idx}
assert sorted(SENSE_POOL) == list(range(BASE_INPUTS)), 'every sense needs exactly one pool'

MAX_STEPS = 8          # network steps per look a founder or mutation may reach
REBIND_P = 0.1         # share of mutations that move a port to another neuron of its pool
TRAIT_P = 0.05         # share that step a dynamics trait (gain, decay, steps)


def _step_size(rng: random.Random, sigma: float) -> float:
    if rng.random() < HEAVY_TAIL_P:  # heavy-tailed, as the old brain's mutations
        return max(-HEAVY_TAIL_MAX, min(HEAVY_TAIL_MAX, HEAVY_TAIL_SCALE * math.tan(math.pi * (rng.random() - 0.5))))
    return rng.gauss(0.0, sigma)


class ConnectomeBrain(MosquitoBrain):
    kind = "connectome"

    def __init__(self, port_sense, port_neuron, port_weight, weights_ho, bias_o,
                 gain: float = 1.0, decay: float = 0.8, steps: int = 2, sub=None):
        self.sub = sub or _sub.load()
        self.port_sense = np.asarray(port_sense, dtype=np.int16)
        self.port_neuron = np.asarray(port_neuron, dtype=np.int32)
        self.port_weight = np.asarray(port_weight, dtype=float)
        self.weights_ho = np.asarray(weights_ho, dtype=float)      # (outputs, readout neurons)
        self.bias_o = np.asarray(bias_o, dtype=float)
        if self.weights_ho.shape != (BASE_OUTPUTS, self.sub.readout.size):
            raise ValueError(f'readout is {self.weights_ho.shape}, the substrate has '
                             f'{self.sub.readout.size} readout neurons')
        self.gain, self.decay, self.steps = float(gain), float(decay), int(steps)
        # The old brain's surface, empty: no channels, layers or apical units.
        self.channels, self.layers, self.apical = [], [], 0.0
        self.weights_hh = np.zeros((0, 0))
        self.last_top = self.last_outputs = None
        self.live_units: int | None = None
        self.reset_hidden()

    # ---- founding ----------------------------------------------------------
    @classmethod
    def random(cls, rng: random.Random, hidden: int | None = None) -> "ConnectomeBrain":
        """A founder: one port per sense, on a neuron of its kind drawn at
        random; readout and port weights drawn like the old brain's (+-0.4);
        gain, decay and steps drawn across their ranges (they evolve)."""
        sub = _sub.load()
        senses = list(range(BASE_INPUTS))
        neurons = [int(rng.choice(sub.pools[SENSE_POOL[i]])) for i in senses]
        weights = [rng.uniform(-0.4, 0.4) for _ in senses]
        ho = [[rng.uniform(-0.4, 0.4) for _ in range(sub.readout.size)] for _ in range(BASE_OUTPUTS)]
        bo = [rng.uniform(-0.05, 0.05) for _ in range(BASE_OUTPUTS)]
        return cls(senses, neurons, weights, ho, bo, gain=math.exp(rng.uniform(math.log(0.5), math.log(4.0))),
                   decay=rng.uniform(0.3, 0.95), steps=rng.randint(1, 4), sub=sub)

    # ---- state -------------------------------------------------------------
    @property
    def n_hidden(self) -> int:
        return int(self.sub.readout.size)

    @property
    def bias_h(self) -> np.ndarray:
        return np.zeros(self.n_hidden)

    @property
    def weights_ih(self) -> np.ndarray:
        """The ports as a (ports x senses) matrix (read-only view for pricing)."""
        w = np.zeros((self.port_sense.size, BASE_INPUTS))
        w[np.arange(self.port_sense.size), self.port_sense] = self.port_weight
        return w

    def reset_hidden(self) -> None:
        self.x = np.zeros(self.sub.n, dtype=np.float32)       # every neuron's activity
        self.hidden = np.zeros(self.n_hidden)                  # the readout neurons'
        self.layer_hidden = []
        self.loop_in = np.zeros(0)
        self._pred = np.zeros(0)

    def tree_view(self) -> np.ndarray:
        h = self.hidden[:TREE_HIDDEN]
        return h if len(h) == TREE_HIDDEN else np.concatenate([h, np.zeros(TREE_HIDDEN - len(h))])

    # ---- thinking ----------------------------------------------------------
    def _think(self, base: np.ndarray) -> np.ndarray:
        inp = np.zeros(self.sub.n, dtype=np.float32)
        np.add.at(inp, self.port_neuron, (self.port_weight * base[self.port_sense]).astype(np.float32))
        x, d = self.x, np.float32(self.decay)
        for _ in range(self.steps):
            drive = (self.sub.W @ x) * np.float32(self.gain) + inp
            np.tanh(drive, out=drive)
            x = d * x + (np.float32(1.0) - d) * drive
        self.x = x
        top = x[self.sub.readout].astype(float)
        live = self.live_units
        if live is not None and live < self.n_hidden:  # readout lost to wasting is silent
            top[live:] = 0.0
        self.hidden = top
        outputs = np.tanh(self.bias_o + self.weights_ho @ top)
        self.last_top, self.last_outputs = top, outputs
        return outputs

    # ---- price -------------------------------------------------------------
    def macs(self) -> int:
        return self.steps * self.sub.edges + self.port_sense.size + self.weights_ho.size

    def cost_if(self, hidden=None, extra_layers=0, extra_io=0) -> float:
        return 1.0

    def energy_factor(self) -> float:
        return 1.0   # the whole fly brain is the reference brain (see the module docstring)

    def think_factor(self) -> float:
        return 1.0

    def active_layers(self) -> int:
        return 0

    def loop_synapses(self) -> float:
        return 0.0

    # ---- evolution ---------------------------------------------------------
    def grow_unit(self, rng: random.Random) -> bool:
        """A new port: a sense drawn at random enters one more neuron of its
        kind, born unweighted (nothing changes until a mutation weights it)."""
        s = rng.randrange(BASE_INPUTS)
        self.port_sense = np.append(self.port_sense, np.int16(s))
        self.port_neuron = np.append(self.port_neuron, np.int32(rng.choice(self.sub.pools[SENSE_POOL[s]])))
        self.port_weight = np.append(self.port_weight, 0.0)
        return True

    def shrink_unit(self, rng: random.Random) -> bool:
        if self.port_sense.size <= 1:
            return False
        k = rng.randrange(self.port_sense.size)
        self.port_sense = np.delete(self.port_sense, k)
        self.port_neuron = np.delete(self.port_neuron, k)
        self.port_weight = np.delete(self.port_weight, k)
        return True

    def duplicate_layer(self, rng: random.Random) -> bool:
        return False   # the wiring is the connectome's, not evolution's

    def remove_layer(self, rng: random.Random) -> bool:
        return False

    def grow_channel(self, rng: random.Random, kind: str = "latch") -> bool:
        return False

    def shrink_channel(self, rng: random.Random) -> bool:
        return False

    def mutate(self, rng: random.Random, sigma: float = 0.05) -> int:
        """Like the old brain's: 1-3 values nudged, every port weight, readout
        weight and readout bias equally likely; besides, now and then a port
        moves to another neuron of its pool, or a dynamics trait steps."""
        r = rng.random()
        if r < REBIND_P and self.port_sense.size:
            k = rng.randrange(self.port_sense.size)
            self.port_neuron[k] = rng.choice(self.sub.pools[SENSE_POOL[int(self.port_sense[k])]])
            return 1
        if r < REBIND_P + TRAIT_P:
            t = rng.randrange(3)
            if t == 0:
                self.gain = float(min(16.0, max(1.0 / 16, self.gain * math.exp(rng.gauss(0.0, 0.1)))))
            elif t == 1:
                self.decay = float(min(0.99, max(0.0, self.decay + rng.gauss(0.0, 0.05))))
            else:
                self.steps = int(min(MAX_STEPS, max(1, self.steps + rng.choice((-1, 1)))))
            return 1
        arrays = (self.port_weight, self.weights_ho, self.bias_o)
        sizes = np.cumsum([a.size for a in arrays])
        k = rng.randint(1, 3)
        for flat in rng.sample(range(int(sizes[-1])), min(k, int(sizes[-1]))):
            a = int(np.searchsorted(sizes, flat, side="right"))
            i = flat - (int(sizes[a - 1]) if a else 0)
            arrays[a].flat[i] += _step_size(rng, sigma)
        return k

    def clone(self) -> "ConnectomeBrain":
        b = ConnectomeBrain(self.port_sense.copy(), self.port_neuron.copy(), self.port_weight.copy(),
                            self.weights_ho.copy(), self.bias_o.copy(), self.gain, self.decay, self.steps, sub=self.sub)
        return b

    # ---- saving: original root ids, never internal indices -----------------
    def to_dict(self) -> dict[str, Any]:
        ids = self.sub.root_ids
        return {
            "kind": "connectome",
            "connectome": "FlyWire FAFB v783",
            "ports": [[int(s), int(ids[n]), float(w)] for s, n, w in
                      zip(self.port_sense, self.port_neuron, self.port_weight)],
            "readout_root_ids": [int(ids[i]) for i in self.sub.readout],
            "weights_ho": self.weights_ho.tolist(),
            "bias_o": self.bias_o.tolist(),
            "gain": self.gain, "decay": self.decay, "steps": self.steps,
            "base_inputs": BASE_INPUTS, "base_outputs": BASE_OUTPUTS,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ConnectomeBrain":
        sub = _sub.load()
        here = [int(sub.root_ids[i]) for i in sub.readout]
        if data["readout_root_ids"] != here:
            raise ValueError("this brain was saved against a different readout pool "
                             "(another connectome or annotation release)")
        ports = data["ports"]
        return cls([p[0] for p in ports], [sub.index_of(p[1]) for p in ports], [p[2] for p in ports],
                   data["weights_ho"], data["bias_o"], data.get("gain", 1.0), data.get("decay", 0.8),
                   data.get("steps", 2), sub=sub)
