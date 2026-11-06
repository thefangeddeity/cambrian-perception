# The connectome brain (2026-11-05)

The organism can think with the real adult *Drosophila* brain instead of a
network it evolves from scratch: `CAMBRIAN_BRAIN=connectome` gives founders a
`ConnectomeBrain` (fishbowl/connectome_brain.py). The old brain stays the
default; a saved organism keeps the kind it was saved with.

## What is data and what evolves

| | |
|---|---|
| Wiring | **data**: FlyWire FAFB v783, 139,255 neurons, 15,091,983 connections, 54,492,922 synapses (Zenodo 10676866, CC BY 4.0; Dorkenwald et al. 2024 and the papers the record credits) |
| Classes, transmitters | **data**: flywire_annotations v3.2.0 (Schlegel et al. 2024; Berg, Tastekin, Matsliah et al.). No license file in that repository: fetched and used locally, never committed |
| Edge signs | **assumption**, the published rule of Shiu et al. 2024 (see constants-audit.md) |
| Dynamics | **assumption**: a provisional rate model, `x <- decay x + (1 - decay) tanh(gain W x + ports)` |
| Ports | **evolve**: each of the 81 senses enters real sensory neurons of its kind (light -> photoreceptors, scent -> olfactory receptor neurons, its own movement -> mechanosensory neurons; body state and memories -> central neurons) |
| Readout | **evolves**: the six motor outputs read the 1,413 descending and motor neurons |
| gain, decay, steps per look | **evolve**, as genes |

The old brain's own structures -- stacked layers, channels, apical units, its
evolved hidden layer -- don't exist in a connectome brain; their mutations
are no-ops (`noop_inapplicable`), and the seeds that wired the old brain's
input columns don't apply (tools/seed.py). Sleep distillation trains the
readout as it trained the old output layer.

## Setting it up on a host

    .venv/bin/pip install -r requirements.lock          # now with scipy and pyarrow
    .venv/bin/python tools/connectome.py download build # 885 MB fetched once, verified; ~15 s to build

The substrate (data/connectome/substrate/, 120 MB) is memory-mapped: the
live body and every evaluation worker share one copy. Then, for a new
founder with this brain: `CAMBRIAN_BRAIN=connectome` in the organism's
environment, and a reset to a founder.

## Measured on tanzania (i5-10210U)

- One look: 118 ms at 2 network steps (founder draw), of which ~34 ms per
  network step; no looks missed at 10 fps in the self-test world.
- Scoring a genome over 60 frames: 7 s, identical in a worker process.
- Peak memory of a test process: 319 MB, about 80 MB of it its own.

## Next

- Learning in the connectome's own mushroom body (Kenyon cells, output and
  dopamine neurons are in the annotations) in place of the organism's.
- A viewer drawing worthy of the wiring (the card is a placeholder).
- Faster steps (Numba) if evolution's pace calls for it.
