# Evaluation protocol: evidence for evolved perception

Status: **proposed** (2026-10-03). This is a protocol for experiments the
project has not yet run. It is deliberately separate from the organism's
operational self-test: a program can be safe to deploy and still not support a
scientific claim about what evolution accomplished.

## The claim under test

The narrow claim is that selection improves a cambrioid's perception and
viability under a stated compute and energy budget on worlds it was not
selected on. It does **not** establish consciousness, general intelligence,
or perception independent of its fixed detector teacher. The detector's labels
remain the ground truth for the tree's supervised task until a different,
independently labelled target is introduced.

## Before a run

Record in a small, versioned experiment manifest:

- the code commit, `requirements.lock`, detector model checksum and all
  organism settings;
- generated-world seeds, or the public source, capture date, clip checksum
  and human labels for non-synthetic worlds;
- the exact fitness formula, resource quota, elapsed-life budget, number of
  independent founders and stopping rule;
- the primary outcome and the planned analysis before inspecting the result.

Synthetic worlds belong in source control and are the reproducible core. Real
camera/video material is only used with permission and its retention policy;
the organism's normal promise not to persist raw camera frames still applies.

## Required comparisons

Each experiment should use the same frame budget, detector outputs and body
starting state for every arm. At minimum compare:

| Arm | Purpose |
| --- | --- |
| Evolved lineage | The intervention being measured. |
| Founder, unevolved | Separates inherited design from selection. |
| Frozen final genome | Separates continued selection from lifetime learning. |
| No lifetime learning | Measures the contribution of replay, mushroom body and maps. |
| Randomly accepted mutations | Detects improvement that selection did not cause. |

Where an arm removes a mechanism, preserve its compute/energy charge unless
the experiment explicitly asks about that saving. Otherwise a cheaper arm and
a better perceptual arm are confounded.

## Data split and outcomes

Never select and report on the same stream window. Split complete worlds, not
adjacent frames: for example, a street/camera/scene belongs entirely to train,
validation or held-out test. A scene cut, a new camera, or a generated-world
seed is the unit of assignment.

Report both the task and the organism:

- perception-tree precision/recall and calibration against detector labels on
  held-out frames;
- food found, false approaches, survival time, energy/drive and reproduction;
- wall-clock CPU, peak memory and the organism's charged energy;
- variance across independent founders, not only the best lineage.

For each outcome retain one row per founder and world, then report effect size,
confidence interval and all individual values. A paired analysis is appropriate
only when arms are evaluated on the same founders and worlds. Failed runs,
restarts and excluded worlds are reported with their reason.

## Promotion rule

A mechanism may move from experimental to default only if its preregistered
primary outcome improves on held-out worlds against the founder and random
acceptance controls, with no unbounded resource increase. Publish the manifest,
aggregate table and plotting script alongside the change. A negative or null
result remains useful evidence and should stay recorded.

## Initial implementation work

1. Make `tests/worlds/synthetic.py` produce named train/validation/test seed
   sets and machine-readable labels.
2. Add a batch runner that writes one JSONL row per `(commit, arm, founder,
   world, seed)` without changing an installed organism's state.
3. Add a small report command that refuses to mix manifests or evaluate a
   world used for selection.
4. Put one baseline experiment in CI using tiny synthetic worlds; keep full
   replicated experiments as scheduled/offline jobs.

Until those steps exist, the viewer's fitness and development cards are useful
operational telemetry, not a scientific result.
