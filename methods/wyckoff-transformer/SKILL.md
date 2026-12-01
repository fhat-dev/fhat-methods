---
name: wyckoff-transformer
description: "Generate new candidate crystal structures that respect space-group symmetry with pretrained models, optionally restricted to given elements or biased toward thermodynamic stability; the package can then place the atoms and relax them into 3D structures with machine-learning potentials. Index entry for the external WyFormer project (Wyckoff Transformer, ICML 2025): fhat points to its official guides and has not verified it."
---

# Wyckoff Transformer (WyFormer)

> **Index entry.** An external project maintained by SymmetryAdvantage, indexed by fhat from public sources. Not affiliated with or reviewed by its authors, and not verified by fhat. Follow the official guides below. Reviewed at release v2.4 (commit aa8cdd5). Authors can request corrections or removal at contact@fhat.dev.

## What it does

- Generates crystals as Wyckoff representations: a space group plus the occupied Wyckoff positions and their elements. PyXtal then places the atoms, and an ML potential relaxes the result into a 3D structure ([README](https://github.com/SymmetryAdvantage/WyckoffTransformer/blob/aa8cdd5760c95d4261ac4fe8656cfd0c710a1574/README.md)).
- Models the distribution with a permutation-invariant autoregressive model based on a Transformer encoder, conditioned formally on space-group symmetry ([paper](https://proceedings.mlr.press/v267/kazeev25a.html)).
- Pretrained models are published on Hugging Face ([README](https://github.com/SymmetryAdvantage/WyckoffTransformer/blob/aa8cdd5760c95d4261ac4fe8656cfd0c710a1574/README.md)).

## When to use

- You want new candidate periodic crystals that are generated with explicit space-group symmetry ([paper](https://proceedings.mlr.press/v267/kazeev25a.html)).
- You want candidates built from a given chemical system: a dedicated model generates genes that contain only the requested elements ([generation guide](https://github.com/SymmetryAdvantage/WyckoffTransformer/blob/aa8cdd5760c95d4261ac4fe8656cfd0c710a1574/docs/generation.md)).
- You want candidates biased toward stability: an e_hull-conditioned model asks for genes near the convex hull, for a higher yield of new metastable structures ([README](https://github.com/SymmetryAdvantage/WyckoffTransformer/blob/aa8cdd5760c95d4261ac4fe8656cfd0c710a1574/README.md)).

## When not to use

_Only what the reviewed sources document is listed here._

- It generates crystals described by a space group with occupied Wyckoff positions and their elements; a target that cannot be described this way is outside what it generates ([README](https://github.com/SymmetryAdvantage/WyckoffTransformer/blob/aa8cdd5760c95d4261ac4fe8656cfd0c710a1574/README.md)).

## Key cautions

- About 61% of the e_hull-conditioned model's draws are formally valid at the documented guidance scale, so the README draws twice as many as it keeps ([README](https://github.com/SymmetryAdvantage/WyckoffTransformer/blob/aa8cdd5760c95d4261ac4fe8656cfd0c710a1574/README.md)).
- `--chemical-system` asks for compounds that contain every listed element; run subsystems such as TiO2 separately ([README](https://github.com/SymmetryAdvantage/WyckoffTransformer/blob/aa8cdd5760c95d4261ac4fe8656cfd0c710a1574/README.md)).
- The lowest predicted energies favour large cells, which are slow to relax; the README limits the cell size with `--max-atoms` ([README](https://github.com/SymmetryAdvantage/WyckoffTransformer/blob/aa8cdd5760c95d4261ac4fe8656cfd0c710a1574/README.md)).
- Compare energies only on the same scale. Relaxations with `orb_conserv_inf` load the checkpoint LeMat-Bulk's hull was built with, so they compare with that hull ([generation guide](https://github.com/SymmetryAdvantage/WyckoffTransformer/blob/aa8cdd5760c95d4261ac4fe8656cfd0c710a1574/docs/generation.md)). A column named `energy_above_hull` is raw PBE on LeMat but MP2020-corrected on MP, so never compare two energies by column name ([AGENTS.md](https://github.com/SymmetryAdvantage/WyckoffTransformer/blob/aa8cdd5760c95d4261ac4fe8656cfd0c710a1574/AGENTS.md)).
- The 3D relaxation step needs the optional `relax` extra, which brings MACE and ORB ([generation guide](https://github.com/SymmetryAdvantage/WyckoffTransformer/blob/aa8cdd5760c95d4261ac4fe8656cfd0c710a1574/docs/generation.md)).
- With several relaxation workers on a GPU, start conservatively: each worker builds its own calculator ([generation guide](https://github.com/SymmetryAdvantage/WyckoffTransformer/blob/aa8cdd5760c95d4261ac4fe8656cfd0c710a1574/docs/generation.md)).

## Official guides

- [README](https://github.com/SymmetryAdvantage/WyckoffTransformer/blob/aa8cdd5760c95d4261ac4fe8656cfd0c710a1574/README.md): installation and the main generation commands. Start here.
- [Generating and relaxing structures](https://github.com/SymmetryAdvantage/WyckoffTransformer/blob/aa8cdd5760c95d4261ac4fe8656cfd0c710a1574/docs/generation.md): model sources, generation options, PyXtal placement and MLIP relaxation.

## Sources

- N. Kazeev et al. Wyckoff Transformer: Generation of Symmetric Crystals. ICML 2025, PMLR 267: [proceedings](https://proceedings.mlr.press/v267/kazeev25a.html), [arXiv:2503.02407](https://arxiv.org/abs/2503.02407).
- Repository at release v2.4: [SymmetryAdvantage/WyckoffTransformer](https://github.com/SymmetryAdvantage/WyckoffTransformer/tree/aa8cdd5760c95d4261ac4fe8656cfd0c710a1574).
