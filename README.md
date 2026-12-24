# EmCortex: Emergent Cortex Model

**Author: Marcel Frankruijter** (Grizz-IT)

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25602937.svg)](https://doi.org/10.5281/zenodo.25602937)

EmCortex was conceived and designed by Marcel Frankruijter (December 2026). It is a language-model architecture in which every token runs through only a small, learned part of one network. Clusters of feed-forward neurons are opened per token by a small gate, so paths through the network form during training, the way regions form in a cortex. The model computes only the clusters that are open, which makes it fast on an ordinary CPU.

- [`NOTE.md`](NOTE.md): the dated technical note. It describes the method, the first measurements and the related ideas.
- Code and weights will follow, after the current round of experiments.

Status: research code and notes, provided as is. Not actively maintained.

Licence: [Apache-2.0](LICENSE).
