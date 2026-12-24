# EmCortex: an Emergent Cortex Model

**Learned per-token routing over feed-forward clusters, with a dense teacher, for language models that run on a household CPU**

**Marcel Frankruijter** (Grizz-IT). Technical note, first version 2026-12-24 (DRAFT, not yet public). Licence: Apache-2.0.

This note records the ideas and the first measurements with a date. A full paper with code, weights trained on shareable data, and baselines will follow. All numbers here are development measurements: one seed unless stated, on our own validation data, and nothing has been externally reproduced yet.

## 1. Idea

The idea is one network in which each input activates only a small part, the way a cortex works, and the network learns those parts itself. It does not use separate specialist modules or a fixed set of experts. The network finds its own paths during training, and only the parts on the path are computed.

EmCortex realises this inside a standard decoder-only transformer:

- **Clusters.** The feed-forward layer (FFN) of every transformer block is split into K contiguous blocks of neurons. K = 128 per layer in the models below.
- **A gate per layer.** A small low-rank predictor reads the token's hidden state and gives one logit per cluster.
  - The forward pass uses the hard decision (open if logit > 0).
  - The backward pass uses the sigmoid probability through a straight-through estimator.
  - Only open clusters contribute to the FFN output.
- **A cost on use.** A group-lasso penalty on the gate probabilities, per cluster over the tokens of a window, pushes the network to open as few clusters as it needs. The cost starts after a warm-up ("cost-start") and ramps up, so the network first learns language and then learns to be economical.
- **A dense teacher.** The loss is 0.5 × next-token cross-entropy + 0.5 × KL to a frozen dense model of the same size (knowledge distillation). This was the clearest gain in our sweeps: at 40M, val CE went from 3.847 to 3.703 and blocks per token fell by 17%.
- **ReLU² in the FFN** (So et al. 2021) and rotary positions.
- **Serving on a CPU.** The int8 (or f32) cluster rows of the open clusters are stored contiguously. A C kernel multiplies only those rows. The gate runs before the FFN, so closed clusters are never read.

Nothing in the training tells the network what a cluster is for: there are no language labels, no task labels and no expert assignment. Which clusters work together, and for what, emerges from the data. Hence the name.

## 2. First results (dev)

**Model.** EmCortex-110M: 14 layers, d_model 768, 12 heads, 512-token window, 128 clusters per layer (1,792 in total). Trained on 640M tokens of a Dutch and English text stream (39,076 steps of 16,384 tokens), with a dense 110M of the same shape as teacher.

**Quality at 1% of the FFN.** Full tiled validation, last 1% of the stream, 5,052 windows of 512 tokens, the same windows for both models:

| model | val CE | Dutch | English | FFN blocks per token |
|---|---|---|---|---|
| dense 110M (teacher) | 3.135 | 3.405 | 2.797 | 100% |
| EmCortex-110M | 3.153 | 3.419 | 2.813 | **1.0%** |

The EmCortex model is 0.017 CE behind a dense model of the same size, while it opens about 1% of the FFN blocks per token. Over a whole window of 512 tokens, it opens 38% of all blocks.

**CPU speed.** The same 110M, fine-tuned into a conversation model, was timed on a CPU (4 threads, 73 turns × 2 seeds, median per reply):

| setup | ms per reply |
|---|---|
| dense float, all clusters computed | 2,007 |
| sparse int8 cluster kernel | 335 |

This 6× gap combines sparsity and int8. Separating the two is part of the full paper.

**The cluster map: structure that nobody put in.** We probe every cluster with 2,000 labelled items (262k tokens) and test whether its firing is selective for a label, against shuffled-label controls.

- **Selective clusters.** 1,559 of 1,792 clusters are selective for at least one label; 37 would be by chance with shuffled labels. They are selective for:
  - language (984 clusters: 554 English, 430 Dutch);
  - word type (numbers, names, punctuation, function words);
  - register, tone, sentiment, social act and dialogue act.
- **Agreement on a second probe.** A second, disjoint probe gives the same top label for 89% of the used clusters; chance is 33%.
- **Pathways.** The clusters form pathways across layers. A Louvain partition of the co-firing graph reproduces on the second probe: ARI 0.77, against 0.16 at the 99th percentile of chance.
- **How the map grows.** Snapshots during training show the map forming. Early on, everything fires and no cluster has a job (step 1,044). Later, the clusters separate into Dutch and English regions, with grammar and word-type clusters between them (step 10,427).

**Dead clusters.** 85 of 1,792 clusters never fire on the probe, and 40 of these are in layer 0. They die early, around step 10k, and do not come back. Recycling them during training is the next experiment.

## 3. Related work

EmCortex sits between Mixture of Experts and activation sparsity:

- **Mixture of Experts** (Jacobs et al. 1991; Shazeer et al. 2017; GShard, Lepikhin et al. 2020; Switch, Fedus et al. 2021). MoE routes each token to k of N large experts with a load-balancing loss. EmCortex has many small clusters per layer, a variable number open per token, and a cost on use instead of a balance target. It also has no designed experts.
- **Activation sparsity for inference** (Deja Vu, Liu et al. 2023; PowerInfer, Song et al. 2023; ReLU Strikes Back, Mirzadeh et al. 2023; CATS, Lee et al. 2024). This work predicts which neurons of a trained dense model will matter. EmCortex trains the routing from the start, together with the network, and distils from a dense teacher.
- **Conditional computation** (Bengio et al. 2013) and **Fast Feedforward Networks** (Belcak & Wattenhofer 2023).

What is new here is the combination:

- learned per-token gates over many small FFN clusters;
- a ramped group cost on use;
- distillation from a dense teacher of the same size;
- a CPU kernel that reads only the open clusters;
- the measurement of emergent, reproducible functional regions.

## 4. Further ideas, recorded with their date

These belong to the same line of work. Each is described here so its origin is on record; most are not yet measured.

- **Fill the dead space (2026-12-23).** Recycle clusters that stop firing during training: fresh input weights, zero output weights, and a reset optimiser state, after ReDo (Sokar et al. 2023). Built; not yet measured.
- **Teacher school (2026-12-20).** A recurring cycle of small teachers per language and sizes of students. Students learn from teachers that are stronger in their own language, and old models teach new ones. First test (40M): weak small teachers did not raise quality, but halved the blocks per token. Next: teachers that are stronger than the student, each only on its own language.
- **Train by cluster (2026-12-22).** Compute and optimise only the open clusters during training as well, so a larger EmCortex trains on the budget of a smaller dense model.
- **Vector prefetch (2026-12-22).** The gate predicts which clusters the next tokens will need, so their weights can be fetched ahead of time from disk or over a network. The network size is then limited by storage rather than RAM.
- **CtxVeil, a context veil (2026-12-21).** The conversation is written into a temporary low-rank weight film over the clusters that fire, instead of being kept only as a KV cache. A new token then costs the same however long the chat was. Two passes, base and base plus film, give the conversation's influence as a difference that can be amplified or damped with one knob. It is related to fast weights, TTT layers and Titans; what is new is a film only on the active clusters, plus the two-pass difference. Not yet measured.
- **Growing new abilities as new clusters (2026-12-23).** For example, reasoning is added as new clusters in the same model, with the existing clusters frozen. Reasoning and language share one vector space, so the model can reason "blind" (in latent space) or in inner speech through the same mouth.
- **One sound region for hearing and producing sound (2026-12-24).** A region of clusters grown into the same model handles all incoming sound (speech, events, non-verbal sounds) and all outgoing sound.
- **Map imaging (2026-12-23).** The cluster map is drawn as a network and filmed over training. A context veil can be overlaid on it, to show which regions a conversation writes into.

## 5. Status and next steps

- Research code exists in a private project. A cleaned, standalone release will follow here, with weights retrained only on shareable data.
- Planned for the paper:
  - dense and top-k MoE baselines at equal parameters and tokens;
  - a scaling curve (20M, 40M, 110M);
  - CPU time at equal quality, with sparsity and int8 separated;
  - ablations of the teacher, the cost schedule, ReLU², and the school and recycling arms;
  - a second seed for the main numbers.

## Citation

Marcel Frankruijter. *EmCortex: an Emergent Cortex Model.* Technical note, Grizz-IT, 2026. https://github.com/grizz-it/emcortex
