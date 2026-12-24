# EmCortex: an Emergent Cortex Model

*Learned per-token routing over feed-forward clusters, trained against a dense teacher, for language models that run on a household CPU*

**Marcel Frankruijter** (Grizz-IT), technical note, version 0.2.1, 24 December 2026 (v0.1 the same day). Licence: Apache-2.0.

I am writing this note to put the idea and the first measurements on record with a date. A full paper will follow, with code, baselines, and weights trained only on data that can be shared. All numbers below are development measurements: one seed unless I say otherwise, on my own validation data, and not yet reproduced by anyone else.

## 1. The idea

I started from a simple picture. A brain does not run every neuron for every thought. Only a small part lights up, and which part lights up is learned, not designed. I wanted a language model that works the same way: one network, with no separate specialist modules and no fixed set of experts, that finds its own paths during training and only computes the parts on the path.

The idea goes back to the start of my project in March 2026. Its first commit (11 March 2026) already contained neurons with a stress level that damps their firing when they are overloaded. In December 2026 I worked it out into EmCortex, first written down on 15 December.

EmCortex does this inside an ordinary decoder-only transformer. The feed-forward layer of every block is cut into K contiguous blocks of neurons, which I call clusters (K = 128 per layer in the models here). In front of each feed-forward layer sits a small low-rank gate. It reads the token's hidden state and gives one logit per cluster. In the forward pass a cluster is open when its logit is above zero, and closed clusters contribute nothing. In the backward pass the gradient flows through the sigmoid of the logit (a straight-through estimator), so the gate can learn.

On its own, a gate like that would simply leave everything open. A group-lasso penalty on the gate probabilities, taken per cluster over the tokens of a window, makes opening a cluster cost something. The penalty is switched on only after a warm-up and then ramped up. The model first learns language, and only then learns to be frugal with it.

The part that mattered most in practice is a teacher. The loss is half next-token cross-entropy and half KL divergence to a frozen dense model of the same size. In my 40M sweeps this was the largest single gain: validation CE fell from 3.847 to 3.703, and the model opened 17% fewer blocks per token. The feed-forward layers use ReLU² (So et al. 2021), and positions are rotary.

For serving, the weights of each cluster sit next to each other in memory, as int8 or f32 rows. Because the gate runs before the feed-forward layer, a small C kernel can multiply only the rows of the open clusters, and the closed ones are never even read.

Nothing in training tells a cluster what it is for. There are no language labels, no task labels and no assignment of experts. Whatever the clusters end up doing, they found on their own, which is where the name comes from.

## 2. First results

The main model, EmCortex-110M, has 14 layers, width 768, 12 heads, a 512-token window and 128 clusters per layer, so 1,792 clusters in total. It was trained on 640M tokens of a mixed Dutch and English text stream (39,076 steps of 16,384 tokens), with a dense 110M of the same shape as its teacher.

I compared both models on exactly the same validation data: the last 1% of the stream, cut into 5,052 windows of 512 tokens.

| model | val CE | Dutch | English | FFN blocks per token |
|---|---|---|---|---|
| dense 110M (teacher) | 3.135 | 3.405 | 2.797 | 100% |
| EmCortex-110M | 3.153 | 3.419 | 2.813 | 1.0% |

EmCortex stays 0.017 CE behind the dense model while it opens about one percent of the feed-forward blocks per token. Across a whole 512-token window, it touches 38% of them.

To see what this means on a real machine, I fine-tuned the same 110M into a conversation model and timed replies on a CPU (4 threads, 73 turns, 2 seeds, median per reply). With all clusters computed in float, a reply took 2,007 ms. With the sparse int8 kernel, it took 335 ms. That 6× includes the gain from int8 as well as from sparsity; the full paper will separate the two.

### What the clusters learned

The result I find most interesting is the structure nobody put in. I probed every cluster with 2,000 labelled items (262k tokens) and asked whether its firing depends on a label, with shuffled labels as a control. 1,559 of the 1,792 clusters turn out to be selective for at least one label, where shuffled labels give 37. Many follow the language: 554 English and 430 Dutch clusters. Others follow word type (numbers, names, punctuation, function words), and smaller groups follow register, tone, sentiment, social acts and dialogue acts.

This is not an artefact of one probe. On a second probe with different items, 89% of the used clusters get the same top label (chance: 33%). The clusters also link up into pathways across layers: a community partition of the co-firing graph comes back on the second probe with an adjusted Rand index of 0.77, against 0.16 at the 99th percentile of chance.

Snapshots taken during training show how this map forms. At step 1,044 nearly everything fires and no cluster has a job yet. By step 10,427 the network has split into Dutch and English regions, with grammar and word-type clusters between them.

Not every cluster finds work. 85 of them never fire on the probe, 40 of those in the first layer. They die early, around step 10k, and never come back. Recycling them during training is the next experiment.

## 3. Related work

EmCortex sits somewhere between Mixture of Experts and activation sparsity.

Mixture of Experts (Jacobs et al. 1991; Shazeer et al. 2017; Lepikhin et al. 2020; Fedus et al. 2021) sends each token to k of N large experts and adds a loss that balances their load. EmCortex instead has many small clusters per layer and lets the number that opens vary from token to token. It puts a price on use instead of a target on balance, and it has no experts by design.

The activation-sparsity line of work (Deja Vu, Liu et al. 2023; PowerInfer, Song et al. 2023; Mirzadeh et al. 2023; CATS, Lee et al. 2024) takes a trained dense model and predicts which of its neurons will matter for a token. EmCortex learns the routing from the start, together with the network itself, and uses a dense teacher to keep quality up. Conditional computation (Bengio et al. 2013) and Fast Feedforward Networks (Belcak & Wattenhofer 2023) are close in spirit.

As far as I know, the combination is new: learned per-token gates over many small feed-forward clusters, a ramped cost on use, distillation from a dense teacher of the same size, a CPU kernel that reads only what is open, and the finding that the resulting regions are functional and reproducible.

## 4. Further ideas

The ideas below belong to the same line of work. I record them here with the date I first wrote them down. Most have not been measured yet.

*Teacher school (20 December).* A recurring cycle of small teachers per language and students of several sizes. Students learn from teachers that are stronger than they are in their own language, and older models teach newer ones. In a first 40M test, weak small teachers did not improve quality, but they did halve the number of blocks the student opened.

*Context veil, CtxVeil (21 December).* Instead of only keeping the conversation in a KV cache, write it into a temporary low-rank weight film over the clusters that fire, so a new token costs the same however long the chat has been. Running the model twice, with and without the film, turns the conversation's influence into a difference that one knob can amplify or damp. It is related to fast weights, test-time-training layers and Titans; what I add is a film only on the active clusters, and the two-pass difference.

*Training by cluster (22 December).* Compute and update only the open clusters during training too, so that a larger EmCortex can be trained on the budget of a smaller dense model.

*Vector prefetch (22 December).* Let the gate predict which clusters the next tokens will need, so their weights can be fetched ahead of time from disk or over a network. The size of the network is then limited by storage rather than by RAM.

*Filling the dead space (23 December).* Recycle clusters that stop firing: fresh input weights, zero output weights and a reset optimiser state, in the spirit of ReDo (Sokar et al. 2023).

*New abilities as new clusters (23 December).* Grow, for example, reasoning as new clusters in the same model while the existing ones stay frozen. Because reasoning and language then share one vector space, the model can reason silently in that space or out loud in inner speech, with the same mouth.

*Imaging the map (23 December).* Draw the cluster map as a network and film it over training. A context veil can be laid over it to show which regions a conversation writes into.

*One region for sound (24 December).* A region of clusters, grown into the same model, that handles all sound coming in (speech, events, non-verbal sounds) and all sound going out.

## 5. What comes next

The research code lives in a private project for now. A cleaned-up, standalone version will appear in this repository, together with weights retrained only on shareable data. For the paper I plan dense and top-k MoE baselines at equal parameters and tokens, a scaling curve over 20M, 40M and 110M, CPU timings at equal quality with sparsity and int8 measured separately, ablations of the teacher, the cost schedule, ReLU², the school and the recycling, and a second seed for the main numbers.

## Citation

Marcel Frankruijter. *EmCortex: an Emergent Cortex Model.* Technical note, Grizz-IT, 2026. doi:10.5281/zenodo.25602937. https://github.com/grizz-it/emcortex
