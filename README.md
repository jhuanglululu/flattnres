# flattnres: trading sequential depth for parallel width in small transformers

A small language model running on local hardware at batch 1 is usually limited by latency,
not arithmetic: each decoded token passes through a long chain of small, sequential
operations. flattnres ("flattened attention residuals") shortens that chain. It runs G
transformer blocks side by side in each layer, fused on a leading axis, and keeps them from
collapsing into one wider block by giving each block its own learned depth-attention query
over all earlier block outputs.

**Result, in one paragraph.** At ~44M parameters and 1B training tokens, flattnres does not
beat the obvious alternative, a standard transformer made wider and shallower with the same
parameter count and the same measured decode latency. Across seven latency-matched pairs,
flat wins two by 0.003–0.004 nats (2 seeds each, about the size of seed-to-seed variation)
and loses five. Flat models often lead early in training, but the lead shrinks
steadily, and in the one pair trained to 2B tokens the wide model overtakes. Flat also costs
about 2× the training time, and whether it decodes faster at all depends on the hardware
and runtime. A behavior-cloning control task shows the same picture.

![Final validation loss against decode latency](assets/fig1_quality_vs_latency.svg)

## Contents

1. [Question](#1-question)
2. [Method](#2-method)
3. [Setup](#3-setup)
4. [Results](#4-results)
5. [Conclusion](#5-conclusion)
6. [Limitations](#6-limitations)
7. [Reproduce](#7-reproduce)
8. [Repository layout](#8-repository-layout)

## 1. Question

A standard pre-norm transformer with 24 blocks (12 attention, 12 MLP) runs 24 blocks one
after another for every token. At small width each block is a few small matmuls, so at
batch 1 the time per token is dominated by kernel launches and synchronization rather
than by arithmetic. The sequential depth, not the FLOP count, sets the latency.

The obvious fix is to run some blocks in parallel. This fails if done naively: G blocks
that read the same input and whose outputs are summed are exactly one block with G times
the width (G attention blocks are one attention with G times the heads; G MLPs are one MLP
with G times the hidden units). The question is whether parallel blocks that read
*different* learned mixtures of earlier outputs give better quality at a given batch-1
latency than a standard transformer of the same size.

## 2. Method

**Layers and groups.** Layers alternate between attention and MLP. Each layer holds G
parallel blocks of the same kind ("groups"), stored as one block with a leading group axis:
the attention weights are `(G, d, 3d)` and `(G, d, d)`, the SwiGLU weights `(G, d, 2f)` and
`(G, f, d)`, and the attention call treats the G groups as `G * n_heads` heads. A flat
model with the baseline's 24 blocks and G groups has 24/G layers, so its sequential depth
is 24/G.

**The pool instead of a residual stream.** There is no residual sum. The model keeps a
*pool* of separate entries: the RMS-normalized token embedding, then every block output so
far, each RMS-normalized (without a learned scale) when it is appended. Each group g has a
learned depth query `q_g` (a vector of size d) and reads its input as softmax attention
over the pool, separately at each position. Below, `rms` is RMS normalization without a
scale and `rmsnorm` has a learned scale:

```
pool = [rms(embed(tokens))]                                   # entry 0
for layer in layers:                                          # attn, mlp, attn, mlp, ...
    x[g] = sum_p softmax_p(q_g . pool[p] / sqrt(d)) * pool[p]  # one read per group
    y = grouped_block(rmsnorm(x))                             # G blocks, one fused op
    pool += [rms(y[1]), ..., rms(y[G])]
h = rmsnorm(read(q_out, pool))                                # one more read for the output
logits = h @ embed.T                                          # tied LM head
```

Because each group reads a different mixture, the G blocks of a layer compute different
functions of different inputs and do not reduce to one wide block. The groups of a layer
depend only on earlier layers, so they run in parallel.

Details that matter:

- Depth queries start at zero, so at initialization every read is the plain average of the
  pool. Weight decay skips the queries; decay would pull them back toward the uniform
  average, where the groups collapse.
- Depth attention mixes entries at the same position only. Incremental decoding therefore
  needs no pool cache: the per-layer KV caches are the whole decode state.
- Training uses a plain reference implementation (`torch.cat` grows the pool, two einsums
  read it) under `torch.compile`. Inference uses an equivalent fixed-shape path
  (`src/flattnres/fast_decode.py`): the pool is one preallocated buffer and every read
  attends over all of it with unwritten entries masked, so all reads have the same shape.
  A test checks that both paths give the same outputs from the same weights.

**Relation to Attention Residuals.** The depth read is taken from Attention Residuals
(AttnRes; Kimi Team, 2026), which replaces the fixed unit-weight residual sum of a deep
transformer with softmax attention over the RMS-normalized outputs of earlier layers, using
a learned, zero-initialized query per layer. AttnRes targets quality in deep models.
flattnres uses the same routing for a different purpose: to keep parallel groups distinct
so that a small model can be made shallower. We do not compare against AttnRes.

**Hybrid variants.** Two variants test whether the bottom layers use depth attention well
(Section 4.3). Both keep 24 blocks' worth of weights at d = 512 and a sequential depth of 8,
like flat3.

- `flat-grow`: the number of groups grows with depth, G = 1, 1, 2, 2, 4, 4, 5, 5.
- `flat-stem`: the first 4 layers are a plain pre-norm residual stack whose blocks each hold
  the merged weights of 3 groups (attention with 24 heads, SwiGLU with 3 × 1472 hidden
  units). The stem's output, RMS-normalized, is the pool's first entry for 4 flat layers
  with G = 3.

## 3. Setup

**Data.** FineWeb-Edu `sample-10BT` at a pinned Hugging Face revision
(`src/flattnres/corpus.py`). A byte-level BPE tokenizer with 8192 tokens, every digit a
separate token, is trained on one shard that is held out from the training and validation
data. The validation set is the first ~2M tokens of whole documents in corpus order; the
training set is the following 2B tokens, disjoint from it. Losses are in nats per token
on the full validation set; `results/lm_runs.csv` also gives bits per byte.

**Models.** All models use head dimension 64, SwiGLU MLPs, RoPE, RMSNorm and a tied
8192-token embedding.

| name | structure | sequential depth | d_model | d_ff | params |
|---|---|---|---|---|---|
| baseline | standard, 24 blocks | 24 | 512 | 1472 | 43.9M |
| flat2, 3, 4, 6, 12 | 24/G layers × G groups | 12, 8, 6, 4, 2 | 512 | 1472 | 43.9M |
| flat-grow | 8 layers, G = 1,1,2,2,4,4,5,5 | 8 | 512 | 1472 | 43.9M |
| flat-stem | 4 merged-width residual layers + 4 flat layers × 3 groups | 8 | 512 | 1472 | 43.9M |
| wide-N (N = 4, 6, 8, 10, 12, 18) | standard, N blocks | N | 1152 … 576 | 3456 … 1760 | 43.8–44.1M |
| baseline-N (N = 4, 6, 8) | standard, N blocks | N | 512 | 1472 | 10.8–17.4M |

`uv run python -m flattnres.presets` prints every preset with its parameter count.

**Training.** One recipe for all models: batch 32 × 1024 tokens, 30,517 steps (1B tokens),
AdamW (β = 0.9, 0.95), peak learning rate 3e-4, 2% linear warmup, cosine decay to 10% of
the peak, weight decay 0.1 on matrices only, gradient clipping at 1.0. The `full-2b` recipe
is the same with 2B tokens (61,035 steps), so its learning-rate schedule is stretched; it
is not a continuation of the 1B run. All language-model runs were trained on one rented
RTX 5090 in bf16 autocast with `torch.compile` (about 24 GPU-hours of training in total). Seed 0
everywhere; seed 1 was added for the two closest pairs.

**Latency.** `scripts/bench_latency.py` measures batch-1 generation with random weights:
prefill a 128-token prompt into a preallocated KV cache, then greedily decode 256 tokens,
synchronizing the device after every token. Reported is the median over 7 rounds (5 for the
M1 Pro CPU runs) of the mean decode time per token. Rounds alternate between models, so
slow drift affects all of them alike. The main setting is the RTX 5090 in bf16 with
`torch.compile(mode="reduce-overhead")`, which replays each decode step as a CUDA graph.
Other settings: CUDA eager and compiled without graphs, and an Apple M1 Pro (MPS and CPU).

**The comparison.** Flat models have fewer sequential layers than the 24-block baseline,
so they decode faster than it, and comparing against the baseline or against a shallower
baseline of the same width (fewer parameters) would favor them. The control that matters is
"it is just a wider block": a standard transformer with the same parameters spent on
width, made shallow enough to match flat's latency. Each flat model is paired with a
`wide-N` model at equal or slightly higher measured decode latency (5090, bf16, CUDA
graphs), so that wide is given at least as much time per token. Two pairs deviate
slightly: wide-12 is 0.2% faster than flat3 and flat-grow (0.419 vs 0.420 ms), and wide-10 is
3% faster than flat-stem (0.379 vs 0.391 ms).

## 4. Results

### 4.1 Quality at matched latency

Final validation loss at 1B tokens, nats. Where two seeds exist, the loss is the mean and
the individual seeds are in parentheses. Latency is decode ms/token on the RTX 5090, bf16,
CUDA graphs. Negative "flat − wide" means flat is better.

| flat model | depth | ms/token | val loss | wide pair | depth | ms/token | val loss | flat − wide |
|---|---|---|---|---|---|---|---|---|
| flat2 | 12 | 0.546 | 2.913 (2.912, 2.914) | wide-18 | 18 | 0.561 | 2.918 (2.915, 2.920) | −0.004 |
| flat-grow | 8 | 0.420 | 2.937 (2.935, 2.938) | wide-12 | 12 | 0.419 | 2.939 (2.939, 2.940) | −0.003 |
| flat3 | 8 | 0.420 | 2.953 | wide-12 | 12 | 0.419 | 2.939 (2 seeds) | +0.013 |
| flat-stem | 8 | 0.391 | 2.985 | wide-10 | 10 | 0.379 | 2.958 | +0.026 |
| flat4 | 6 | 0.352 | 2.981 | wide-8 | 8 | 0.374 | 2.975 | +0.006 |
| flat6 | 4 | 0.287 | 3.028 | wide-6 | 6 | 0.318 | 3.016 | +0.012 |
| flat12 | 2 | 0.232 | 3.367 | wide-4 | 4 | 0.261 | 3.087 | +0.281 |

The flat and wide frontiers in the figure at the top nearly coincide. The two pairs that
flat wins, flat2 and flat-grow, are won by 0.004 and 0.003 nats. In both, each seed
favors flat (by 0.003 and 0.006 for flat2, 0.004 and 0.001 for flat-grow), but the two seeds
of a single model differ by 0.001–0.005 nats, so these are not robust wins. The other five
pairs go to wide.

For reference, the 24-block baseline reaches 2.911 at 0.714 ms/token. flat2 and wide-18
come within 0.003 and 0.007 nats of it at 76% and 79% of its latency. The same-width
shallow baselines are much worse than same-params wide models at similar latency
(baseline-8: 3.160 at 0.322 ms; wide-6: 3.016 at 0.318 ms). Against them or the 24-block
baseline, flat would look like a clear improvement in latency; the wide control removes
that impression.

<details>
<summary>All runs (val loss and bits per byte)</summary>

| run | seed | tokens | val loss | val bpb | ms/token (5090 graphs) |
|---|---|---|---|---|---|
| baseline | 0 | 1B | 2.911 | 1.113 | 0.714 |
| baseline-8 | 0 | 1B | 3.160 | 1.208 | 0.322 |
| baseline-6 | 0 | 1B | 3.247 | 1.241 | 0.274 |
| baseline-4 | 0 | 1B | 3.373 | 1.289 | 0.222 |
| flat2 | 0 / 1 | 1B | 2.912 / 2.914 | 1.113 / 1.114 | 0.546 |
| flat3 | 0 | 1B | 2.953 | 1.129 | 0.420 |
| flat4 | 0 | 1B | 2.981 | 1.140 | 0.352 |
| flat6 | 0 | 1B | 3.028 | 1.158 | 0.287 |
| flat12 | 0 | 1B | 3.367 | 1.287 | 0.232 |
| flat-grow | 0 / 1 | 1B | 2.935 / 2.938 | 1.122 / 1.123 | 0.420 |
| flat-stem | 0 | 1B | 2.985 | 1.141 | 0.391 |
| wide-18 | 0 / 1 | 1B | 2.915 / 2.920 | 1.115 / 1.116 | 0.561 |
| wide-12 | 0 / 1 | 1B | 2.939 / 2.940 | 1.123 / 1.124 | 0.419 |
| wide-10 | 0 | 1B | 2.958 | 1.131 | 0.379 |
| wide-8 | 0 | 1B | 2.975 | 1.137 | 0.374 |
| wide-6 | 0 | 1B | 3.016 | 1.153 | 0.318 |
| wide-4 | 0 | 1B | 3.087 | 1.180 | 0.261 |
| flat-grow | 0 | 2B | 2.847 | 1.088 | 0.420 |
| wide-12 | 0 | 2B | 2.845 | 1.088 | 0.419 |

Source: `results/lm_runs.csv`, `results/lm_latency.csv`.
</details>

### 4.2 The gap over training

![Flat minus wide validation loss over training](assets/fig2_gap_over_training.svg)

Flat often leads early and then loses ground. At 131M tokens flat2, flat-grow and flat4
are ahead of their wide pairs by about 0.02–0.03 nats; flat6 falls behind at first and
then leads by up to 0.010 between roughly 200M and 550M tokens; flat3 is level with
wide-12 until about 300M tokens. flat-stem and flat12 trail their pairs throughout. In every
pair except flat-stem the gap then moves steadily toward wide (flat-stem's deficit narrows
from 0.043 to 0.026 but stays the largest after flat12's), and at 1B tokens it is still
moving: flat2's
lead (seed mean) halves between 500M and 1B tokens.

The 2B-token pair tests where this goes. flat-grow leads wide-12 by 0.026 at 131M tokens,
the lead shrinks, wide-12 overtakes between 1.5B and 1.6B tokens, and it finishes ahead
by 0.002 (2.845 vs 2.847). One seed, one pair, but it suggests that the small flat wins at
1B tokens would not survive longer training.

Our reading: flat learns faster early but does not end up better. A possible cause of the
early lead, which we have not tested, is the zero-initialized queries: every block starts by
reading the uniform average of all earlier outputs, which gives each block a direct path to
the embedding and to every earlier block.

### 4.3 The bottom layers waste their depth reads

In the first flat layer the pool holds a single entry, the embedding. A softmax over one
entry is 1 for any query, so all G groups of layer 1 receive the same input, which is
exactly the naive parallel case: layer 1 is one attention block with G × 8 heads. The second
layer reads a pool of 1 + G entries, all within one layer of the embedding. The more
groups per layer, the larger the fraction of the model in this regime. flat12, with two layers, is 0.457 nats worse
than the 24-block baseline (3.367 vs 2.911) and about as good as baseline-4, which has a
quarter of its parameters (3.373, 10.8M).

Two hybrids at flat3's depth and parameter count test this.

| model | groups per layer | ms/token | val loss (1B) | vs flat3 |
|---|---|---|---|---|
| flat3 | 3, 3, 3, 3, 3, 3, 3, 3 | 0.420 | 2.953 | — |
| flat-grow | 1, 1, 2, 2, 4, 4, 5, 5 | 0.420 | 2.937 (2 seeds) | −0.016 |
| flat-stem | 4 merged-width residual layers, then 3, 3, 3, 3 | 0.391 | 2.985 | +0.032 |

Moving groups from the bottom to the top (flat-grow) improves on flat3 by 0.016 nats
(0.018 for the matched seed 0) at the same latency, and turns a loss against wide-12 into
a 0.003 win. Replacing the bottom half with a plain wide residual stack (flat-stem) is worse.
So the bottom layers do use their weights poorly in plain flat models, but fixing this
moves flat only up to the wide frontier, not past it.

### 4.4 Latency depends on the implementation and the hardware

![Decode latency by device and mode](assets/fig3_latency_by_setting.svg)

Decode ms/token at batch 1 (128-token prompt, 256 new tokens), all models ~44M params:

| model | depth | M1 Pro CPU fp32 eager | M1 Pro MPS fp32 eager | M1 Pro MPS fp16 eager | 5090 bf16 eager | 5090 bf16 compile | 5090 bf16 CUDA graphs |
|---|---|---|---|---|---|---|---|
| baseline | 24 | 10.66 | 3.05 | 2.39 | 5.91 | 1.88 | 0.714 |
| flat3 | 8 | 10.25 | 3.73 | 3.68 | 4.97 | 1.49 | 0.420 |
| wide-8 | 8 | 7.81 | 2.04 | 1.40 | 2.11 | 0.70 | 0.374 |
| flat6 | 4 | 10.15 | 2.84 | 2.53 | 2.79 | 0.85 | 0.287 |
| wide-4 | 4 | — | 1.73 | 1.16 | 1.12 | 0.46 | 0.261 |

- **Apple M1 Pro, MPS eager.** Flat gains little or nothing over the 24-block baseline.
  In fp16 every flat model is slower than the baseline (2.39 ms; flat2 to flat12 take
  2.52–4.95 ms). In fp32 only flat6 and flat12 are faster (2.84 and 2.43 vs 3.05 ms). The
  grouped batched matmuls are slow on MPS. A second effect is a kernel-cache problem: eager
  MPS caches one kernel graph per op and shape, and the reference path, whose pool grows
  every layer, has more distinct read shapes per decode step than the cache holds, which
  made flat2–flat4 decode 8–9× slower. The fixed-shape inference path removes this for the
  depth reads, and all numbers here use it. flat-grow still triggers it on MPS because its
  blocks have four different group counts.
- **RTX 5090, eager.** Decoding is launch-bound. flat3 to flat12 beat the 24-block baseline
  (flat2 does not: 7.12 vs 5.91 ms), but a standard model of the same depth is 2.3–2.5×
  faster than flat (wide-8 2.11 vs flat3 4.97 ms; wide-6 1.61 vs flat4 3.85 ms; wide-4 1.12
  vs flat6 2.79 ms), because a flat layer launches more kernels than a plain block.
- **RTX 5090, CUDA graphs.** Launch overhead is gone and flat and wide are close: at the
  same depth, flat is 10–12% slower than wide (flat3 0.420 vs wide-8 0.374; flat4 0.352 vs
  wide-6 0.318; flat6 0.287 vs wide-4 0.261). Here flat3 decodes as fast as wide-12, a standard
  model with 12 layers (0.420 and 0.419 ms); in eager mode wide-12 is much faster than flat3
  (3.07 vs 4.97 ms). This is the setting used to pair models.
- **M1 Pro CPU.** Flat and the 24-block baseline take about the same time (10.2–10.7 ms);
  wide-8 is faster (7.81 ms).

<details>
<summary>All latency measurements</summary>

Decode ms/token, median over rounds. "—" = not measured. Prefill times, fp16 and fp32
runs on the 5090, and compiled runs on MPS are in `results/lm_latency.csv`.

| model | MPS fp32 eager | MPS fp16 eager | 5090 bf16 eager | 5090 bf16 compile | 5090 bf16 CUDA graphs |
|---|---|---|---|---|---|
| baseline | 3.05 | 2.39 | 5.91 | 1.88 | 0.714 |
| flat2 | 5.21 | 4.95 | 7.12 | 2.09 | 0.546 |
| flat3 | 3.73 | 3.68 | 4.97 | 1.49 | 0.420 |
| flat4 | 3.09 | 3.03 | 3.85 | 1.18 | 0.352 |
| flat6 | 2.84 | 2.53 | 2.79 | 0.85 | 0.287 |
| flat12 | 2.43 | 2.52 | 1.69 | 0.54 | 0.232 |
| flat-grow | — | — | 4.99 | — | 0.420 |
| flat-stem | — | — | 3.79 | — | 0.391 |
| wide-18 | — | — | — | — | 0.561 |
| wide-16 | — | — | — | — | 0.517 |
| wide-12 | — | — | 3.07 | — | 0.419 |
| wide-10 | — | — | 2.59 | — | 0.379 |
| wide-8 | 2.04 | 1.40 | 2.11 | 0.70 | 0.374 |
| wide-6 | 1.87 | 1.26 | 1.61 | 0.59 | 0.318 |
| wide-4 | 1.73 | 1.16 | 1.12 | 0.46 | 0.261 |
| baseline-8 | 1.48 | 1.24 | 2.11 | 0.71 | 0.322 |
| baseline-6 | 1.39 | 0.93 | 1.63 | 0.56 | 0.274 |
| baseline-4 | 1.33 | 0.74 | 1.14 | 0.42 | 0.222 |
</details>

### 4.5 Training cost

Flat trains at about half the throughput of a same-params standard model on the RTX 5090
(bf16, `torch.compile`, batch 32 × 1024), from the training logs:

| model | tokens/s | wide pair | tokens/s | wide / flat |
|---|---|---|---|---|
| flat2 | 159k | wide-18 | 372k | 2.34× |
| flat-grow | 202k | wide-12 | 398k | 1.97× |
| flat3 | 193k | wide-12 | 398k | 2.07× |
| flat-stem | 277k | wide-10 | 419k | 1.52× |
| flat4 | 202k | wide-8 | 425k | 2.10× |
| flat6 | 220k | wide-6 | 444k | 2.02× |
| flat12 | 238k | wide-4 | 469k | 1.97× |

The 24-block baseline runs at 379k tokens/s. Flat and the baseline do about the same
number of FLOPs (the depth reads add little arithmetic), so the extra time is overhead of
the depth reads and grouped blocks, not compute.

Two hand-written training paths with a fused backward for the depth reads were built and
tested against the reference: `pool` (a preallocated pool with a custom autograd function)
and `chunked` (the pool kept as per-layer chunks). Under `torch.compile` neither was
consistently faster than the compiled reference, so both were removed and training uses
the reference. They remain in the git history (commit `66be231`, files
`src/flattnres/fast_pool.py` and `fast_chunked.py`).

<details>
<summary>Step times of the three training paths</summary>

RTX 5090, bf16 autocast, batch 32 × 1024, ms per step. The reference rows are in
`results/train_step.csv`; the `pool` and `chunked` rows were measured in the same runs but
are not exported, since their code was removed.

| mode | path | flat2 | flat3 | flat4 | flat6 | flat12 |
|---|---|---|---|---|---|---|
| compile | reference | 187 | 155 | 146 | 133 | 184 |
| compile | pool | 172 | 162 | 151 | 145 | 173 |
| compile | chunked | 210 | 159 | 146 | 131 | 171 |
| eager | reference | 316 | 258 | 239 | 215 | 192 |
| eager | pool | 210 | 200 | 190 | 184 | 180 |
| eager | chunked | 291 | 228 | 211 | 192 | 178 |

The 24-block baseline takes 75 ms compiled and 103 ms eager. Compiled, `pool` ranged from
8% faster than the reference (flat2) to 9% slower (flat6), and `chunked` from 7% faster
(flat12) to 12% slower (flat2). In eager mode `pool` was 7–34% faster than the reference.
Both paths also used less memory: peak memory compiled was 11.3–16.5 GB for the reference,
9.2–13.3 GB for `pool` and 10.5–14.0 GB for `chunked` (8.8 GB for the baseline). On a stack without `torch.compile`, a path like `pool` would be
worth keeping.
</details>

### 4.6 Control: behavior cloning on MuJoCo

![Control policy score and latency](assets/fig4_control.svg)

The latency argument applies most directly to control, where a policy runs one forward
step per control tick at batch 1. We trained ~9.9M-parameter policies (baseline, flat3 and
flat6 at d = 256, and the same-params wide-8 and wide-4 at flat's depths) by
behavior cloning on the Minari MuJoCo expert datasets for halfcheetah, hopper and walker2d.
Each token is one timestep, built from the normalized observation and the previous action;
the policy predicts the action through a causal transformer over the episode so far. At
test time each control step is one decode step with a KV cache. Training: 2500 steps of 8
whole episodes, on the M1 Pro; evaluation: 10 episodes on CPU from fixed reset seeds.

D4RL-normalized score, mean ± std over 10 episodes (seed 0):

| model | depth | halfcheetah | hopper | walker2d |
|---|---|---|---|---|
| baseline | 24 | 139.2 ± 0.3 | 122.9 ± 10.4 | 151.3 ± 0.2 |
| flat3 | 8 | 139.4 ± 0.3 | 124.2 ± 8.2 | 150.5 ± 0.4 |
| wide-8 | 8 | 139.0 ± 0.6 | 127.3 ± 1.3 | 150.7 ± 0.3 |
| flat6 | 4 | 139.3 ± 0.2 | 124.4 ± 9.2 | 150.7 ± 0.3 |
| wide-4 | 4 | 139.0 ± 0.4 | 126.5 ± 1.4 | 151.0 ± 0.4 |

Every model reaches the expert: relative to the dataset's own mean return, scores are
100.9–106.9. The architectures tie on quality. (The D4RL reference returns were measured
on older environment versions, so these scores exceed 100 and are not comparable with
published D4RL numbers.)

Milliseconds per control step (observation copied in, action copied back to the CPU;
halfcheetah sizes):

| model | depth | CPU fp32 eager | CPU fp32 compile | MPS fp32 eager | 5090 bf16 eager | 5090 bf16 CUDA graphs |
|---|---|---|---|---|---|---|
| baseline | 24 | 3.43 | 2.39 | 3.12 | 5.94 | 1.07 |
| flat3 | 8 | 3.64 | 4.97 | 3.97 | 5.15 | 0.53 |
| wide-8 | 8 | 2.33 | 1.99 | 2.10 | 2.21 | 0.46 |
| flat6 | 4 | 3.05 | 3.58 | 2.80 | 2.89 | 0.35 |
| wide-4 | 4 | 1.93 | 1.75 | 1.64 | 1.23 | 0.31 |

The same-depth wide policy is faster than flat in every setting, including CUDA graphs.
Since quality ties, wide is the better choice here. The caveat is that expert behavior
cloning on these tasks is too easy to separate the models on quality; a harder task could
still show differences.

## 5. Conclusion

At ~44M parameters and 1–2B tokens, trading sequential depth for parallel width through
depth-attention routing gives no robust quality-at-latency advantage over a wider,
shallower standard transformer. The best flat variants match the wide frontier, with
margins at 1B tokens the size of seed noise that shrink with training. Flat costs about
2× the training compute. At the same depth it decodes slower than a standard model in
every setting we measured, and only with CUDA graphs does it come within 10–12%.

What could change this, none of which we tested:

- Custom fused kernels for a flat layer (depth read plus grouped block in one launch) could
  close the per-layer overhead in eager and on MPS, and a fused backward could lower the
  training cost.
- Hardware where batched grouped matmuls are relatively cheaper than on MPS, or where
  launches are relatively more expensive.
- Other scales: smaller models (more launch-bound) or larger ones, longer training, and
  other tasks.

## 6. Limitations

- One model scale (~44M parameters; ~9.9M for control), one dataset, 1B training tokens
  (2B for one pair).
- Mostly one seed. Only flat2, wide-18, flat-grow and wide-12 have two seeds, and the
  differences that matter are of the size of seed-to-seed variation.
- Latency is batch-1 decode only. Prefill and batched serving were not compared.
- The latency pairing uses one GPU model (RTX 5090) and one software stack (PyTorch 2.16,
  `torch.compile`); no custom kernels.
- The control experiment uses expert data, where all models saturate.
- The trained checkpoints were lost. The training logs and benchmark outputs are kept (as
  the CSVs in `results/`), and every run can be repeated from the code.

## 7. Reproduce

Requires [uv](https://docs.astral.sh/uv/) and Python 3.13. Language-model training expects
a CUDA GPU; everything else also runs on a Mac.

```sh
uv sync
uv run pytest                                  # unit tests, a few seconds

# Tokenizer (optional: tokenizer.json is committed)
uv run scripts/train_tokenizer.py

# Data: datasets/fineweb-edu-2000M (2B train tokens, ~2M val tokens)
uv run scripts/prepare_data.py --train-tokens 2_000_000_000

# Language models (1B tokens each); seed 1 and the 2B runs for the closest pairs
for m in baseline flat2 flat3 flat4 flat6 flat12 flat-grow flat-stem \
         wide-18 wide-12 wide-10 wide-8 wide-6 wide-4 baseline-8 baseline-6 baseline-4; do
  uv run scripts/train.py --model $m --recipe full --seed 0
done
for m in flat2 wide-18 flat-grow wide-12; do
  uv run scripts/train.py --model $m --recipe full --seed 1
done
for m in flat-grow wide-12; do
  uv run scripts/train.py --model $m --recipe full-2b --seed 0
done
```

Runs are written to `runs/<model>/<recipe>/<seed>/`; a run interrupted mid-way continues
with `--resume`.

Benchmarks use random weights, so they need no checkpoints. Their raw outputs go under
`runs/bench/` (gitignored, like the runs). `scripts/make_results.py` reads the RTX 5090
outputs from `runs/bench/cuda-5090/` and the Mac outputs from the scripts' default folders,
`runs/bench/latency/` and `runs/bench/policy/`.

Latency:

```sh
for mode in reduce-overhead compile eager; do
  uv run python scripts/bench_latency.py --device cuda --dtype bf16 --mode $mode \
    --out runs/bench/cuda-5090/latency-$mode \
    --models baseline flat2 flat3 flat4 flat6 flat12 flat-grow flat-stem \
             wide-18 wide-16 wide-12 wide-10 wide-8 wide-6 wide-4 baseline-8 baseline-6 baseline-4
done
uv run python scripts/bench_latency.py --device mps --dtype fp32
uv run python scripts/bench_latency.py --device mps --dtype fp16
uv run python scripts/bench_latency.py --device cpu --models baseline flat3 flat6 baseline-8 wide-8
```

Training step time (`results/train_step.csv`; bf16 autocast on CUDA):

```sh
uv run python scripts/bench_step.py --device cuda --compile \
  --out runs/bench/cuda-5090/step_bf16_compile_b32.jsonl
uv run python scripts/bench_step.py --device cuda \
  --out runs/bench/cuda-5090/step_bf16_eager_b32.jsonl
```

Control (the Minari datasets download on first use):

```sh
for env in halfcheetah hopper walker2d; do
  for m in baseline flat3 flat6 wide-8 wide-4; do
    uv run scripts/train_policy.py --env $env --model $m --recipe full --seed 0
  done
done
uv run scripts/eval_policy.py runs/control/*/*/0 --episodes 10   # re-score, optional

uv run python scripts/bench_policy.py --device cpu
uv run python scripts/bench_policy.py --device cpu --mode compile
uv run python scripts/bench_policy.py --device mps
for mode in eager reduce-overhead; do
  uv run python scripts/bench_policy.py --device cuda --dtype bf16 --mode $mode \
    --out runs/bench/cuda-5090/policy-$mode
done
```

Tables and figures:

```sh
uv run python scripts/make_results.py    # runs/ (logs and runs/bench/) -> results/*.csv
uv run python scripts/plot_results.py    # results/*.csv -> assets/fig*.svg, .png
```

## 8. Repository layout

```
src/flattnres/
  config.py        ModelConfig: arch, width, layers, groups, hybrid options
  layers.py        RMSNorm, RoPE, causal attention with KV cache, SwiGLU
  baseline.py      standard pre-norm transformer trunk
  flat.py          flat trunk: depth attention, grouped blocks, pool, hybrids
  fast_decode.py   fixed-shape inference path for the flat trunk
  model.py         language model (embedding, trunk, tied head)
  presets.py       model presets and training recipes
  corpus.py, data.py, tokenizer.py   FineWeb-Edu reading, packed token data, tokenizer
  train.py         training loop
  control/         behavior-cloning policy, Minari data, simulator rollouts
scripts/           tokenizer, data, training, benchmarks, results and figures
results/           CSVs behind every number in this README
assets/            figures drawn from results/
tests/             unit tests
tokenizer.json     the 8192-token BPE tokenizer
```

## References

Kimi Team. *Attention Residuals.* arXiv:2603.15031, 2026.
<https://arxiv.org/abs/2603.15031>
