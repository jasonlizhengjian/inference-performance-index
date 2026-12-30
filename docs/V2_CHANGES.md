# IPI v2 work in progress: changes from v1

**Status: work in progress on the `wip/v2-methodology` branch. Unreleased, no
frozen reference, no report figures. Scores here will change and should not be
cited; the published index is v1.** v1 commands, scores and timings
are unchanged; v2 is opt-in through `reproduce.py sweep --methodology v2`.

v2 corrects how several decode kernels and the pipeline schedule are priced,
and changes what the score measures. The two kinds of change are listed
separately because they deserve different levels of confidence.

## Timing and schedule corrections

All corrections sit on top of the pinned AISim SOL timings, as IPI-level
adjustments in `src/agent_index/corrections.py` and `current_native.py`. AISim's
installed files and timings are not modified. At runtime its hardware-profile
loader is replaced with a caching one, for v1 and v2 runs alike.

| Change | v1 behavior | v2 behavior | Check status |
| --- | --- | --- | --- |
| Pipelined PP | A PP layout serves one microbatch per full-model pass while every stage reserves whole-model KV per sequence | Each of the `pp` stages works on its own microbatch; requests scale by `pp`. Memory admission is unchanged: the per-stage KV already reserved equals 1/pp of the model for `pp` microbatches | Memory accounting inspected. Ideal schedule; see limits |
| Verification reads the cache once | With nextn 3, dense and MLA decode attention read the full KV cache once per verify token (4x) | One read per step: `max(math, memory / 4)` | Checked against a hand roofline on GB300 for Qwen, MAI and Kimi |
| Draft reads its cache once | Kimi's draft attention reads its cache once per drafted token (3x) | `max(math, memory / 3)` | Formula only; not independently checked |
| All-to-all MoE dispatch | Attention-DP dispatch and combine priced as all-gather / reduce-scatter | Deduplicated all-to-all: bytes scale by `dp/(dp-1) * (1-(1-1/ep)^topk)`, with an FP8 dispatch payload; the DP=1 local cost is kept | Formula checked. AISim's own all-to-all operator needs silicon data, so there is no SOL cross-check. FP8 dispatch is a second assumption |
| Sparse-attention indexer keys read once | GLM's indexer key cache is read once per verify token | Three of the four reads removed | Checked that AISim charges about 132 bytes per cached key per query token |
| Sparse-attention DCP projection overhead | Striped (DCP > 1) sparse attention carries a projection-weight cost above the DCP=1 layout | That batch-independent difference is removed | Formula only; not independently checked |
| Linear-attention verify state | Kimi's linear-attention verify writes its state once per verify token | One read and one write | Formula only; not independently checked |
| Shared-indexer top-k | DCP top-k pack, gather and merge charged on every sparse layer | Charged on the fraction of layers that compute a fresh top-k, read from AISim's `full_frac` (21/78 for GLM-5.2) | Fraction checked; the reuse assumption is not |
| 4-bit expert storage | Chips without FP4 compute store and read experts at FP8 | Experts stored at 4 bits and computed at FP8 (AISim `w4afp8`) on those chips | Native AISim mode |
| Attention arithmetic | Documented as BF16, but decode attention arithmetic followed the FP8 KV dtype | BF16 arithmetic for dense and MLA decode attention. `--attention-math fp8` instead prices decode and prefill attention at FP8 | Checked on Kimi. GLM's sparse attention is left as AISim prices it |

Verification attention with same-named leaves (MAI's global and windowed
attention) is corrected on AISim's merged roofline, not leaf by leaf.

## Metric change

v1 integrates concurrent requests per chip at each speed floor: a layout
running faster than the floor gets no credit for the extra speed. v2 integrates
**output tokens per chip-second** at each speed floor, crediting each layout at
its own speed and provisioning its prefill pool at that speed:

```
Q(s) = max over layouts with speed v >= s of  c*v / (1 + r*c*v / P)
score = mean over models of  [integral of Q d ln s, 50..400]  relative to GB300
```

`c` is decode requests per chip, `r` the input/output ratio and `P` prefill
tokens per chip-second. This answers "what does a token cost at a given
interactivity", where v1 answers "how many agents fit at once". The v1 integral
on the v2 frontiers is kept in the output as `concurrency_view_GB300e`.

## Unchanged from v1

Four-model equal-weight basket; 262,144-token resident context; nextn 3 with
acceptance length 3; log-speed band 50-400; warm-cache workload and
input/output ratio; node-local layouts and the PP family on 8-GPU-node
profiles; memory guards; hardware profiles. VR200 uses its 20 October revised
profile.

## Draft scores

GB300 = 1. `v2` is the central case (BF16 attention). Sources:
[scores.csv](research/v2-draft/scores.csv) and the two full tables beside it.

<!-- scores:start -->
| Hardware | v1 published | v2 | v2, FP8 attention | v2 physics, v1 metric |
| --- | ---: | ---: | ---: | ---: |
| GB300 NVL72 | 1.000 | **1.000** | 1.000 | 1.000 |
| Meta MTIA 500 (512 GB) | 3.198 | **2.993** | 3.224 | 2.324 |
| Meta MTIA 500 (384 GB) | 2.993 | **2.913** | 3.140 | 2.063 |
| MI455X | 2.893 | **2.898** | 3.596 | 2.174 |
| VR200 | 2.177 | **2.179** | 2.712 | 1.541 |
| Meta MTIA 450 | 2.014 | **1.917** | 2.048 | 1.421 |
| Meta MTIA 400 | 1.208 | **1.250** | 1.249 | 1.152 |
| Maia 300 rack | 1.593 | **1.217** | 1.663 | 0.978 |
| Jalapeño | 1.291 | **1.090** | 1.197 | 0.868 |
| GB200 NVL72 | 0.900 | **0.911** | 0.898 | 0.788 |
| TPU7x Ironwood · FP8 | 0.742 | **0.877** | 0.864 | 0.810 |
| Ascend 960DT | 0.934 | **0.695** | 0.774 | 0.686 |
| TPU8i · corrected · hops | 0.912 | **0.668** | 0.989 | 0.701 |
| TPU8t · FP4 equivalent | 0.720 | **0.595** | 0.805 | 0.581 |
| Maia 200 rack | 0.677 | **0.537** | 0.629 | 0.567 |
| MI355X · 400G | 0.552 | **0.479** | 0.456 | 0.624 |
| B300 · 800G | 0.541 | **0.466** | 0.448 | 0.607 |
| B200 · 800G | 0.392 | **0.422** | 0.404 | 0.487 |
| Ascend 950DT | 0.357 | **0.266** | 0.289 | 0.295 |
| Ascend 960PR | 0.257 | **0.241** | 0.234 | 0.335 |
| H200 SXM · FP8 · 400G | 0.123 | **0.187** | 0.177 | 0.239 |
| H100 SXM · FP8 · 400G | 0.040 | **0.108** | 0.099 | 0.132 |
| Ascend 950PR | 0.126 | **0.108** | 0.108 | 0.162 |
<!-- scores:end -->

## Limits and open decisions

- **GLM agrees worse with measurements than under v1.** The published GB300
  comparison (October InferenceX frontier points at 50-400 TPS/user, submitted
  layouts only, 50% of modeled SOL) was recomputed with v2 timings. Mean absolute
  output-throughput error on GLM-5.2 rises from 165% to 327% over eleven points,
  all overpredicted; on Kimi K3 it goes from 11.6% to 12.1% over five points. With
  FP8 attention, Kimi rises to 23.5% and GLM is unchanged. The cause on GLM has not
  been worked out, and other hardware is not covered by this check.
- **PP is an ideal pipeline.** Balanced stages, a full pipeline every step and
  free hand-offs are assumed; no efficiency derate is applied.
- **Cache-once assumes kernels reach the one-read roofline.** AISim notes that
  exact multi-query pricing needs measured data.
- **Attention precision is a per-chip judgment.** Pre-release profiles with low
  BF16 throughput move the most between the two columns.
- **The metric needs a methodology pass** on speed weighting, prefill
  provisioning and tool pauses, which favor the concurrency view.
- **Basket and context** now dominate the chips that are bound by memory
  capacity; both are inherited from v1 and not re-examined.
- **Not ported:** the Trainium and MI450X research extensions, replay against a
  frozen reference, report figures and the historical two-model path.

## Checks

Each full v2 search evaluates 732,218 decode and prefill candidates across all
23 profiles and four models. On this branch the v1 rebuild still matches its
expected scores, and a sample v1 replay still matches saved timings. Offline
tests of the metric and correction formulas are in `tests/test_v2.py`.
