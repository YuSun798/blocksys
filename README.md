# Cross-Layer Privacy Compilation — BlockSys 2027

**Paper:** *Task Rewriting for Selective Two-Party Computation in LLM Inference*
**Main file:** [`main.tex`](main.tex), official BlockSys 2027 `llncs.cls` v2.25, with figures in `figures/`.
**Status:** research manuscript with causal diagnostics, an executable
two-layout rewrite, and trusted-dealer protection for one Pythia attention
head's QK scores and the output projection. Matched synthetic records and
the full SST-2 development split quantify communication and decision changes.

## Contents

- `main.tex`: submission manuscript. It links PriGraph's task rewrites to ShareRoute's operator-level placement and reports matched Pythia experiments.
- `experiments/local_lm_quality.py`: pretrained Pythia-70M end-position dependence and public-KV reuse diagnostic, with results in `experiments/results/pythia_probe.json`.
- `experiments/causal_privacy_cpu.py`: pure-CPU reproducible PyTorch diagnostic and deterministic arithmetic contract tests.
- `experiments/results/summary.json`: summary of observed tests and hardware.
- `experiments/results/aggregate.csv`: per-placement/per-private-fraction means and counts.
- `experiments/results/case_results.csv`: 720 per-case position-dependency measurements.
- `experiments/loopback_2pc.py`: paired rewrite × island experiment and algebraic baseline with two worker processes over TCP loopback. Per-case and grouped results are under `experiments/results/loopback_*.csv`.
- `experiments/rewrite_island_cpu.py`: earlier deterministic in-process ring emulator, retained for regression checking.
- `EVIDENCE_AND_REVIEW_AUDIT.md`: source provenance, experimental checks and claim revisions.

The original PriGraph and ShareRoute PDFs are source manuscripts supplied by the authors and are not included in this repository.

## Reproduce the new CPU diagnostic

Requires Python 3.10+, PyTorch; CPU is sufficient. No GPU, MPC runtime, external model weights or private records are needed.

```bash
python experiments/causal_privacy_cpu.py --seeds 4 --trials 12 \
  --length 16 --tol 1e-6 --output experiments/results
```

The reported run used PyTorch `2.10.0+cpu` and 5 available AMD EPYC vCPUs (the script limits compute threads to 2). There are **720 paired executions** (4 model seeds, 12 trials, 5 secret fractions, 3 position patterns), **11,520 output-position comparisons**, no observed disagreements with conservative full-causal dependency closure, and **2,133 changed activations** misclassified by naive input-token privacy labels. The synthetic arithmetic guard ran 1,200 contract tests (800 accepted public formulas, 400 local fallback) and refused 800 wrong-version cache lookups. These counts are unit/functional checks; **not** proof of information-theoretic secrecy or measured MPC speedups.

**Interpretation caveat:** the `private suffix`, `private prefix` and `interleaved` cases compare *positions* at equal private input fraction. A downstream nominally public token can depend on a prior secret via causal attention. The experiment exercises randomly initialized two-layer d=32 attention; it does not reproduce ShareRoute's MP-SPDZ arithmetic, GPT-2 weight values, or PriGraph's Qwen2.5 task metrics.

## Reproduce the pretrained plaintext probe

Install PyTorch 2.8.0 and Transformers 4.52.4. Download or locate the
`EleutherAI/pythia-70m-deduped` snapshot at commit
`e93a9faa9c77e5d09219f6c868bfc7a1bd65593c`. The script requires the
safetensors version and checks its weight digest before loading.

```bash
python3 experiments/local_lm_quality.py --checkpoint /path/to/snapshot --output /tmp/pythia_probe.json
```

This CPU test compares next-token probability vectors on synthetic records
under two private-field placements. It also checks prefix KV reuse against
complete plaintext prefill.

## Reproduce the Pythia operator experiments

Use the same pinned checkpoint as above and NumPy 2.0.2:

```bash
python3 experiments/pythia_secure_head.py --checkpoint /path/to/snapshot --output ./head-rerun
python3 experiments/pythia_qk_2pc.py --checkpoint /path/to/snapshot --output ./qk-rerun --pairs 24 --warmups 4 --transport tcp
```

To compose both boundaries in one forward:

```bash
TOKENIZERS_PARALLELISM=false python3 experiments/pythia_composed.py --checkpoint /path/to/snapshot --output ./composed-rerun
```

This run injects reconstructed QK scores before the trusted client's native
causal softmax and uses the resulting final state for the two-party head.
It evaluates five policies on each of 96 prompts. All policies use complete
prefill. The two `pythia_composed_*` archives report per-case counters,
FP32 and fixed-point matching, per-prompt score digests and timing.

The client constructs both hidden states and distributes only fresh additive
shares to two TCP loopback processes. A full output mode hides the candidate
IDs from workers. The four-row mode reveals the IDs under an explicit
public-pool policy. Archived per-prompt and grouped evidence is in
`experiments/results/pythia_head_cases.csv` and `pythia_head_summary.json`.
Report application payload and scoped timing separately. Pretrained weights
are obtained from the pinned checkpoint and are not included in the repo.
The attention-score test uses one Pythia head in the second layer. The
trusted client captures post-RoPE inputs and supplies fresh Beaver triples.
Both arms evaluate the same causal triangle. The selective arm exposes
only the approved prefix and computes mixed products on shares.
`pythia_qk_cases.csv` and `pythia_qk_summary.json` record 192 executed tiles.
Projection and QK are separate operator tests. Neither runs softmax or the
Transformer body over the two-party workers.

## Reproduce the matched Pythia rewrite study

Use the pinned Pythia snapshot and environment described above.

```bash
TOKENIZERS_PARALLELISM=false python3 experiments/cross_layer_rewrite.py --checkpoint /path/to/snapshot --output ./rewrite-rerun --transport tcp
python3 experiments/check_cross_layer_evidence.py ./rewrite-rerun/cross_layer_rewrite_cases.csv --summary ./rewrite-rerun/cross_layer_rewrite_summary.json --transport tcp
```

Twelve record schemas and four bound values per schema yield 48 matched
inputs. The rule lifts a public note over a private field when the schema
permits it. The planner minimizes the number of private QK products.
The four factorial arms and independently written public-first control
use the same four public output rows. The archive reports
protected-request elapsed time and per-schema planning time separately.
The checker recomputes traffic and paired outcomes and validates the
summary. Raw fingerprints and target IDs describe synthetic inputs.

## Reproduce the context-length and local-control study

Use the local CPU environment described above. The 70M snapshot is pinned
above. The 160M snapshot is
`EleutherAI/pythia-160m-deduped` at revision
`582159a2dfe3e712a8d47ae83dec95ae3bde8e7e`. The runner checks the
safetensors, tokenizer and configuration hashes against its checkpoint
manifest.

```bash
TOKENIZERS_PARALLELISM=false python3 experiments/cross_layer_scale.py --model 70m --checkpoint /path/to/70m --output ./scale-rerun --transport tcp
TOKENIZERS_PARALLELISM=false python3 experiments/cross_layer_scale.py --model 160m --checkpoint /path/to/160m --output ./scale-rerun --transport tcp
python3 experiments/check_cross_layer_scale.py ./scale-rerun/cross_layer_scale_cases.csv --summary ./scale-rerun/cross_layer_scale_summary.json --transport tcp --compare-cases ./scale-rerun/cross_layer_scale_160m_cases.csv --compare-summary ./scale-rerun/cross_layer_scale_160m_summary.json
python3 experiments/layout_quality_gate.py ./scale-rerun/cross_layer_scale_cases.csv
python3 experiments/layout_quality_gate.py ./scale-rerun/cross_layer_scale_160m_cases.csv
```

Both checkpoints see the same records with zero, three, or nine extra
public sentences. Each length tier evaluates five protected configurations,
local FP32 on both layouts, and a local parser on both layouts. The
post-tokenization timings include dealer work for the protected paths.
The joint archive check verifies matching prompts and QK traffic, differing
head costs, and native decision agreement separately for each layout. The
finite-domain replay keeps the original layout whenever one of the four
authorized bindings changes the native decision. The replay uses archived
byte counts as costs. See the live benchmark below for measured gate time.

## Reproduce live layout certification

Use both pinned snapshots from the context-length study.

~~~bash
TOKENIZERS_PARALLELISM=false python3 experiments/run_layout_quality_gate.py \
  --checkpoint-70m /path/to/70m --checkpoint-160m /path/to/160m \
  --transport tcp --output ./layout-gate-rerun
python3 experiments/check_layout_quality_gate.py ./layout-gate-rerun --transport tcp
~~~

Before sending protected requests, the runner compiles the layouts and
checks native FP32 decisions for all four authorized bindings. It
prepares a certificate three times per model, schema and length tier.
Only a layout that passes the comparison and reduces private QK
products is selected. The subsequent warm benchmark runs both the
operator-only and certified route for each binding in randomized
pair order. Certificate timings exclude model loading. Warm timings
exclude connection setup and reference checks. Break-even figures
project reuse from per-schema timings and are defined only for admitted
schemas with positive measured mean warm savings.

## Reproduce the SST-2 layout check

Download the official GLUE SST-2 archive and use the two pinned checkpoints.

```bash
curl -fL https://dl.fbaipublicfiles.com/glue/data/SST-2.zip -o SST-2.zip
TOKENIZERS_PARALLELISM=false python3 experiments/run_sst2_layout.py \
  --full-dev --dataset-zip SST-2.zip --checkpoint-70m /path/to/70m \
  --checkpoint-160m /path/to/160m --protected-count 872 \
  --transport tcp --output ./sst2-full-dev-rerun
python3 experiments/check_sst2_layout.py ./sst2-full-dev-rerun --require-full-tcp \
  --dataset-zip SST-2.zip --tokenizer /path/to/70m/tokenizer.json
```

The runner verifies the archive and development TSV hashes, scores the
same two labels in each layout, and compares the complete native and
protected runs on TCP. The full split has 872 examples and 3,488
protected model-layout forwards. The archived CSV contains dataset row
IDs, digests, predictions and protocol counts. The benchmark text stays
in the source dataset. The earlier 128-example balanced run can be
reproduced with `--protected-count 128` and the default selection.

For the plaintext comparison, use `Qwen/Qwen3-0.6B` at revision
`c1899de289a04d12100db370d81485cdf75e47ca`. The runner validates the
checkpoint and applies the same fixed prompt pair to all 872 rows.

```bash
TOKENIZERS_PARALLELISM=false python3 experiments/run_sst2_qwen3.py \
  --dataset-zip SST-2.zip --checkpoint /path/to/qwen3-0.6b \
  --output ./sst2-qwen3-rerun
python3 experiments/run_sst2_qwen3.py --verify \
  --dataset-zip SST-2.zip --output ./sst2-qwen3-rerun
```

## Reproduce the matched rewrite × island ablation

Run from the repository root with Python 3.9+:

```bash
python3 experiments/loopback_2pc.py --trials 100 --warmup 10 --output ./loopback-rerun
python3 experiments/check_manuscript_evidence.py main.pdf
```

Correctness and payload sizes should reproduce. Latencies depend on the host and scheduler. The second command requires Poppler's `pdfinfo` and `pdftotext` and a compiled manuscript. Use `python3 experiments/figure_data.py` to refresh the vector plot data after changing the archived results. CI checks the plotted data and archived causal counts, reruns the arithmetic ablation, and enforces the conference page limit. A separate local rerun reproduced the full causal results on Apple Silicon with PyTorch 2.8.0.

## Source-prototype experimental provenance

The `PriGraph` observations (Qwen2.5-7B/14B; synthetic tasks, calibrated simulations and preliminary multi-peer tests) and the `ShareRoute` observations (mini-GPT d=32 real 2PC/3PC MPC on a single machine/LAN; GPT-2 125M plaintext analysis) **were originally reported in two different PDFs**. The manuscript labels source-prototype results separately from the new arithmetic loopback measurements. In particular, a 95x cross-stage 2PC-to-3PC time ratio is **not** a comparable fixed-security-stage gain; a tool-augmented local PriGraph baseline matches 100% accuracy on explicit-formula tasks.

## Build

With a TeX installation providing `llncs.cls` and `latexmk`:

```bash
latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex
python3 experiments/check_manuscript_evidence.py main.pdf
```

The [BlockSys 2027 main-track CFP](https://blocksys.info/2027/the-call-for-papers-is-listed-here/) requires an English-language Springer LNCS PDF of at most 14 pages, including any appendix. Use the [conference template](https://blocksys.info/2027/blocksys2027_templates.zip) and upload the PDF through [EasyChair](https://easychair.org/conferences/?conf=blocksys2027). The review is single-blind. The draft's anonymous author block must be replaced with the confirmed byline, affiliations, and corresponding-author email before submission. Use the LNCS `\author`, `\authorrunning`, and `\institute` commands.

## Overleaf synchronization

GitHub pushes do not automatically update an Overleaf project unless a separate synchronization is configured. In an Overleaf project connected to `YuSun798/blocksys`: **Integrations > GitHub > Pull GitHub changes**, then compile `main.tex` with pdfLaTeX. If no connection exists, import the GitHub repo into a new Overleaf project. This README does not claim an Overleaf pull happened.

## Evaluation scope

The executable planner handles an order-insensitive record rewrite, a
fixed trusted-dealer protocol and two protected operator boundaries. A
general compiler, planning with cache and heterogeneous placement costs,
full-model generation and cross-host timing remain separate evaluations.


### Reproduce the network sensitivity model

Run `python3 experiments/network_sensitivity.py --check` to regenerate and
compare the 18 scenario summaries against the archived composed-request
traces. The replay uses a four-RTT dependency term and application-byte
serialization across either a shared bottleneck or equal-capacity parallel
client links. These are modeled scenarios based on measured payloads and
loopback time.


For the controlled TCP delay experiment, run
`python3 experiments/delay_sweep.py --checkpoint /path/to/snapshot --output ./delay-rerun`.
The launcher waits at message send boundaries and measures real local
protocol executions at three nominal delays. Timing depends on the host.
Use `python3 experiments/delay_sweep.py --check --output experiments/results`
to validate coverage, paired output and payload stability, and summaries.
