# Kaggle drawing study

## Measured results on Kaggle T4

The strongest tested setting produced visible pixels on 15 of 22 attempts. Its pictures still missed central parts of the request. For example, the Penrose triangle became a flat yellow wedge, and the glass bouquet became ovals above a horizontal band. One theater output placed a yellow pool of light on a dark stage. The subject was easier to recognize there.

| Generation setting | Executed | Passed visibility check | Visible on familiar compositions | Visible on five new subjects |
| --- | ---: | ---: | ---: | ---: |
| Untuned Qwen2.5-Coder-1.5B-Instruct | 0/22 | 0/22 | 0/12 | 0/10 |
| Supervised LoRA | 9/22 | 6/22 | 3/12 | 3/10 |
| Same LoRA, two worked examples and a fixed sketch opening | 16/22 | 15/22 | 8/12 | 7/10 |

Each stage used the same 11 prompts and seeds 17 and 53. The strict browser ran every extracted program. The base model used `preload()` on 18 attempts, and 11 included `new p5.Brush()`. None reached the 1,024-token limit. Guided inference supplied a working canvas opening and two unrelated examples, a lighthouse and a still life. One mountain response reused six lines of glint and shading code from the lighthouse. A guided-base comparison and a blinded human preference study would be needed to separate the contribution of training from the effect of examples and to estimate preference.

The T4 trained 34 optimizer updates on 66 verified demonstrations. Mean logged group loss per epoch fell from 1.364 to 1.216. All 112 saved adapter tensors were finite and all 56 LoRA B tensors had nonzero entries. All GPU results used supervised weights. GRPO remains an optional experiment. The restored adapter completed the 16 missing direct generations in a fresh T4 session after the original session URL expired. The other six direct attempts and all base attempts were retained verbatim. The comparison verifies the saved weights and the prompt/seed pairs.

The corpus contains six distinct compositions, each expanded across colors and counts. A simple control reproduced **all six held-out target programs byte-for-byte** by combining the palette line from one training example with the body of another. The five new subjects provide the more informative test of generalization. For another training run, prioritize independently drawn scenes and reserve entire composition families for evaluation. Label a small blind comparison for subject identity, count and composition before using any visual score to train the policy.

Each run writes a gallery and sample records to its output directory. To build an inference notebook from a completed run, pass its `sft_adapter` directory to `python scripts/build_kaggle_notebook.py --draw-with`. The resulting notebook embeds the trained adapter.

In the inference notebook, `MODE = "model"` runs both seeds on the user's prompt. `MODE = "template"` renders an authored composition directly. The template option supports poppies, ridges, sails, moons, arches and herons in four palettes at counts 2–4. All 72 rendered on Kaggle during corpus construction. A Windows CLI smoke test of the template export timed out under the local renderer's five-second HTTP setting. It produced the PNG and editable source with the Kaggle configuration's 45-second timeout. The local Python suite passed 123 tests with one warning.

## What went wrong in the original trainer

The original trainer could pay for brush keywords even when a sketch failed to render. Its image callback also returned 0.5 for every completion when the renderer was missing. Neither score establishes that an image depicts its prompt. The short Kaggle run reported a mean reward of 0.551 under the old objective. Its output and the revised reward have different scales. [Original trainer](https://github.com/harshitthek/paint-code-rl/blob/fa3c99adca43479fa2c3108023158bf779c228d3/src/paint_rl/trainer/grpo.py#L206) · [Original run report](https://github.com/harshitthek/paint-code-rl/pull/3)

## Review of the proposed rewrite

The Kaggle entry point is `scripts/kaggle_drawing_study.py`. It loads `configs/base.yaml` with the `configs/kaggle.yaml` overlay. Qwen emits JavaScript, the Python client sends it to the Node HTTP service, and a headless browser executes it with the vendored p5.js and p5.brush. The renderer returns a PNG or an error classification. The new gallery associates that result with the original prompt, seed, response, code and token count.

The default notebook uses the rendered references to reject broken demonstrations, then trains LoRA on the assistant's code tokens. Neither images nor CLIP scores enter the supervised loss. Optional GRPO instead samples multiple programs per prompt and scores their rendered canvases. The distinction matters when interpreting a change in training loss or a higher render rate.

| Proposal | Finding and decision |
| --- | --- |
| Replace the training reward and stop repairing evaluated programs | Adopted. Source inspection confirms two hardcoded callbacks and extensive renderer substitutions. The strict rendering path rejects execution errors. Every eligible score is multiplied by prompt alignment. The same composer now serves training and the single-sketch API. |
| Attribute poor output to an uninitialized aesthetic head | The old trainer called CLIP prompt alignment. That method bypassed the optional aesthetic head. The reported 0.75–0.85 scores for Perlin noise need their exact images, model and subscores to reproduce. |
| Add supervised examples before RL | Adopted as a bounded drawing experiment. Six original composition families produce 66 training and six held-out palette/count combinations. Five separate project test prompts probe transfer. Six templates supply six compositional ideas regardless of how many color variations are generated. |
| Teach both brush API generations and enforce a fixed line count | The vendored library is 1.1.2. It uses `brush.bleed`. The suggested `fillBleed` belongs to a newer API. Each target must fit the actual tokenizer budget in full. |
| Use FP16 and split work on dual T4 | T4 uses native FP16 in this path. Supervised learning uses GPU 0. Optional GRPO places the visual scorer on GPU 1 in a single-process, two-GPU run. A memory estimate for group sizes 4–6 is not a measurement. The baseline uses a 1.5B model, one supervised example at a time and a GRPO group of two. |
| Switch to DAPO, DPO, DINOv2, SigLIP 2 and a two-turn Qwen3-VL policy | These are experiments that change several variables together. DAPO was introduced for a reasoning workload. Image-to-image similarity can reward imitation of a reference composition. A vision policy could provide an informative second pass if first-pass failures and paired controls are recorded. None of these additions has established a gain for this checkpoint on T4. |
| Gate every picture on fixed coverage and quadrant counts | Execution failure, near-blank frames, prohibited text, very short code and detected barcodes zero the active score. A minimum coverage gate is configurable. A small bird on pale paper or an intentional asymmetric composition can legitimately leave most quadrants empty. |

Sources: [p5.brush release history](https://github.com/acamposuribe/p5.brush/releases) · [DAPO](https://arxiv.org/abs/2503.14476) · [SigLIP 2 model card](https://huggingface.co/google/siglip2-base-patch16-224) · [DINOv2 model card](https://huggingface.co/facebook/dinov2-with-registers-small) · [Qwen3-VL model card](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct) · [Pinned TRL interface](https://huggingface.co/docs/trl/v0.15.1/en/grpo_trainer)

## What the published experiments establish

Surya Narreddi's experiment changed several components together when switching to a curated reference pool. A later open reproduction trained a 35B-A3B policy with three reward mixes. The author observed fewer low-quality pictures and similar-looking pictures within each run. A lower blank rate, a higher training reward and a preference for the resulting art answer different questions. The reproduction provides a public reference pool that can inform future preference calibration. Its watercolor sketches target a different brush environment. [Original project](https://surya.website/rling-qwen-to-paint-with-code) · [Open reproduction and rollout comparisons](https://huggingface.co/blog/train-to-paint-with-code) · [Reference pool](https://huggingface.co/datasets/FineEnvs/watercolour-reference-pool)

## Why a successful render is only the first check

The policy sees the prompt once and emits an entire JavaScript program. It never sees the canvas during generation. A bad coordinate transform, an invented brush constructor, and a well-drawn boat in response to a flower prompt have different causes. A single scalar hides those differences.

| Question | Evidence to inspect | What to change if it fails |
| --- | --- | --- |
| Does the response contain an executable sketch? | Inspect the raw completion, closing fence, token count and browser error. Strict mode requires `setup()` and rejects `preload()`, including otherwise legal p5 preload functions. | Compare against a fixed, documented drawing scaffold under the same token and sampling budget. Report scaffold-assisted results separately. |
| Did anything meaningful appear? | Inspect the PNG alongside coverage. A full-frame wash, random marks and a cropped subject can all pass coverage. | Teach the canvas origin, layering and scale using paired examples of common mistakes and corrections. |
| Did it depict the request? | Check the named subject, count, color, relationships and distinguishing details. A moon print with one striped planet misses a request for two moons and a nebula. | Add independent compositions and contrastive prompts. Keep all variations of an evaluation scene outside training. |
| Does the image look good? | Compare both seeds, count failed attempts, hide model labels and allow ties or rejection of both. Separately count near-duplicate compositions. | Collect human preferences before fitting a preference scorer. Hold back some votes to check whether its ranking agrees with people. |

[GenEval](https://proceedings.neurips.cc/paper_files/paper/2023/file/a3bf71c7c63f0c3bcb7ff67c67b1e7b1-Paper-Datasets_and_Benchmarks.pdf) separates counts, colors and relationships that a global image/text score can miss. Its detector was evaluated in another image domain. Here those properties are inspection questions for stylized drawings. [SketchAgent](https://arxiv.org/abs/2411.17673) offers a useful alternative experiment with a small vocabulary of strokes. For this project, one could expose a short list of tested drawing primitives and compile them into editable p5.js. Compare that system against unrestricted code on unseen subjects before changing the policy architecture.

The active reward uses the same CLIP backbone for two components. Prompt alignment also multiplies the final sum. These signals are correlated. Keyword use, color variation and CLIP similarity can still favor the wrong subject. The supervised comparison below never calls that reward. It cannot validate the new GRPO objective.

## Running and reading the Kaggle comparison

Run `python scripts/build_kaggle_notebook.py` from the repository root. Import `artifacts/kaggle-ready/paint-drawing-study.ipynb` into a private notebook with Internet and GPU T4 ×2 enabled. The builder embeds a source ZIP and does not upload it. The repository notebook also accepts that ZIP as an attached input. The setup targets Kaggle's Ubuntu image with Node, npm, CUDA PyTorch and Ubuntu package indexes. It installs the pinned Python packages in a temporary virtual environment and extracts Chrome libraries there. Model downloads and installs use Internet access. Training, rendering and scoring use local processes. [Kaggle notebooks](https://www.kaggle.com/docs/notebooks)

The default run executes strict reference rendering, base generation, assistant-token-only LoRA training and generation from the updated policy. The same eleven prompts and two seeds produce 22 samples per stage. The six held-out studies test recombination. The five transfer prompts come from different subjects or instructions and have no matching template target. `RUN_GRPO=True` adds ten update steps from that supervised adapter. Cyclic training in the regular CLI now retains one trainer and optimizer across cycle boundaries.

Read `comparison.html` alongside `metrics.json` and each stage's `samples.jsonl`. Every attempt is included, even if it failed. A visible canvas means it cleared a pixel threshold. Inspect subject count, silhouette, composition and texture separately. For a claim that people prefer a checkpoint, randomize model labels and collect independent judgments with ties. The supervised references and CPU fixtures establish pipeline behavior only.

Download the run ZIP from `/kaggle/working/drawing-runs` before ending an interactive session. To draw again, set `PROMPT` in the last cell. To reuse saved weights in a fresh session, run the setup cells, point `ADAPTER` at the extracted `sft_adapter` directory and run that last cell. It checks the config hash, base revision and adapter digest. It writes both attempts and editable source under `/kaggle/working/custom-drawings`. The older demo CLI can repair code or fall back to a base model, so keep its results separate.
