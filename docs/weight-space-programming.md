# Weight-Space Programming

Weight-space programming (WSP) lets a large language model (LLM) or an LLM agent read, diagnose, and directly edit the
parameters of a trained neural network without gradient descent or a training loop.
The AIDesign-In-Modeling WSP tools apply this approach to pre-trained GAN, DDPM, DiT, and FM models.
The tools read a model state archive, expose tensor names and statistics, apply declarative weight-space programs,
save a new model folder with the programmed weights and provenance files, and compare or evaluate the result.

The implementation is in the `aid_in.libs.wsp` library subpackage and the `aid_in.exes.wsp` command subpackage.
The literature notes below describe the references used for the design and the downloaded files in
`.refs/related-works/wsp/`.

# Literature Review

## Weight-Space Programming

Takehi, Teoh, Zhang, and Khattab introduced the weight-space programming framing in November 2026 [1].
They reported that a frontier coding LLM can inspect raw weights, repair a control policy by direct edits, and write
small game-playing networks from rules alone without gradients.
Their examples rely on reading structured weight tensors, diagnosing a mechanism, and writing a small number of
targeted changes.
Türkoğlu surveys the first 70 reports about WSP, including 54 primary studies [2].
The survey proposes a four-axis taxonomy: operation (read, write from scratch, or edit), protocol (open loop or closed
loop), mechanism (text values, code or tensor tools, or solver-delegated values), and scope (another network or the
editor itself).
The survey also reports that many simple repairs are matched by simpler interventions and recommends the WSP-12
reporting checklist, including held-out evaluation, random or null controls, inference-only controls, cost reporting,
and repeated sessions.

Marasini, Khadka, and Rahimi introduce WeightBench, a benchmark of 42 WSP tasks across reading, fixing, writing,
recognizing impossible edits, and data-free compression [3].
WeightBench meters forward passes and edits and penalizes collateral behavior changes.
Hu et al. study 16 editing trajectories and report that localized edits can produce large held-out gains, but that
outcomes vary across trajectories and that validation and revert decisions are important [4].
Fan et al. study language models that rewrite their own weights through guided recursive editing [5].
Mehta et al. introduce interpretable weight-space programming (iWSP), where an agent writes human-interpretable
network computations in code, receives evaluator feedback, and revises the model without backpropagation [6].
Barmina et al. introduce BrainSurgery, a declarative plan system for checkpoint tensor edits [7].
BrainSurgery uses regular-expression and sliced tensor targeting, ordered transformations, assertions, and checkpoint
diffing; the AIDesign-In-Modeling WSP program format follows this declarative plan style.

## Weight-Space Methods Reused by the Tools

Task arithmetic defines a task vector as the difference between fine-tuned and pre-trained weights [8].
Task vectors can be scaled, added, or negated to steer behavior without additional training.
The WSP `task_vector`, `interpolate`, and `copy` operations implement this weight arithmetic for model states.
TIME edits implicit assumptions in text-to-image diffusion models by modifying cross-attention projections in weight
space [9].
Unified Concept Editing (UCE) solves closed-form cross-attention weight updates for concept erasure, debiasing, and
moderation [10].
ROME and MEMIT edit factual associations in transformer feed-forward layers with localized low-rank or closed-form
updates [11], [12].
LoRA represents weight updates as low-rank products added to frozen matrices [13].
The WSP `low_rank_add` operation supports explicit or deterministic random rank-limited additions in the same spirit.
These methods motivate the operation set: scaling, shifting, filling, clamping, noise, normalization, low-rank
addition, pruning, task vectors, interpolation, and tensor copying.

## Design Consequences

The library applies these lessons in the following ways.

- The program is declarative JSON with ordered operations, regular-expression selectors, optional slices, and guards.
- The agent loop is open loop by default and closed loop when `--evaluate` generates fixed-noise samples for feedback.
- The target model is not changed; each application writes a new model folder with `wsp_program.json`,
  `wsp_report.json`, and optional `wsp_programs.json` provenance files.
- Guards support finite-value checks, change-fraction bounds, relative-change bounds, and protected tensor patterns.
- Exact fixed seeds make noise and low-rank operations deterministic and reproducible.
- Weight comparison and fixed-noise evaluation make random, no-op, and weight-edit controls easy to run.
- The LLM planner only receives the model summary and returns JSON; the local executor validates and applies the
  program, records the report, and enforces guards.

# Tool Reference

## Library Layout

- `aid_in.libs.wsp.defaults` holds file names, weight type names, model family names, and language model defaults.
- `aid_in.libs.wsp.errors` defines `WeightProgramError` and `ProgramGuardError`.
- `aid_in.libs.wsp.model_state` loads model folders, detects the family, resolves model parts, selects raw or EMA
  slots, and writes new model folders with state archives.
- `aid_in.libs.wsp.operations` verifies operation fields and implements the weight-space operations.
- `aid_in.libs.wsp.program` validates programs, runs guards, applies programs to slot states and model folders, and
  writes provenance files.
- `aid_in.libs.wsp.inspection` builds architecture summaries, tensor catalogs, tensor statistics, and EMA comparison
  summaries.
- `aid_in.libs.wsp.comparison` compares state dictionaries and model folders.
- `aid_in.libs.wsp.evaluation` generates fixed-noise samples for a base model and an edited model, compares output
  statistics, saves preview grids, and includes weight comparison results.
- `aid_in.libs.wsp.language_model` implements an OpenAI-compatible chat completion client, prompt building, JSON
  extraction, and the `LanguageModelPlanner`.
- `aid_in.libs.wsp.agent` implements the closed-loop planner, application, evaluation, guard, and revert loop.

## Commands

Run commands through `uv run aid-in wsp <command> ...`.

- `help` prints the WSP command help page.
- `info` prints package information.
- `schema` prints the program schema, operation list, notes, guards, and an example program.
- `inspect <path-to-model>` prints the architecture, tensor catalog, and weight statistics as JSON.
- `apply <path-to-model> <path-to-program> <path-to-output-model>` applies a program and writes a new model folder.
- `program <path-to-model> <instruction> <path-to-output-model>` runs the language model agent.
- `evaluate <path-to-base-model> <path-to-edited-model>` compares fixed-noise generated samples and weights.
- `diff <path-to-base-model> <path-to-edited-model>` prints tensor-level weight differences.

## Program Format

A weight-space program is a JSON object with the following fields.

- `version` is the schema version and is currently `1`.
- `description` is an optional short description of the edit.
- `part` is an optional model part name. The default is `denoiser` for DDPM, DiT, and FM models and `generator` for
  GAN models. A GAN discriminator can be selected with `discriminator`.
- `weight_type` is one of `auto`, `model`, or `ema`. The `auto` value edits both the raw and EMA slots when both exist.
- `operations` is a non-empty ordered list of operations.
- `guards` is an optional object with `require_finite`, `max_changed_fraction`, `max_relative_change`, and `preserve`.

Each operation has an `op` name, a `params` regular expression searched in tensor names, an optional `slice`,
and an optional `allow_empty` flag.
The `slice` field is a list of per-dimension `null`, integer, or `[start, end, step]` items.
Non-floating tensors that match a selector are skipped and reported.

- `scale` multiplies selected values by `factor`.
- `shift` adds `value` to selected values.
- `fill` replaces selected values with `value`, zero by default.
- `clamp` clamps selected values to optional `minimum` and `maximum` bounds.
- `add_noise` adds deterministic Gaussian noise with `standard_deviation` and `seed`.
- `normalize` rescales selected values to the original L2 norm or original row norms relative to the base state.
- `low_rank_add` adds `scale * left @ right` to matrix-shaped tensors with rank `rank`, seed `seed`, or explicit
  nested-list `left` and `right` matrices.
- `prune` zeros the smallest-magnitude values, or the smallest-norm rows or columns when `dimension` is `0` or `1`.
- `task_vector` adds `factor * (source - base)` using `source_model`, `source_weight_type`, and optional
  `source_part`.
- `interpolate` blends the current tensor toward a source tensor with `alpha`.
- `copy` copies a same-shape tensor selected by `source_params` from `source_model` or from the base state.

Relative `source_model` paths resolve against the program file folder for `apply` commands and against the current
working directory for library calls without a program directory.

Example program:

```json
{
  "version": 1,
  "description": "Scale decoder projection weights and bound the change size.",
  "part": "denoiser",
  "weight_type": "auto",
  "operations": [
    {
      "op": "scale",
      "params": ".*decoder.*weight$",
      "factor": 1.01
    }
  ],
  "guards": {
    "require_finite": true,
    "max_changed_fraction": 0.25,
    "max_relative_change": 0.05,
    "preserve": [".*embedding.*"]
  }
}
```

## Language Model Agent

`aid-in wsp program` uses an OpenAI-compatible chat completion endpoint.
Set the following environment variables.

- `AID_IN_WSP_LLM_API_KEY` is required.
- `AID_IN_WSP_LLM_BASE_URL` defaults to `https://api.openai.com/v1`.
- `AID_IN_WSP_LLM_MODEL` defaults to `gpt-4o-mini`.
- `AID_IN_WSP_LLM_TIMEOUT_SECONDS` defaults to `120`.

The agent sends the instruction, model summary, tensor catalog, previous iteration summaries, and feedback.
The planner returns one JSON program per iteration.
The executor validates the program, applies it to the working weights, records the report, and optionally evaluates
fixed-noise generated samples.
A rejected program, failed guard, or failed evaluation is returned to the planner as feedback for the next iteration.
Accepted programs accumulate in order.
The final output folder contains the edited model, the last accepted program in `wsp_program.json`, the accepted
program list in `wsp_programs.json`, and the full agent report in `wsp_report.json`.
With `--evaluate`, preview images and metrics are written under `WSP-Results/`.

## Reproducibility and Controls

The evaluation command uses the same fixed initial noise for the base and edited models and restores the random number
generator state after the run.
`seed` controls the noise and stochastic sampling, and `sampling_steps` controls the sampling length.
Record the command, program file, model folder, seed, sampling step count, and tool version with every reported
result.
A no-op control is an apply command with no matched change or a copy of the base model; a random control is an
`add_noise` or random `low_rank_add` program with a recorded seed.
An inference-only control can be built by evaluating the base model with modified generation settings.
Keep the guards enabled and treat untrusted model folders with care, because structure files in a model folder are
Python code fragments.

# References

[1] R. Takehi, J. Teoh, A. Zhang, and O. Khattab, "Sparks of Weight-Space Programming: LLMs Can Natively Read &
Write Neural Network Weights," MIT CSAIL research blog, Nov. 2026. [Online].
Available: https://rikiyat.github.io/blog/weight-space-programming/

[2] B. Türkoğlu, "Weight-Space Programming with Large Language Models: A Survey," preprint, Nov. 2026. [Online].
Available: https://zenodo.org/records/24507411

[3] A. Marasini, B. Khadka, and N. Rahimi, "WeightBench: Evaluating Language Models as Weight-Space Programmers,"
arXiv preprint arXiv:2611.18553, Nov. 2026. [Online]. Available: https://arxiv.org/abs/2611.18553

[4] J. Hu, C. Tang, W. Li, H. Zhu, C.-M. Feng, Q. Zhang, Y. Chen, and M. Hu, "Exploring Weight-Space Programming:
Capabilities, Generalization, and Limitations," arXiv preprint arXiv:2611.09382, Nov. 2026. [Online].
Available: https://arxiv.org/abs/2611.09382

[5] J. Fan et al., "Language Models Can Rewrite Their Own Weights," arXiv preprint arXiv:2611.21885, Nov. 2026.
[Online]. Available: https://arxiv.org/abs/2611.21885

[6] Y. Mehta et al., "Interpretable weight-space programming builds transparent transformers and brain encoding
models," arXiv preprint arXiv:2611.18114, Nov. 2026. [Online]. Available: https://arxiv.org/abs/2611.18114

[7] G. Barmina, A. B. Pirchert, A. B. Núñez, L. G. Poech, and P. Schneider-Kamp, "BrainSurgery: Reproducible and
Flexible Declarative Weight Manipulations for Model Editing and Upcycling," arXiv preprint arXiv:2606.09707, Jun. 2026.
[Online]. Available: https://arxiv.org/abs/2606.09707

[8] G. Ilharco, M. T. Ribeiro, M. Wortsman, S. Gururangan, L. Schmidt, H. Hajishirzi, and A. Farhadi, "Editing Models
with Task Arithmetic," in Proc. Int. Conf. Learn. Represent. (ICLR), 2023. [Online].
Available: https://arxiv.org/abs/2212.04089

[9] H. Orgad, B. Kawar, and Y. Belinkov, "Editing Implicit Assumptions in Text-to-Image Diffusion Models," in Proc.
Int. Conf. Mach. Learn. (ICML), 2023. [Online]. Available: https://arxiv.org/abs/2303.08084

[10] R. Gandikota, H. Orgad, Y. Belinkov, J. Materzyńska, and D. Bau, "Unified Concept Editing in Diffusion Models,"
arXiv preprint arXiv:2308.14761, Aug. 2023. [Online]. Available: https://arxiv.org/abs/2308.14761

[11] K. Meng, D. Bau, A. Andonian, and Y. Belinkov, "Locating and Editing Factual Associations in GPT," in Proc.
Adv. Neural Inf. Process. Syst. (NeurIPS), 2022. [Online]. Available: https://arxiv.org/abs/2202.05262

[12] K. Meng, A. Sen Sharma, A. Andonian, Y. Belinkov, and D. Bau, "Mass-Editing Memory in a Transformer," in Proc.
Int. Conf. Learn. Represent. (ICLR), 2023. [Online]. Available: https://arxiv.org/abs/2210.07229

[13] E. J. Hu, Y. Shen, P. Wallis, Z. Allen-Zhu, Y. Li, S. Wang, L. Wang, and W. Chen, "LoRA: Low-Rank Adaptation of
Large Language Models," in Proc. Int. Conf. Learn. Represent. (ICLR), 2022. [Online].
Available: https://arxiv.org/abs/2106.09685

# Downloaded Reference Files

The following files are stored in `.refs/related-works/wsp/`.

- `2026_Takehi-Etal_weight-space-programming.html`
- `2026_Turkoglu_weight-space-programming-survey.pdf`
- `2026_Marasini-Etal_weightbench.pdf`
- `2026_Hu-Etal_exploring-wsp.pdf`
- `2026_Fan-Etal_self-weight-editing.pdf`
- `2026_Mehta-Etal_iwsp.pdf`
- `2026_Barmina-Etal_brainsurgery.pdf`
- `2022_Ilharco-Etal_task-arithmetic.pdf`
- `2023_Orgad-Etal_time.pdf`
- `2023_Gandikota-Etal_uce.pdf`
- `2022_Meng-Etal_rome.pdf`
- `2022_Meng-Etal_memit.pdf`
- `2021_Hu-Etal_lora.pdf`
