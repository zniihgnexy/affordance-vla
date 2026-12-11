# Instructions for coding agents in this repository

Read this file before changing anything here. Part A is the project lead's standing requirement for all
research code (copied verbatim, 2026-11-17). Part B says how this repository meets it today and what is
still open; keep Part B up to date when the structure changes.

---

## Part A — Research Code Maintainability & Experiment Reproducibility Requirements

These requirements apply to all research-related coding agents and are **additional to all existing repository instructions, skills, and coding standards**.

The primary objective is to maintain a research codebase that is **minimal, modular, reusable, experiment-oriented, and reproducible**.

Agents must optimise not only for functional correctness, but also for long-term maintainability, ease of experimentation, and the ability for other agents or researchers to understand and reproduce experimental results.

### 1. Code Simplicity and File Size

- Write concise, readable, and purposeful code. Avoid unnecessary complexity, boilerplate, redundant wrappers, and excessive abstraction.
- **No manually maintained source code file should exceed 500 lines.** When a file would exceed this limit, refactor it into two or more logically cohesive modules.
- Split files according to responsibility, not arbitrarily by line count.
- Each module should have a clear and limited purpose, such as data loading, model definition, training, evaluation, configuration, or experiment execution.
- Prefer small, focused functions and modules over monolithic implementations.
- Do not sacrifice readability, correctness, or experimental transparency merely to reduce the number of lines.
- Avoid creating unnecessary files or abstractions when a simpler structure is sufficient.

### 2. Shared Modules and Code Reusability

**Any functionality that can reasonably be shared across experiments should be implemented once and reused.**

- Identify existing reusable components before writing new code.
- Centralise shared functionality, including data processing, model loading, training loops, evaluation metrics, inference utilities, checkpoint management, and logging.
- Avoid duplicating implementations across experiment-specific scripts.
- Experiment scripts should import and compose shared modules rather than reimplementing existing functionality.
- When multiple experiments require similar code with minor differences, extract the common logic and expose the differences through configurable parameters or small extension functions.
- Maintain a single authoritative implementation for each shared operation.
- Do not introduce complex inheritance structures, excessive conditional branches, or unnecessarily generic frameworks solely to eliminate a few lines of duplication.

**Prefer simple composition and reusable functions over duplicated code or over-engineered abstractions.**

### 3. Configuration-Driven Experiment Design

Experiments should be defined primarily through configuration rather than source-code modification.

- Separate experiment parameters from shared implementation logic.
- Store experiment-specific parameters in dedicated configuration files, such as YAML, TOML, or JSON.
- Parameters may include learning rates, batch sizes, datasets, model variants, random seeds, training schedules, reward settings, checkpoint paths, and evaluation options.
- Use a common base configuration when several experiments share the same settings.
- Express experimental differences as explicit configuration overrides rather than duplicating entire configurations.
- Avoid hardcoding experiment-specific values inside reusable modules.
- Support command-line configuration overrides when practical.
- Keep the configuration inheritance and override mechanism simple, explicit, and predictable.

When two experiments differ only in parameters, they should generally reuse the **same implementation and execution entrypoint**, with separate experiment configurations.

When experiments differ in actual functionality, they should reuse the common implementation while defining only the necessary experiment-specific functions.

### 4. Experiment-Specific Entry Points

Every meaningful training, testing, evaluation, or ablation experiment must have a clearly identifiable and independently executable entrypoint.

- Each experiment must have a straightforward way to execute its complete intended workflow.
- Experiment entrypoints should remain thin and primarily handle configuration loading, orchestration, and calls to reusable modules.
- Keep experiment-specific logic separate from shared functionality.
- If an experiment introduces unique behaviour, implement only that behaviour in the experiment-specific code.
- If multiple experiments share the same execution workflow, use a common runner with different configurations rather than creating redundant scripts.
- Do not require users to manually edit Python source files to switch between experiments.
- Avoid hidden dependencies on execution order, interactive sessions, or undocumented local state.

An experiment should be understandable from its entrypoint, configuration, and directly referenced modules.

### 5. Simple Command-Line Execution

**Every experiment must provide a simple, documented CLI command that reproduces its intended pipeline.**

For example:

- Training: `python -m experiments.train --config configs/experiment_a.yaml`
- Evaluation: `python -m experiments.evaluate --config configs/experiment_a.yaml`
- Ablation: `python -m experiments.train --config configs/ablation_b.yaml`
- Parameter override: `python -m experiments.train --config configs/experiment_a.yaml --learning-rate 1e-5`

These commands are illustrative; agents should adapt them to the actual repository structure.

Requirements:

- Prefer one-command execution whenever feasible.
- Use meaningful, consistent CLI arguments.
- Provide sensible defaults where appropriate.
- Allow experimental configurations to be selected without modifying the implementation.
- Ensure commands work from a clearly documented working directory, preferably the repository root.
- Document necessary prerequisites, including datasets, checkpoints, dependencies, and environment variables.
- Every experiment should have its exact execution command documented alongside its configuration or in an experiment index.

For multi-stage pipelines, provide a simple orchestration entrypoint that invokes the necessary stages in the correct order.

### 6. Reproducibility and Experiment Traceability

Each experiment should be reproducible and traceable to its specific configuration and implementation.

- Make random seeds explicit wherever relevant.
- Record the resolved configuration used for execution, including command-line overrides.
- Record relevant model, dataset, and checkpoint identifiers.
- Organise outputs, checkpoints, logs, and metrics into clearly identifiable experiment directories.
- Avoid silently overwriting results from previous experiments.
- Keep experiment identifiers and output naming consistent.
- Record the code version or Git commit when practical.
- Document non-deterministic operations or environmental limitations that prevent exact reproduction.
- Ensure the same configuration and required inputs can be used to rerun the same experimental procedure, while acknowledging that identical numerical results may depend on hardware and deterministic execution settings.

### 7. Research Repository Organisation

Prefer a structure that separates reusable implementations, experiment definitions, and configurations.

Example:

- `src/` — reusable models, datasets, training, evaluation, and utilities
- `configs/base/` — shared default configurations
- `configs/experiments/` — experiment-specific configurations and overrides
- `experiments/` — lightweight execution entrypoints and unique experimental logic
- `scripts/` — convenience commands and multi-stage pipeline orchestration
- `tests/` — unit tests and lightweight integration checks
- `outputs/` — experiment-specific results and checkpoints
- `README.md` or `EXPERIMENTS.md` — documented commands and experiment index

Adapt this structure to the existing repository instead of introducing unnecessary directories or reorganising working code without a clear benefit.

### 8. Refactoring and Existing Code Maintenance

When modifying or extending an existing research repository:

1. Inspect the current implementation and identify reusable functionality before introducing new code.
2. Prefer extending existing shared modules over duplicating implementations.
3. Refactor repeated experiment logic into shared components when doing so improves clarity.
4. Keep experiment-specific modifications isolated and explicit.
5. Preserve existing experimental behaviour, configuration semantics, checkpoint compatibility, and output formats unless changes are intentionally requested.
6. Avoid broad architectural rewrites when a small refactor is sufficient.
7. Verify that refactoring has not unintentionally changed experiment results or execution behaviour, using appropriate tests or representative comparisons.
8. Update affected experiment commands, configuration files, and documentation whenever execution behaviour changes.

### 9. Agent Implementation Checklist

Before considering any research coding task complete, agents should verify:

- [ ] Code is concise, readable, and free from unnecessary duplication.
- [ ] Every manually maintained source file is within the 500-line limit.
- [ ] Shared functionality is implemented in reusable modules.
- [ ] Experiment-specific parameters are externalised into configurations.
- [ ] Similar experiments reuse the same implementation wherever practical.
- [ ] Each experiment has a clearly identifiable entrypoint or configuration-driven runner.
- [ ] The relevant pipeline can be reproduced using a documented CLI command.
- [ ] Inputs, outputs, checkpoints, and experiment-specific differences are traceable.
- [ ] Existing experiments remain compatible after refactoring.
- [ ] Relevant lightweight tests or execution checks have been performed, or any unverified behaviour is explicitly reported.

**Final principle:**

> A new experiment should ideally require only a new configuration file and a simple execution command. Additional code should be written only when the experiment introduces genuinely new functionality. Shared logic should remain centralised, and experiment-specific differences should always be explicit, minimal, and easy to reproduce.

---

## Part B — How this repository maps onto Part A

| Part A | Here |
| --- | --- |
| `src/` | `affordance_vla/` (plan, heads, training, sim, analysis, legacy) |
| `configs/` | `configs/` (YAML; `base:` names the file a config extends, keys given later win) |
| `experiments/`, `scripts/` | `scripts/<purpose>/` entrypoints; `scripts/local/` for the Mac simulator |
| `outputs/` | `runs/` (on the server a link into the NAS work dir; git-ignored) |
| experiment index | `EXPERIMENTS.md` |

Rules specific to this repository:

- Code is edited and committed on the server working copy (`~/affordance-vla` on estar); a Mac clone pulls.
  Large data, checkpoints and run outputs live on the NAS (`/mnt/nas/xinyizheng/affordance_vla/`), never in git.
- Since 2026-11-24 (project lead): agents run on the Mac and send their commands to the server; training, data
  and experiments stay on the server; the Mac keeps the repository and pulls visualisations and weekly reviews.
  Each issue's code is committed on its own branch (`agent/...`) in its own git worktree on the server and
  pushed; the project lead merges into `main`. Documentation-only work may be written on the Mac task branch.
  Since 2026-11-26 (project lead): the Mac clone is kept in step with both documents and code. After a task is
  accepted, VLA Lead merges its branch into the integration branch `agent/vla-lead/affo-2-docs`, pushes that
  branch and `main` (a fast-forward of `main` to it, never a forced push), fast-forwards the Mac clone's `main`
  and pulls `main` in the server working copy, so GitHub, the Mac and the server hold the same `main`. Task
  branches start from `origin/main`; other agents still do not push `main`.
- One conda environment per project on the Mac (project lead, 2026-11-30): `affordance-vla-sim`, made by
  `envs/local/setup_sim_env.sh` from `envs/local/requirements_sim.txt`. Do not create another env or borrow another
  project's; add packages to that requirements file. Its pins follow the server's simulator env (robosuite 1.4.0 for
  LIBERO-PRO), so a package that conflicts with them is a decision for the project lead, not a second env. Tests and the
  pre-push check on the Mac run in it: `PATH=/opt/anaconda3/envs/affordance-vla-sim/bin:$PATH`.
  The server follows the same rule (project lead, 2026-11-30, answer 24B): its four envs (`starvla`, `robocasa365`,
  `libero`, `hot3d` under `/data/xinyizheng/envs/`) are being merged into one, `affordance-vla`, as far as their
  pins allow (AFFO-33); what cannot be merged is reported to the project lead with the reason. Until that lands,
  use the four as they are, create no new server env, and change no package in them while AFFO-20 uses them.
- Agents do not open MuJoCo viewer windows on the Mac (2026-11-30): it is the project lead's working screen and an
  agent cannot see the window anyway. Checks and notebook cells render offscreen (MuJoCo's own `mujoco.Renderer`,
  plain `python`, no mjpython); commands that open a window are written down for the project lead to run.
- Code that runs only on the Mac (`envs/local/`, `scripts/local/`, notebooks executed on the Mac) may be written, tested
  and committed on the Mac (VLA Lead, 2026-11-30, AFFO-24); parts that run on the server are still written and tested
  in the task's server worktree, and both push the same `agent/...` branch. The platform's baseline commit on a Mac
  task branch (the project lead's uncommitted edits in the Mac clone) is never pushed: branch from `origin/main`.
- GPU work goes through the shared queue (`scripts/server/submit_queue_job.sh`), never started directly.
  Since 2026-11-24 this project uses GPU 0 first (`cards=0`; it was `cards=7` from 2026-11-20 to 2026-11-23)
  and may use priority 164. Since 2026-11-25: when GPU 0 has no room for the job, other cards with room may
  be used, still one card at a time; name the cards that fit in `cards=` (the queue does not follow their order).
- Every refactor of code that produced a reported number is checked against the code before it (same inputs,
  byte-identical logs where the computation is deterministic), as `affordance_vla/sim/episode.py` was.
- Notebooks under `report/` are generated by `scripts/report/build_*.py` and executed before they are committed;
  their media go to the tracked `report/media/`.
- Reporting (since 2026-11-20): one weekly review per Europe/London calendar week (Monday to Sunday),
  `report/<Monday>_weekly_review.ipynb`, built by `scripts/report/build_weekly_<Monday as YYYY_MM_DD>.py`. Within
  the week, newer content replaces older content in the same notebook (a new pipeline figure replaces the old
  one; what changed is recorded once, in the review's change section). Notebooks of single experiments go to
  `report/experiments/` as appendices of their week and are linked from that week's review.
  Since 2026-11-25 the weekly review is the one document the project lead reads: everything explored or run
  in that week is recorded in it; visualisations and pipeline figures come first; a dataset gets a small demo and
  a figure of what it contains; every experiment and demo carries a command that can be copied and run. Each
  task hands in its section as `scripts/report/weekly_<Monday as YYYY_MM_DD>_<topic>.py` with its media under
  `report/media/weekly_<Monday as YYYY_MM_DD>/<topic>/`; one issue assembles and executes the notebook.
  Since 2026-11-30 (project lead, issue AFFO-22, which holds the weekly reports): the review opens with the big
  picture and explains every experiment from the pipeline's point of view (what part of the pipeline it tests,
  what it found, what that means); visualisations and simulator demos come before tables, because the task is
  about actions; each experiment carries a copy-paste command at the test level, one that runs an episode in the
  simulator so the result can be watched; the review and the simulations behind its visualisations are built and
  run on the Mac where possible (training, evaluation and data stay on the server); and the Mac clone matches the
  server's repository apart from large data and models. How the last two are met is set up under AFFO-22.
  Since 2026-12-11 (project lead, recorded on AFFO-22): every notebook update, including one first sent in chat or
  in a comment, is also committed next to the earlier notebooks: the week's review in `report/`, a single
  experiment in `report/experiments/`. An attachment alone is not enough.
  Since 2026-12-11 (project lead, recorded on AFFO-22; visual review standard v1.1 on AFFO-49): in experiment
  records and figures, one example explained clearly and in detail beats many small images side by side. Each
  experiment is told through one example, picked by a rule, step by step along map → record → plan → action →
  outcome. Use a few large figures that can be read at notebook width, each with a caption saying what to look
  at. Overlay group comparisons in one figure. Put the numbers in one table. Thumbnail grids and batches of
  episode pages go to an appendix or a link. A panel without data is left out and named in one line under the
  figure (no "NO DATA" boxes). Before delivery, open every exported figure and check that each sub-figure
  rendered. Comments and chat carry one or two large figures, not a batch.
  Since 2026-12-11 (project lead): the weekly review is what she presents at the group meeting. It is written
  entirely in English, text and figure labels alike, and is visual first. Each experiment's figures sit in that
  experiment's own section, not in an appendix: one screen per section (title, the pipeline link it tests, one or
  two large figures, two to four bullets with numbers). Where the data allow, one example episode runs through
  all sections; for the week of 2026-12-07 it is `M_tall_thin` #000 (AFFO-76).

Still open (2026-11-17): training and evaluation runs are configured through environment variables of
`scripts/vla/run_*_gpu.sh` and `scripts/eval/run_libero_pro_gpu.sh`, documented per run in `EXPERIMENTS.md`, not
yet through `configs/`. Moving them to configuration files needs a check that every past run resolves to the
same command line.
