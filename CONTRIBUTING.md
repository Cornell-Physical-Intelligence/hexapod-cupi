# Contributing

Use [README](README.md) to find the affected package and
[ARCHITECTURE](ARCHITECTURE.md) for its requirements. The team also maintains
[onboarding standards](https://wiki.cornellphysicalintelligence.com/#/page/software-onboarding-repo-standards)
behind Cornell sign-in. Agent constraints live in [AGENTS](AGENTS.md).
If available, use the graphify skill to become acquainted with the codebase/update.
## Environment and review

Use `uv sync --locked` and run Python through `uv run`; do not create separate
pip, conda or venv environments. Add dependencies with `uv add` and commit
`pyproject.toml` with `uv.lock`. You can run CPU tests and the viewer on your
laptop. Follow [SPARK](SPARK.md) for personal worktrees and frozen runs on Spark;
read [OPERATIONS](docs/OPERATIONS.md) before using Isaac.

Name branches `[netid]/[task]`. Submit changes through a PR to `main`, review
the diff and merge after green CI. Use forward commits to preserve published
history. Link the issue when one applies and explain the changed behavior,
validation and remaining limits in the [PR template](.github/pull_request_template.md).
The author must understand submitted code, including agent output.

GitHub requires passing `unit` and `poster` checks from GitHub Actions before
merging to `main`. Branches must be up to date. These requirements also apply
to repository administrators.

## Python style

Use the Ruff version pinned in `pyproject.toml` and `uv.lock`. Ruff formats
maintained Python with four-space indentation, double quotes and a 100-column
wrapping target. It sorts imports and checks syntax, undefined names, unused
imports and variables, and ambiguous variable names. `.editorconfig` sets shared
editor defaults.

Before committing, run:

```sh
uv run ruff check . --fix
uv run ruff format .
```

Review fixes and run the affected tests. CI runs both checks without modifying
files and fails on violations. Do not use unsafe fixes without reviewing their
behavior. Keep a rule suppression local and explain the required exception.

Ruff excludes published evidence, frozen test fixtures and the retained original
`src/locomotion/hexapod/` experiment. Tests bind the retained experiment to its
pinned source. The retired 96-case scorer stays archived in
`configs/source_inventory.json`. Formatting other native runtime files
changes their source hashes and requires fresh standing admission and checkpoint
compatibility evidence before those files can run an admitted checkpoint.

## Code rules

These rules apply to human and agent contributors. They cover the lines that a
change adds or edits; they do not ask for a sweep of old code. "Review" means
that the PR reviewer checks the rule.

1. Comments: write only a docstring that states a public contract, a lint
   suppression where the suppressed rule is wrong for that line, another tool
   directive, a license line, an issue or RFC link for a limit the code cannot
   express, `constraint: <outside rule>` or
   `shortcut: <limit>, <upgrade trigger>`. A file header has at most 10 lines.
   Do not narrate the code. Checked by: review.
2. Prose files: create no `.md`, `.mdx`, notes or plan file, and edit no
   `AGENTS.md`, `CLAUDE.md`, `.claude/` or `.agents/` file, unless the program
   lead approves that path by name. Put plans and notes in the PR description
   or the issue. Checked by: review.
3. Imports: import at module top and create no import cycle. A function-level
   import is only for a slow or optional dependency and carries `constraint:`.
   Checked by: Ruff `E402` and `I` for top-level order; review for the rest.
4. Layout: a feature folder holds its source, its tests and one entry module
   that outside code imports through. An API has one way per task, no required
   call order and no flags that must agree. Checked by: review.
5. Corrections: after a correction from the lead or a reviewer, fix the case
   and report the correction and its outcome in the PR. Add or change a check
   that fails on the mistake: a Ruff rule, a test or a `tools/` check. When no
   check can encode the lesson, declare the reason in the PR. An agent with the
   pstack plugin runs `/pstack:correct` for this step. Checked by: review.
6. Verification: code that promises ordering, retry or state behavior needs a
   TLA+ spec at `<feature>/spec/<name>.tla` with `<name>.cfg`. A mathematical
   claim that holds for every size needs a Lean proof. Each other added or
   changed function needs a generated-input test. Each check fails once on a
   planted bug before you keep it. Checked by: review and the commands that the
   PR lists; CI has no TLA+ or Lean runner today.
7. Tests: a test asserts what a caller can observe. It fails when that behavior
   breaks and passes when only internals change. Deleting or weakening a test
   needs the program lead's approval. Checked by: review.

Rule 1 does not apply to published evidence, frozen test fixtures, the retained
experiment or frozen evidence bytes in a research record under `records/`.
Rule 2 applies to records: a record holds at most one README, by lead approval.

## Results and publication

Keep secrets and full run payloads outside the checkout. You commit an admitted
training dataset under 20 MB with its manifest and review record; its raw native
runs stay outside the checkout. Preserve failed attempts
and immutable checkpoint/manifest bytes. Give new results fresh identities;
bind measurements and videos to the source, model, inputs and checkpoint hash.
Use the recorded 0.040 rad / 20 ms limiter for formal motion comparisons.
Keep measurements with other limiters in separate comparisons.

Publish selected media and small reports under `site/assets/`. Follow
[PROJECT_SITE](docs/PROJECT_SITE.md): add an append-only update record when a
change touches a result, the roadmap or the accepted controller, change the
registry when facts change, and verify the rendered site. CI generates the
source manifest when a change merges; see
[PIPELINE_LINEAGES](docs/PIPELINE_LINEAGES.md). Register new source commands in
`configs/source_inventory.json`.

## Required checks

Run focused tests while editing, then these checks before publication:

```sh
uv sync --locked
uv run ruff check .
uv run ruff format --check .
uv run python -m unittest discover -s src/contracts/tests
uv run python -m unittest discover -s src/navigation/tests
uv run python -m unittest discover -s src/mission/tests
uv run python -m unittest discover -s robot/tests
uv run python -m unittest discover -s src/locomotion/tests
uv run python -m unittest discover -s src/locomotion/amp/tests
uv run python -m unittest discover -s src/locomotion/surrogate/tests
uv run python -m unittest discover -s tests
python3 tools/source_inventory.py check
python3 tools/archive.py check
uv run python -m locomotion.spark.inputs check
uv run python -m locomotion.amp.dataset check
python3 tools/check_pipeline_lineages.py current
python3 tools/project_site.py check --base <integration-base-SHA>
python3 tools/project_site.py build
node site/test_render.mjs
node site/test_code_map.mjs
```

Use the actual integration-base commit for the site check. After asset or viewer
changes, run `npm ci`, `npm run build` and `npm test` from `viewer/` and check the joint
controls in the rendered viewer. Historical Git-object verification is a
separate archive maintenance check. Preserve existing tests and gate values.
