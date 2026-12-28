# GitCode Actions Workflows (AtomGit Action)

## Overview

This repository runs two complementary CI layers:

| Layer | Runner | Scope |
| --- | --- | --- |
| The polling `.gitcode/pr_ci_bot.py` bot | self-hosted Ascend machine | the authoritative per-PR checks: static, integration (vllm-ascend mypy), binding contract, accuracy — plus the kernel pytest suite (`tests/kernels`) when a `.gitcode` owner or the PR author comments `/pytest` |
| GitCode Actions workflows under `.gitcode/workflows/` | hosted x86 pools (or self-hosted runners once registered) | the hosted subset that needs no Ascend toolchain, e.g. the `smoke` workflow |

Workflow files live under `.gitcode/workflows/` (`*.yml` / `*.yaml` only) and are picked up
from the repository's **default branch** — a workflow file that exists only on a PR branch
never registers, so a new workflow takes effect from the moment its introducing PR merges.

## Triggers

The supported event types and their filters:

| Event | Fires on | Notes |
| --- | --- | --- |
| `push` | branch or tag push | `branches(-ignore)`, `tags(-ignore)`, `paths(-ignore)` filters |
| `pull_request` | PR open / update / reopen / merge / (un)label | default `types: [open, reopen, update]`; runs the **PR's** code with a read-only `ATOMGIT_TOKEN` and no secrets |
| `pull_request_target` | same events | runs the **base branch's** workflow copy with declared permissions and secret access — required for write-back jobs, dangerous with fork PR code |
| `workflow_dispatch` | manual | supports typed `inputs` |
| `schedule` | cron (UTC) | default-branch only |
| `issue_comment` / `pull_request_comment` | comment created/edited/deleted | the latter supports regex `comments:` filters |
| `workflow_call` | called by another workflow | one nesting level max |

Filter semantics: `branches` is a whitelist, `branches-ignore` a blacklist (mutually
exclusive); `**` globs and `!pattern` exclusions are supported. The schema requires at
least one `branches`/`branches-ignore` entry on a `pull_request` trigger — a filterless
form is rejected by the validator. **The branch-matching semantics on PR events is
unverified** (base vs source branch): the official docs state target-branch matching
for `pull_request_comment`'s filter, but no discriminating live test exists for
`pull_request`, and a `branches: [master]` filter under source-branch matching would
silently exclude every fork PR — the zero-runs symptom this repository saw before
switching to the match-all form. `smoke.yml` therefore uses
`branches-ignore: [__never__]`, which is correct under either reading.

## Job structure

`Event → Workflow → Stages (serial) → Jobs (parallel within a stage) → Steps (run | uses)`:

```yaml
name: smoke
on:
  pull_request:
    branches-ignore: [__never__]
  workflow_dispatch:
permissions:
  repository: read
stages:
  smoke:
    name: smoke
    jobs:
      smoke-checks:
        runs-on: ubuntu-latest
        steps:
          - name: checkout the PR
            uses: checkout
          - name: run
            run: echo "hello"
```

A top-level `jobs:` form (no `stages:`) is also valid. Steps use `run:` for shell or
`uses:` for plugins — bare plugin names (`checkout`, `setup-node`, `setup-python`) resolve
from the platform's plugin catalog. Hosted pool labels observed to schedule today:
`default`, `ubuntu-latest` (Ubuntu 24.04 x86_64), `euler-latest` (openEuler x86_64).

## Runtime context

`ATOMGIT_REF`, `ATOMGIT_SHA`, `ATOMGIT_REPOSITORY`, `ATOMGIT_EVENT_NAME`,
`ATOMGIT_WORKFLOW` environment variables, plus the `atomgit.*` expression context (for
example `${{ atomgit.event.pull_request.number }}`) and the `env` / `vars` / `secrets` /
`inputs` variable scopes. `concurrency` is enabled by default and preempts: a new run of
the same event source cancels the superseded one.

## Availability

The pipeline feature is beta-gated: it requires a per-repository enable under
**Project Settings → Basic Settings → Actions permission control** (within the platform's
beta program), and the `workflow_dispatch` path always works once a workflow is
registered. The polling bot above covers every PR regardless.
