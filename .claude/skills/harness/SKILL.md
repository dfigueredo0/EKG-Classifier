---
name: harness
description: Gate an EKG-Classifier change with `harness run`, the checks in .talos/checks.yaml, and read its verdict. Use before handing back any change, when a check fails, or when the harness reports an infra error.
---

# Harness

`harness run` is the gate: a change is not ready to hand back until it passes. It runs the checks in `.talos/checks.yaml` from the repo root and prints a verdict as YAML on stdout.

## When to run it

- Before you hand a change back: `harness run`, all gated checks.
- While working, one check at a time: `harness run <check>...`, for example `harness run test`.
- `harness list` names the checks. Both `test` (pytest) and `lint` (`ruff check .`) are gated: `harness run` runs them all.

## Reading the verdict

```yaml
verdict: fail
checks:
- name: test
  adapter: command
  status: fail
  duration_s: 8.2
  failures:
  - message: exit code 1
  evidence:
  - kind: log
    path: .talos/runs/<id>/test/command.log
  repro: harness run test
```

- `verdict` is the worst check status. Exit code: `0` pass, `1` fail, `2` error.
- `fail`: the code under test is wrong. Read the `evidence` files (under `.talos/runs/<id>/<check>/`), fix the code, then run `repro`.
- `error`: an infra error. The harness or its environment broke, not your change: a tool that cannot start, a broken `checks.yaml`, or no check run at all. It is not your bug. Don't change code or `.talos/` to make it go away; report it, quoting the `failures` message.
- `skipped`: an ungated check that `harness run` without names left out.
- A check that runs past its `timeout` is a `fail` with `timed out after <n>s`, and `tail.log` holds the last 50 lines.
