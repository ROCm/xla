# Priority rubric for ROCm infra-monitor issues

Used by `prioritize-infra-issues`. Pick exactly one level. Judge by impact
on the nightly signal and on users, not by how easy the fix looks.

## Levels

- **P0 - blocks the nightly, fix now.**
  - The build fails to compile or link, so no tests in that job ran.
  - A config error that stops a whole job before any test runs (an undefined
    `--config`, a bad BUILD file, the `rocm-config` job failing).
  - An infra failure that takes out every job, not one step: the RBE pool or
    registry is down for the whole run, every runner is out of disk.
  - A P1 that has failed on every nightly for 7 or more days.

- **P1 - real regression, fix this week.**
  - A genuine test failure in the main nightly (`single_gpu`, `rocm_cpu`) or
    in JAX upstream: wrong numerics, a crash, an assertion, a hang in the
    code under test.
  - Anything that has failed on 3 or more of the last 7 nightlies, whatever
    its category, unless it is already P0.
  - A node-health finding that takes GPU capacity out of the RBE pool.

- **P2 - important, not urgent.**
  - Sanitizer findings (`asan`, `tsan`): real bugs, but the nightly keeps
    working.
  - A config error limited to one step.
  - A test failure that looks flaky (seen once, passed on the next nightly).
  - A failure that has not reproduced for 3 or more nightlies but is still
    open with a proposed fix nobody has reviewed.

- **P3 - low impact or one-off.**
  - A one-off infra glitch: runner lost, job cancelled, a post-checkout
    cleanup step, a BEP/artifact upload failure, "log unavailable".
  - Anything not seen in the last 7 nightlies with no fix pending.
  - Duplicates of another open issue (the parent carries the priority).

## Tie-breakers

- Recurrence beats a single loud failure: something red every night matters
  more than one dramatic crash that never came back.
- More affected jobs or configs (`therock_release` and `therock_release_bb`,
  `asan` and `tsan`) moves an issue up one level, never more.
- A fix already proposed or a PR already open does not lower the priority:
  the issue stays open until the fix lands.
- Say only what the evidence supports. When unsure between two levels, pick
  the higher one for code failures and the lower one for infra failures.
