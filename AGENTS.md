# Notes for agents working on peasoup

## Commits

- Short. A subject line under about 70 characters, imperative mood. Add a body only when
  the reason is not obvious from the diff, and keep it to a few lines.
- No test logs, benchmark tables or feature tours in commit messages. Those go in the PR
  description or in docs.
- No tool or AI attribution lines of any kind.
- One logical change per commit.

## Branches

- One branch per feature, `feat/<short-name>`.
- Never push to `master` or other shared branches directly, and never force-push.
- Merging is the maintainer's decision.

## Changing behaviour

- New behaviour goes behind a flag that defaults to off. With default flags the candidate
  list must stay identical to the previous build.
- Check that before every commit: run the old and new binaries on the same input in the
  same job and compare the `<candidates>` block of `overview.xml`.
- No backward-compatible aliases for renamed options unless asked.
- XML: append new elements, never reorder or rename existing candidate elements. Record
  every new option under `search_parameters`.
- Options given without the mode they belong to are rejected with an error that names the
  flag to add or remove.

## Terms

- Both harmonic-sum modes are coherent searches. Say "incoherent harmonic sum" and
  "coherent harmonic sum", not "coherent search".
- `--rescore_coherent` re-scores detections from the incoherent sum; `--harmonic_sum
  coherent` finds them with the coherent sum.

## Code

- Device hot loops are single precision. Exact bookkeeping (trial indices, frequencies)
  is integer or host-side double.
- Take the sampling time from the header (double). The copy carried through the pipeline
  is a float.
- Allocate device workspaces once per worker and reuse them.
- Comments say why, not what.

## Testing

- A reference implementation beats a self-consistency test. The coherent harmonic sum is
  checked against CoherentSearch.jl on spectra dumped with `--coherent_sum_dump_fft`
  (`make coherent_harmonic_sum_test`).
- Any test with an injected pulsar uses the inception injector. Inject into a new copy;
  never modify an observation in place.
- Use the fold S/N of an injection as its truth value, not the requested S/N.
- A scheduler reporting success is not a result. Check the output files.

## Building

- Build inside the project container: `make` for `bin/peasoup`. Keep a stock binary in
  every image for comparison.
