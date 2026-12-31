# ferrum v0.30.1

Hotfix on top of v0.30.0. No v0.31 (auto-MTP Phase 1-3) changes included.

## Fix

- `redact_secrets` no longer panics when `Bearer ` is followed by a multibyte
  character (e.g. Korean text). The scan advanced one byte and landed inside
  the character, so the next string slice panicked and killed the serving
  process mid-task (harness 502 / BLK harness-error, observed 2027-01-01 on
  PC at step 95). The scan now advances to the next char boundary.
  Regression test added.

## Assets

- `ferrum-0.30.1-x86_64-pc-windows-msvc.exe`
- `ferrum-0.30.1-x86_64-unknown-linux-gnu`
- `SHA256SUMS`
