# Changelog

## [Unreleased] – SmartAttend-X

### Added
- **Classroom capture**: multi-face attendance from a photo or a camera burst.
  Each face gets PRESENT, NEEDS_REVIEW, FLAGGED or UNKNOWN, with reasons and
  weighted risk signals. Behind `SMARTATTEND_CLASSROOM_CAPTURE`.
- **Faculty review queue**: approve or reject uncertain and flagged records,
  with reviewer, note and audit trail. Behind `SMARTATTEND_REVIEW_QUEUE`.
- `explainable_alerts` table, in the handoff alert format.
- `config.py` with environment-driven settings and a `.env` loader.
- Automated pytest suite in `tests/` (49 tests).

### Changed
- The embedding encryption key comes from `SMARTATTEND_AES_KEY` or a
  generated, git-ignored `instance/aes.key`. Existing data is re-encrypted
  automatically.
- `attendance` gains `reason`, `source` and review columns. They are added in
  place to existing databases.
- Manually marked records are protected from later automatic updates.
- Requirements trimmed to what the app uses. Training and dev tools are in
  separate files.

### Fixed
- Fresh installs crashed: `mediapipe` 0.10.30 removed `mp.solutions`. It is
  now pinned to 0.10.21.
- `.gitignore` did not ignore `.env` (two rules were merged on one line).
- The video feed loop spun a CPU core at 100% while waiting for frames.
- Decrypted embeddings were unpickled without checking their type.
