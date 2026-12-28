# Changelog

All notable changes to this project are documented here.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- Continuous integration (GitHub Actions): `ruff` lint + `pytest` on Python
  3.10 / 3.11 / 3.12.
- Project tooling config in `pyproject.toml` (`ruff`, scoped `pytest` testpaths).
- Community health files: `CONTRIBUTING.md`, `CODE_OF_CONDUCT.md`,
  `SECURITY.md`, issue/PR templates, `CITATION.cff`.
- Pre-commit configuration (`.pre-commit-config.yaml`).

### Fixed
- `pytest` no longer collects the GPL study-only suite under `reference/`;
  only Anahad's own `tests/` run.

## [0.1.0] — 2026-12-28

Initial public release of **Anahad TTS v0** — a small, open text-to-speech
model for English, Hindi, and code-switched Hinglish, and the first member of
the Anahad voice & language AI family.

### Added
- **Acoustic model**: 2.3M-parameter ConvNeXt-1D that maps phonemes to
  Vocos log-mel features, distilled from Kokoro-82M.
- **Vocoder**: Vocos (MIT) iSTFT decoder at 24 kHz.
- **G2P**: English via misaki; Hindi and out-of-vocabulary via espeak-ng
  (optional, unbundled system dependency); per-word script routing for Hinglish
  code-switching.
- **CLI**: `anahad-tts` console script with auto-download of weights from the
  Hugging Face Hub (`prabhatpankaj/anahad-tts`).
- **Python API**: `from anahad.tts import Anahad, write_wav`.
- Family package layout: `anahad` umbrella with `anahad.tts` today and room for
  `anahad.stt` / `anahad.llm`.
- Gradio demo under `demo/` and playable sample clips on the model card.
- Apache-2.0 license for code and weights; `NOTICE` with full attribution.

[Unreleased]: https://github.com/prabhatpankaj/anahad/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/prabhatpankaj/anahad/releases/tag/v0.1.0
