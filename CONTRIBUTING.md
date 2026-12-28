# Contributing to Anahad

Thanks for your interest in improving Anahad! Anahad is a small, open
text-to-speech model for English, Hindi, and Hinglish — the first member of a
planned family of small voice & language models (`anahad.tts` today, with room
for `anahad.stt` and `anahad.llm`).

Contributions of all kinds are welcome: bug reports, documentation, new test
cases, G2P fixes (especially for Hindi), and model/corpus improvements.

## Getting set up

Anahad targets **Python 3.10+**.

```bash
git clone https://github.com/prabhatpankaj/anahad.git
cd anahad

python -m venv .venv
source .venv/bin/activate

# Editable install with the eval extras
pip install -e ".[eval]"
```

Hindi and out-of-vocabulary G2P additionally need the **espeak-ng** system
package (GPL-3.0), installed separately — English does not require it:

```bash
# macOS
brew install espeak-ng
# Debian / Ubuntu
sudo apt-get install espeak-ng
```

## Running the checks

The project uses [`ruff`](https://docs.astral.sh/ruff/) for linting and
[`pytest`](https://docs.pytest.org/) for tests. Both are what CI runs.

```bash
ruff check .          # lint
ruff format .         # (optional) auto-format
pytest -q             # tests — only collects tests/, fast, no torch needed
```

Optionally install the pre-commit hooks so lint runs automatically:

```bash
pip install pre-commit
pre-commit install
```

## Pull requests

- Keep PRs focused — one logical change per PR.
- Make sure `ruff check .` and `pytest -q` pass before pushing.
- Add or update tests for behavior you change, especially G2P rules.
- Describe *why* the change matters, not just what it does.

## A note on licensing

Anahad's code and weights are released under **Apache-2.0** (see `LICENSE` and
`NOTICE`). By contributing you agree your contribution is licensed the same way.

Please do **not** copy code from GPL-licensed projects into this repository.
`espeak-ng` is used only as an optional, unbundled *system* dependency, and the
`reference/` directory (study material) is never redistributed and is excluded
from the package and from CI.

## Reporting bugs and requesting features

Use the GitHub issue templates. For anything security-related, see
[`SECURITY.md`](SECURITY.md) instead of opening a public issue.
