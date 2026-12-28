# Security Policy

## Supported versions

Anahad is at an early (`v0`) stage. Security fixes are applied to the latest
release on the `main` branch.

| Version | Supported |
| ------- | --------- |
| 0.1.x   | ✅        |

## Reporting a vulnerability

Please **do not** open a public issue for security problems.

Instead, use GitHub's private vulnerability reporting:

1. Go to the repository's **Security** tab.
2. Click **Report a vulnerability**.

This opens a private channel with the maintainers. We will acknowledge your
report, work with you on a fix, and credit you in the release notes unless you
prefer to remain anonymous.

## Scope

Anahad is a text-to-speech library. The most relevant concerns are:

- Processing of **untrusted input text** (G2P / tokenization).
- **Model weights** are downloaded from the Hugging Face Hub
  (`prabhatpankaj/anahad-tts`); report anything that looks like a tampered or
  unexpected artifact.

Please include steps to reproduce and the affected version or commit.
