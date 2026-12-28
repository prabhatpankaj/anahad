# Anahad TTS — interactive demo

A small Gradio app: type text, pick a language (English / Hindi / Hinglish), hear it.
Weights download once from [Hugging Face](https://huggingface.co/prabhatpankaj/anahad-tts).

## Run locally (free)

```bash
pip install git+https://github.com/prabhatpankaj/anahad.git gradio
brew install espeak-ng        # macOS — only needed for Hindi / Hinglish
# sudo apt install espeak-ng  # Debian/Ubuntu

python demo/app.py
```

Then open the local URL Gradio prints (http://127.0.0.1:7860). For a temporary
public link, use `demo.launch(share=True)` in `app.py`.

## Deploy as a Hugging Face Space

The files here (`app.py`, `requirements.txt`, `packages.txt`) are ready to drop
into a Gradio Space. Create a Space with SDK **Gradio**, add a `README.md` with
the Space front-matter (`sdk: gradio`, `app_file: app.py`), and upload these files.

> Note: hosting a Gradio Space on Hugging Face's CPU tier currently requires a
> **PRO** account. Running locally (above) is free.
