"""Anahad TTS — interactive Gradio demo.

Type text, pick a language, and hear it. Weights load once from the Anahad model
repo on Hugging Face.
"""
import gradio as gr
import numpy as np
from huggingface_hub import hf_hub_download

from anahad.tts import Anahad

MODEL_REPO = "prabhatpankaj/anahad-tts"
WEIGHTS = "anahad_v0.pt"

_tts = None


def get_tts():
    global _tts
    if _tts is None:
        ckpt = hf_hub_download(MODEL_REPO, WEIGHTS)
        _tts = Anahad(ckpt, device="cpu")
    return _tts


def synth(text, lang, speed):
    text = (text or "").strip()
    if not text:
        raise gr.Error("Please type some text.")
    wav = get_tts().say(text, lang=lang, speed=float(speed))
    audio = (wav * 32767.0).clip(-32768, 32767).astype(np.int16)
    return (24000, audio)


DESC = """
# 🔊 Anahad TTS

Type text and hear it — **English, Hindi, and code-switched Hinglish**, from a
compact 2.3M-param model distilled from Kokoro-82M and decoded with Vocos.

- Use **mixed / auto** for Hinglish like `मुझे कल office जाना है।`
- [Model](https://huggingface.co/prabhatpankaj/anahad-tts) ·
  [Code](https://github.com/prabhatpankaj/anahad) · Apache-2.0
"""

with gr.Blocks(title="Anahad TTS") as demo:
    gr.Markdown(DESC)
    with gr.Row():
        with gr.Column():
            text = gr.Textbox(label="Text", lines=3,
                              placeholder="Type English, Hindi (Devanagari), or a mix…")
            lang = gr.Dropdown(["en", "hi", "mixed", "auto"], value="auto", label="Language")
            speed = gr.Slider(0.6, 1.5, value=1.0, step=0.05, label="Speed")
            btn = gr.Button("Synthesize", variant="primary")
        with gr.Column():
            out = gr.Audio(label="Output", type="numpy")
    btn.click(synth, inputs=[text, lang, speed], outputs=out)
    text.submit(synth, inputs=[text, lang, speed], outputs=out)
    gr.Examples(
        examples=[
            ["Hello, my name is Anahad. I can speak English, Hindi, and Hinglish.", "en", 1.0],
            ["नमस्ते, मेरा नाम अनाहद है। मैं हिंदी में बात कर सकता हूँ।", "hi", 1.0],
            ["मुझे कल office जाना है और एक presentation भी देनी है।", "mixed", 1.0],
        ],
        inputs=[text, lang, speed],
    )

if __name__ == "__main__":
    demo.launch()
