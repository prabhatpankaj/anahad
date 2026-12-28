"""
Synthetic (automatic) evaluation of anahad via round-trip ASR.

For each held-out sentence: synthesize with anahad v3, transcribe with Whisper, and measure error vs the
input text. We run the SAME pipeline on Kokoro (the teacher) so anahad can be read relative to its ceiling,
cancelling out Whisper's own recognition errors. Reports Word Error Rate (WER) and Character Error Rate
(CER, better for Hindi) per language.

    PYTHONPATH=src python tools/eval_tts.py --whisper small
"""
from __future__ import annotations

import argparse
import os
import re
import sys
import unicodedata

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

# held-out test sentences (NOT in the training corpus)
TEST = {
    "en": [
        "the weather is lovely this afternoon",
        "please send me the report by tomorrow",
        "she bought three apples and a loaf of bread",
        "the children are playing in the garden",
        "we watched the sunset from the hill",
        "my brother works at a hospital downtown",
        "the coffee shop closes at nine every night",
        "they travelled across the country by train",
        "a small bird landed on the windowsill",
        "the teacher explained the problem very clearly",
        "could you help me carry these heavy boxes",
        "the movie starts in about twenty minutes",
    ],
    "hi": [
        "आज दोपहर का मौसम बहुत सुहाना है",
        "कृपया मुझे कल तक रिपोर्ट भेज दीजिए",
        "उसने तीन सेब और एक रोटी खरीदी",
        "बच्चे बगीचे में खेल रहे हैं",
        "हमने पहाड़ी से सूरज डूबते देखा",
        "मेरा भाई शहर के अस्पताल में काम करता है",
        "कॉफ़ी की दुकान हर रात नौ बजे बंद होती है",
        "उन्होंने पूरे देश में ट्रेन से यात्रा की",
        "एक छोटी चिड़िया खिड़की पर आ बैठी",
        "अध्यापक ने समस्या बहुत साफ़ समझाई",
        "क्या तुम ये भारी डिब्बे उठाने में मेरी मदद करोगे",
        "फ़िल्म लगभग बीस मिनट में शुरू होती है",
    ],
}


def normalize(text, lang):
    text = unicodedata.normalize("NFC", text).lower().strip()
    if lang == "hi":
        text = text.replace("।", " ")
    text = re.sub(r"[^\w\s\u0900-\u097f]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def _edit(a, b):
    """Levenshtein distance between sequences a and b."""
    m, n = len(a), len(b)
    if m == 0:
        return n
    prev = list(range(n + 1))
    for i in range(1, m + 1):
        cur = [i] + [0] * n
        for j in range(1, n + 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (a[i - 1] != b[j - 1]))
        prev = cur
    return prev[n]


def wer(ref, hyp):
    r, h = ref.split(), hyp.split()
    return _edit(r, h) / max(1, len(r))


def cer(ref, hyp):
    r, h = ref.replace(" ", ""), hyp.replace(" ", "")
    return _edit(r, h) / max(1, len(r))


def main(args):
    import scipy.signal as sps
    import whisper

    from anahad.tts import Anahad

    asr = whisper.load_model(args.whisper)
    tts = Anahad(args.voice)
    engines = {"anahad": lambda t, l: tts.say(t, lang=l)}
    if args.with_kokoro:
        from anahad.tts import kokoro_g2p
        def kok(t, l):
            pipe = kokoro_g2p._pipe(l)
            voice = "af_heart" if l == "en" else "hf_alpha"
            for _, _, a in pipe(t, voice=voice):
                return a.detach().cpu().numpy() if hasattr(a, "detach") else np.asarray(a)
            return np.zeros(2048, np.float32)
        engines["kokoro"] = kok

    def transcribe(wav24, lang):
        wav16 = sps.resample_poly(wav24.astype(np.float64), 16000, 24000).astype(np.float32)
        r = asr.transcribe(wav16, language=lang, fp16=False, temperature=0.0)
        return normalize(r["text"], lang)

    print(f"ASR=whisper-{args.whisper}  voice={os.path.basename(args.voice)}\n")
    results = {}
    for lang, sents in TEST.items():
        for eng, fn in engines.items():
            ws, cs = [], []
            for t in sents:
                ref = normalize(t, lang)
                hyp = transcribe(fn(t, lang), lang)
                ws.append(wer(ref, hyp)); cs.append(cer(ref, hyp))
            results[(lang, eng)] = (float(np.mean(ws)), float(np.mean(cs)))

    print(f"{'lang':6} {'engine':8} {'WER':>7} {'CER':>7}  (n per lang: 12)")
    print("-" * 36)
    for lang in TEST:
        for eng in engines:
            w, c = results[(lang, eng)]
            print(f"{lang:6} {eng:8} {w*100:6.1f}% {c*100:6.1f}%")
    print("\nLower is better. 'kokoro' is the teacher ceiling under the same ASR; the anahad-vs-kokoro gap "
          "is the distillation loss, isolated from Whisper's own errors.")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--whisper", default="small")
    p.add_argument("--voice", default="voices/anahad_v0.pt")
    p.add_argument("--with-kokoro", action="store_true", default=True)
    p.add_argument("--no-kokoro", dest="with_kokoro", action="store_false")
    main(p.parse_args())
