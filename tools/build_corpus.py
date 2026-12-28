"""
Build a training corpus for anahad-tts (Phase 5): Piper neural teacher, English + Hindi.

For each sentence: synthesize reference audio with a Piper voice, resample 22050 -> 24000 Hz, extract
the synth-control targets with anahad.tts.analysis, and phoneme IDs with anahad.tts.g2p. Piper is used only as
an AUDIO teacher; phonemes/alignment for training come from our own permissive G2P + MAS, so the shipped
runtime stays espeak-free.

    python tools/build_corpus.py            # builds data/corpus/
"""
from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from anahad.tts import analysis, g2p, synth  # noqa: E402
from anahad.tts import phonemes as ph  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
OUT = os.path.join(ROOT, "data", "corpus")
TEACHERS = os.path.join(ROOT, "data", "teachers")
EN_MODEL = os.path.join(TEACHERS, "en_US-lessac-medium.onnx")
HI_MODEL = os.path.join(TEACHERS, "hi_IN-pratham-medium.onnx")

EN_SENTENCES = [
    "hello", "my name is anahad", "how are you today", "the sun is bright and warm",
    "please speak a little more slowly", "this is a very small voice model", "water is life",
    "open the door and come inside", "i like to read books in the evening", "the sky is clear and blue",
    "good morning everyone", "thank you very much for your help", "where are you going this weekend",
    "the quick brown fox jumps over the lazy dog", "she sells sea shells by the sea shore",
    "we are learning to speak clearly", "time is precious so use it well", "the river flows down to the sea",
    "birds fly high in the open sky", "a tiny model can learn to talk", "please come here right now",
    "i am feeling happy today", "the food on the table is ready", "let us go outside for a walk",
    "numbers letters and simple words", "the train arrives at nine o clock", "he painted the wall bright red",
    "children play in the green park", "the moon shines over the quiet town", "close the window it is cold",
    "my favourite colour is deep blue", "the teacher explained the lesson well", "we watched a movie last night",
    "fresh bread smells wonderful", "the dog ran across the field", "turn left at the next corner",
    "she plays the piano beautifully", "the coffee is hot and strong", "i will call you tomorrow morning",
    "a gentle breeze moved the leaves", "the market opens early on sunday", "please save your work often",
    "the mountain peak was covered in snow", "they built a bridge across the river", "listen carefully to the sound",
    "the garden is full of flowers", "we traveled by bus and by train", "the story had a happy ending",
    "bright stars filled the night sky", "speak softly and clearly please",
    "the old clock on the wall still works", "fresh fruit is good for your health",
    "the engine started with a loud roar", "write your name at the top of the page",
    "the ocean waves crashed on the rocks", "a warm cup of tea in the morning",
    "the library is quiet and peaceful", "they danced all through the night",
    "the little boy lost his red balloon", "clean water is a basic human need",
]
HI_SENTENCES = [
    "नमस्ते", "मेरा नाम अनाहद है", "आप कैसे हैं", "सूरज बहुत तेज़ चमक रहा है",
    "कृपया थोड़ा धीरे बोलिए", "यह एक बहुत छोटा मॉडल है", "पानी ही जीवन है",
    "दरवाज़ा खोलो और अंदर आओ", "मुझे शाम को किताबें पढ़ना पसंद है", "आसमान साफ़ और नीला है",
    "सबको सुप्रभात", "आपकी मदद के लिए बहुत धन्यवाद", "तुम इस हफ़्ते कहाँ जा रहे हो",
    "बिल्ली चटाई पर आराम से बैठी है", "हम साफ़ बोलना सीख रहे हैं", "समय बहुत कीमती है",
    "नदी समुद्र की ओर बहती है", "पक्षी खुले आकाश में ऊँचा उड़ते हैं", "कृपया यहाँ आओ",
    "मैं आज बहुत खुश हूँ", "मेज़ पर खाना तैयार है", "चलो बाहर टहलने चलें",
    "भारत एक बड़ा देश है", "यह बहुत अच्छा काम है", "मैं हिंदी बोलता हूँ",
    "ट्रेन नौ बजे आती है", "बच्चे हरे बगीचे में खेलते हैं", "चाँद शांत शहर पर चमकता है",
    "खिड़की बंद करो ठंड लग रही है", "मेरा पसंदीदा रंग गहरा नीला है", "अध्यापक ने पाठ अच्छे से समझाया",
    "हमने कल रात एक फ़िल्म देखी", "ताज़ी रोटी की खुशबू बहुत अच्छी है", "कुत्ता मैदान में दौड़ा",
    "अगले मोड़ पर बाएँ मुड़ो", "वह पियानो बहुत सुंदर बजाती है", "कॉफ़ी गरम और तेज़ है",
    "मैं तुम्हें कल सुबह फ़ोन करूँगा", "हल्की हवा ने पत्तों को हिलाया", "बाज़ार रविवार को जल्दी खुलता है",
    "कृपया अपना काम बार बार सहेजो", "पहाड़ की चोटी बर्फ़ से ढकी थी", "उन्होंने नदी पर पुल बनाया",
    "आवाज़ को ध्यान से सुनो", "बगीचा फूलों से भरा है", "हमने बस और ट्रेन से यात्रा की",
    "कहानी का अंत सुखद था", "रात के आसमान में तारे चमक रहे थे", "कृपया धीरे और साफ़ बोलो",
    "दीवार पर पुरानी घड़ी अब भी चलती है", "ताज़े फल सेहत के लिए अच्छे हैं",
    "इंजन तेज़ आवाज़ के साथ चालू हुआ", "पन्ने के ऊपर अपना नाम लिखो",
    "समुद्र की लहरें चट्टानों से टकराईं", "सुबह एक गरम चाय का प्याला",
    "पुस्तकालय शांत और सुकून भरा है", "वे पूरी रात नाचते रहे",
    "छोटे लड़के का लाल गुब्बारा खो गया", "साफ़ पानी एक बुनियादी ज़रूरत है",
]


def resample(x: np.ndarray, sr_from: int, sr_to: int) -> np.ndarray:
    if sr_from == sr_to:
        return x
    n_to = int(round(len(x) * sr_to / sr_from))
    return np.interp(np.arange(n_to) / sr_to, np.arange(len(x)) / sr_from, x)


def piper_audio(voice, text: str) -> np.ndarray:
    chunks = list(voice.synthesize(text))
    audio = np.concatenate([c.audio_float_array for c in chunks]).astype(np.float64)
    sr = chunks[0].sample_rate
    audio = resample(audio, sr, synth.SR)
    peak = np.abs(audio).max()
    return audio / peak * 0.95 if peak > 0 else audio


def build():
    from piper import PiperVoice
    os.makedirs(OUT, exist_ok=True)
    index = []
    for lang, modelp, sents in (("en", EN_MODEL, EN_SENTENCES), ("hi", HI_MODEL, HI_SENTENCES)):
        voice = PiperVoice.load(modelp)
        for i, text in enumerate(sents):
            audio = piper_audio(voice, text)
            ctrl = analysis.analyze(audio).astype(np.float32)
            ids = np.array(g2p.text_to_ids(text, lang), dtype=np.int64)
            name = f"{lang}_{i:03d}"
            np.savez(os.path.join(OUT, name + ".npz"), ids=ids, ctrl=ctrl, lang=lang, text=text)
            index.append((name, lang, len(ids), ctrl.shape[0]))
        print(f"{lang}: {len(sents)} utterances via {os.path.basename(modelp)}")
    with open(os.path.join(OUT, "index.tsv"), "w") as f:
        f.write("name\tlang\tn_ids\tn_frames\n")
        for row in index:
            f.write("\t".join(str(x) for x in row) + "\n")
    tot = sum(r[3] for r in index)
    print(f"\nbuilt {len(index)} utterances -> {os.path.relpath(OUT, ROOT)}  "
          f"({tot} frames = {tot*synth.HOP/synth.SR:.0f}s speech, vocab={ph.VOCAB})")


if __name__ == "__main__":
    build()
