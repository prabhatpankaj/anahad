"""
Build the v2 distillation corpus: Kokoro (neural teacher) -> Vocos log-mel targets + anahad phoneme ids.

For each sentence: synthesize natural speech with Kokoro-82M, extract the 100-bin log-mel that the Vocos
decoder consumes, and the phoneme ids from our own permissive G2P. Kokoro is the teacher (its espeak G2P
is used only at corpus-build time); the shipped runtime stays on anahad's own G2P.

    python tools/build_kokoro_corpus.py                 # -> data/corpus_v2/
"""
from __future__ import annotations

import glob
import os
import sys

# espeak-ng (Homebrew) for Kokoro's Hindi/OOV G2P
os.environ.setdefault("PATH", "/opt/homebrew/bin:" + os.environ.get("PATH", ""))
if "PHONEMIZER_ESPEAK_LIBRARY" not in os.environ:
    for c in glob.glob("/opt/homebrew/Cellar/espeak-ng/*/lib/libespeak-ng.dylib"):
        os.environ["PHONEMIZER_ESPEAK_LIBRARY"] = c
        break

import numpy as np
import torch

# torch 2.16 dropped torch.jit.script attr that curated_transformers decorates with -> passthrough
if not hasattr(torch.jit, "script"):
    torch.jit.script = lambda obj=None, *a, **k: (obj if obj is not None else (lambda f: f))

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from build_corpus import EN_SENTENCES as EN_BASE  # noqa: E402
from build_corpus import HI_SENTENCES as HI_BASE

from anahad.tts import ipa  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
OUT = os.path.join(ROOT, "data", "corpus_v3")
HOP, SR = 256, 24000

EN_EXTRA = [
    "technology is changing the way we live and work", "a cup of tea tastes better in the morning",
    "the children laughed as the puppy chased its tail", "winter nights are long cold and very quiet",
    "she opened the letter with trembling hands", "the old bridge creaked under the heavy truck",
    "music can lift your mood on a difficult day", "we planted tomatoes carrots and fresh green beans",
    "the scientist checked her results one more time", "a soft rain fell gently on the tin roof",
    "he whispered the secret so no one could hear", "the airport was crowded with tired travelers",
    "bright yellow sunflowers turned toward the light", "please remember to lock the door before you leave",
    "the recipe needs two eggs and a cup of flour", "their small boat drifted far out to sea",
    "the museum displayed paintings from many centuries", "a cold wind swept across the empty street",
    "grandmother told us wonderful stories every night", "the engineer solved the problem in an hour",
    "fresh snow covered the hills like a white blanket", "the orchestra tuned their instruments before the show",
    "he counted the coins and put them in a jar", "the lighthouse warned ships away from the rocks",
    "warm sunlight poured through the kitchen window", "she practiced the speech until every word felt right",
    "the busy bees moved from flower to flower", "a gentle melody floated across the quiet lake",
    "the farmer woke before dawn to feed the animals", "curious students asked the teacher many questions",
    "the train rushed through the dark mountain tunnel", "colorful kites danced high above the beach",
    "the baker pulled warm loaves from the oven", "a single candle lit the entire small room",
    "they walked along the shore collecting smooth stones", "the clever fox slipped quietly past the sleeping dog",
    "rain or shine the market opens every morning", "she sketched the mountains in her little notebook",
    "the clock struck twelve and the room fell silent", "a river of cars crawled slowly down the highway",
    "the kitten curled up beside the warm fireplace", "distant thunder rolled across the summer sky",
    "he tightened the last bolt and started the engine", "the library smelled of old paper and quiet afternoons",
    "bright stars appeared one by one in the dark sky", "she poured the batter into the round metal pan",
    "the hikers reached the summit just before sunset", "a friendly voice answered on the second ring",
    "the garden buzzed with life on that warm day", "they shared one umbrella through the sudden storm",
    "the painter mixed blue and white for the sky", "a long train of ants marched across the path",
    "the teacher wrote the answer neatly on the board", "soft waves washed the footprints from the sand",
    "he read the map twice before choosing a road", "the choir sang softly in the candlelit hall",
    "morning fog hid the valley from our view", "she tied the ribbon in a careful little bow",
    "the old radio hummed a familiar quiet tune", "they built a sandcastle near the gentle tide",
]
HI_EXTRA = [
    "तकनीक हमारे जीने और काम करने का तरीका बदल रही है", "सुबह की चाय का स्वाद और भी अच्छा लगता है",
    "बच्चे हँसते रहे जब पिल्ला अपनी पूँछ के पीछे भागा", "सर्दियों की रातें लंबी ठंडी और बहुत शांत होती हैं",
    "उसने काँपते हाथों से चिट्ठी खोली", "पुराना पुल भारी ट्रक के नीचे चरमराया",
    "संगीत मुश्किल दिन में भी मन को हल्का कर देता है", "हमने टमाटर गाजर और ताज़ी हरी फलियाँ लगाईं",
    "वैज्ञानिक ने अपने नतीजे एक बार फिर जाँचे", "हल्की बारिश टिन की छत पर धीरे गिरी",
    "उसने राज़ इतने धीरे कहा कि कोई सुन न सके", "हवाई अड्डा थके हुए यात्रियों से भरा था",
    "चमकीले पीले सूरजमुखी रोशनी की ओर मुड़ गए", "जाने से पहले दरवाज़ा बंद करना याद रखना",
    "इस व्यंजन में दो अंडे और एक कप आटा चाहिए", "उनकी छोटी नाव समुद्र में दूर बह गई",
    "संग्रहालय में कई सदियों की पेंटिंग रखी थीं", "ठंडी हवा सुनसान सड़क पर बह गई",
    "दादी हर रात हमें सुंदर कहानियाँ सुनाती थीं", "इंजीनियर ने एक घंटे में समस्या हल कर दी",
    "ताज़ी बर्फ़ ने पहाड़ियों को सफ़ेद चादर सा ढक दिया", "शो से पहले वाद्यवृंद ने अपने साज़ मिलाए",
    "उसने सिक्के गिनकर एक मर्तबान में रख दिए", "लाइटहाउस ने जहाज़ों को चट्टानों से दूर रखा",
    "गरम धूप रसोई की खिड़की से भीतर आ रही थी", "उसने भाषण तब तक दोहराया जब तक हर शब्द सही न लगा",
    "व्यस्त मधुमक्खियाँ एक फूल से दूसरे फूल पर गईं", "एक मधुर धुन शांत झील पर तैर रही थी",
    "किसान जानवरों को खिलाने के लिए भोर से पहले उठा", "जिज्ञासु छात्रों ने शिक्षक से कई सवाल पूछे",
    "ट्रेन अँधेरी पहाड़ी सुरंग से तेज़ी से गुज़री", "रंग बिरंगी पतंगें समुद्र तट के ऊपर नाचीं",
    "नानबाई ने ओवन से गरम रोटियाँ निकालीं", "एक अकेली मोमबत्ती ने पूरा छोटा कमरा रोशन कर दिया",
    "वे किनारे पर चिकने पत्थर इकट्ठा करते हुए चले", "चालाक लोमड़ी सोते कुत्ते के पास से चुपचाप निकल गई",
    "बारिश हो या धूप बाज़ार हर सुबह खुलता है", "उसने अपनी छोटी कॉपी में पहाड़ों का चित्र बनाया",
    "घड़ी ने बारह बजाए और कमरा खामोश हो गया", "गाड़ियों की कतार राजमार्ग पर धीरे धीरे रेंगती रही",
    "बिल्ली का बच्चा गरम अँगीठी के पास सिमट गया", "दूर की गड़गड़ाहट गर्मियों के आसमान में गूँजी",
    "उसने आखिरी नट कसा और इंजन चालू किया", "पुस्तकालय में पुराने कागज़ और शांत दोपहरों की महक थी",
    "अँधेरे आसमान में एक एक कर तारे दिखने लगे", "उसने गोल धातु के पैन में घोल डाला",
    "पैदल यात्री सूर्यास्त से ठीक पहले चोटी पर पहुँचे", "दूसरी घंटी पर एक मित्रवत आवाज़ ने जवाब दिया",
    "उस गरम दिन बगीचा जीवन से गुलज़ार था", "उन्होंने अचानक आई आँधी में एक ही छाता साझा किया",
    "चित्रकार ने आसमान के लिए नीला और सफ़ेद मिलाया", "चींटियों की लंबी कतार रास्ते के पार चली",
    "शिक्षक ने उत्तर बोर्ड पर साफ़ साफ़ लिखा", "कोमल लहरों ने रेत से पैरों के निशान धो दिए",
    "सड़क चुनने से पहले उसने नक्शा दो बार पढ़ा", "मोमबत्ती की रोशनी वाले हॉल में गायक मंडली ने धीरे गाया",
    "सुबह की धुंध ने घाटी को हमारी नज़र से छिपा लिया", "उसने रिबन को एक सावधान छोटे फूल में बाँधा",
]

# prosody variety (questions / exclamations) so the model learns modulation, not just phonemes
EN_PROSODY = [
    "are you coming to the party tonight?", "what time does the train leave?",
    "how did you learn to paint so well?", "could you please pass me the salt?",
    "wow, that is absolutely incredible!", "watch out, the floor is wet!",
    "where did you put my keys?", "did you finish your homework already?",
    "that was the best meal I have ever had!", "why is the sky so dark today?",
    "can we go to the beach this weekend?", "stop right there, do not move!",
    "is this the way to the station?", "what a beautiful morning it is!",
    "have you ever seen the northern lights?", "please, be careful on the stairs!",
    "who left the front door wide open?", "congratulations, you did a wonderful job!",
    "do you really think it will rain?", "hurry up, we are going to be late!",
]
HI_PROSODY = [
    "क्या तुम आज रात पार्टी में आ रहे हो?", "ट्रेन कितने बजे निकलती है?",
    "तुमने इतनी अच्छी पेंटिंग करना कैसे सीखा?", "क्या आप मुझे नमक दे सकते हैं?",
    "वाह, यह तो बिल्कुल कमाल है!", "सावधान, फ़र्श गीला है!",
    "तुमने मेरी चाबियाँ कहाँ रखीं?", "क्या तुमने अपना काम पूरा कर लिया?",
    "यह अब तक का सबसे अच्छा खाना था!", "आज आसमान इतना काला क्यों है?",
    "क्या हम इस हफ़्ते समुद्र तट पर चलें?", "वहीं रुको, हिलना मत!",
    "क्या यही रास्ता स्टेशन का है?", "कितनी सुंदर सुबह है!",
    "क्या तुमने कभी उत्तरी रोशनी देखी है?", "कृपया, सीढ़ियों पर ध्यान दो!",
    "सामने का दरवाज़ा खुला किसने छोड़ा?", "बधाई हो, तुमने शानदार काम किया!",
    "क्या सच में बारिश होगी?", "जल्दी करो, हमें देर हो जाएगी!",
]


def _load_lines(path):
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as f:
        return [ln.strip() for ln in f if ln.strip()]


def build():
    from kokoro import KPipeline
    from vocos import Vocos
    voc = Vocos.from_pretrained("charactr/vocos-mel-24khz")
    os.makedirs(OUT, exist_ok=True)

    tat = os.path.join(ROOT, "data", "tatoeba")
    en_all = _load_lines(os.path.join(tat, "en_sample.txt")) + EN_BASE + EN_EXTRA + EN_PROSODY
    hi_all = _load_lines(os.path.join(tat, "hi_sample.txt")) + HI_BASE + HI_EXTRA + HI_PROSODY
    # dedupe, preserve order
    en_all = list(dict.fromkeys(en_all))
    hi_all = list(dict.fromkeys(hi_all))
    jobs = [("en", "a", "af_heart", en_all),
            ("hi", "h", "hf_alpha", hi_all)]
    # pass 1: synthesize, capture EXACT Kokoro phonemes + Vocos mel
    utts = []                                               # (name, lang, ps, mel, text)
    for lang, code, voice, sents in jobs:
        pipe = KPipeline(lang_code=code)
        kept = 0
        for i, text in enumerate(sents):
            audio, ps = None, None
            for _, p, a in pipe(text, voice=voice):
                ps = p
                audio = a.detach().cpu().numpy() if hasattr(a, "detach") else np.asarray(a)
                break
            if audio is None or ps is None or len(audio) < HOP * 4:
                continue
            yt = torch.tensor(audio, dtype=torch.float32).unsqueeze(0)
            with torch.no_grad():
                mel = voc.feature_extractor(yt).squeeze(0).T.contiguous().numpy().astype(np.float32)
            if mel.shape[0] < len(ipa.tokenize(ps)) + 2:    # need >=1 frame/token for MAS
                continue
            utts.append((f"{lang}_{i:03d}", lang, ps, mel, text))
            kept += 1
        print(f"{lang}: {kept}/{len(sents)} utterances (voice {voice})")

    # build shared IPA vocab from all phoneme strings, then write
    vocab = ipa.build_vocab([u[2] for u in utts])
    ipa.save_vocab(os.path.join(OUT, "_vocab.json"), vocab)
    index = []
    for name, lang, ps, mel, text in utts:
        ids = np.array(ipa.encode(ps, vocab), dtype=np.int64)
        np.savez(os.path.join(OUT, name + ".npz"), ids=ids, mel=mel, lang=lang, text=text, ps=ps)
        index.append((name, lang, len(ids), mel.shape[0]))

    allm = np.concatenate([u[3] for u in utts], 0)
    mean = allm.mean(0).astype(np.float32)
    std = (allm.std(0) + 1e-5).astype(np.float32)
    np.savez(os.path.join(OUT, "_stats.npz"), mel_mean=mean, mel_std=std)
    with open(os.path.join(OUT, "index.tsv"), "w") as f:
        f.write("name\tlang\tn_ids\tn_frames\n")
        for r in index:
            f.write("\t".join(str(x) for x in r) + "\n")
    tot = sum(r[3] for r in index)
    print(f"\nbuilt {len(index)} utterances -> data/corpus_v3  "
          f"({tot} frames = {tot*HOP/SR:.0f}s speech, mel=100, vocab={len(vocab)} IPA symbols)")


if __name__ == "__main__":
    build()
