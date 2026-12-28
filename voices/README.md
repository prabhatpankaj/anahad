# Voices

Model weights are **not** stored in this Git repository (they are large binaries).
They are distributed on Hugging Face:

- **https://huggingface.co/prabhatpankaj/anahad-tts** → `anahad_v0.pt`

## Get the weights

The `anahad-tts` command downloads them automatically on first use. To fetch
manually into this folder:

```bash
python -c "from huggingface_hub import hf_hub_download; \
import shutil, os; \
p = hf_hub_download('prabhatpankaj/anahad-tts', 'anahad_v0.pt'); \
os.makedirs('voices', exist_ok=True); shutil.copy(p, 'voices/anahad_v0.pt')"
```

Then:

```python
from anahad.tts import Anahad, write_wav
tts = Anahad("voices/anahad_v0.pt")
write_wav("out.wav", tts.say("hello, my name is anahad", lang="en"), 24000)
```
