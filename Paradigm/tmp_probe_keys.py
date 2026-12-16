import json, numpy as np
from pathlib import Path
BASE = Path(r"E:/bci/YuEEG/Paradigm/data_save/piano_compare")
z = np.load(BASE/"sgbj1/piano_circles_5.npz", allow_pickle=True)
md = json.loads(str(z["metadata_json"]))
print(sorted(md.keys()))
for k in ("eeg", "eeg_raw", "eeg_unit", "gain", "amplifier", "scale", "resolution_uv"):
    if k in md: print(k, "->", str(md[k])[:120])
