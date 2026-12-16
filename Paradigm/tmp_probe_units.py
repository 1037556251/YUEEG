# -*- coding: utf-8 -*-
import json, numpy as np
from pathlib import Path
BASE = Path(r"E:/bci/YuEEG/Paradigm/data_save/piano_compare")
for rel in ["sgbj1/piano_circles_5.npz", "sgbj1/piano_block_3.npz", "wwx/piano_circles_1.npz", "zdk/piano_circles_11.npz", "sgbj/piano_circles_fbcca_30.npz"]:
    z = np.load(BASE/rel, allow_pickle=True)
    md = json.loads(str(z["metadata_json"]))
    eeg = z["eeg"]
    print("\n", rel)
    print("  dtype", eeg.dtype, "shape", eeg.shape, "fs", z["sample_rate"], "unit", md.get("eeg_unit"))
    print("  std per ch (as stored):", np.round(eeg.std(axis=1)[:3], 8), "median abs:", round(float(np.median(np.abs(eeg))), 8))
    print("  keys:", [k for k in z.keys()])
    print("  raw std:", None if "eeg_raw" not in z else np.round(z["eeg_raw"].std(axis=1)[:3], 8))
