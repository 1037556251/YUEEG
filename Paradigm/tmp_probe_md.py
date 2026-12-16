import json
from pathlib import Path
BASE = Path(r"E:/bci/YuEEG/Paradigm/data_save/piano_compare")
for rel in ["sgbj1/piano_circles_5.npz", "sgbj/piano_circles_fbcca_30.npz"]:
    z = __import__("numpy").load(BASE/rel, allow_pickle=True)
    md = json.loads(str(z["metadata_json"]))
    print("\n==", rel)
    for k in sorted(md):
        v = md[k]
        s = str(v)
        print("  {:28s} {}".format(k, s[:90]))
