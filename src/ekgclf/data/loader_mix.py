import json
from pathlib import Path
from typing import List, Dict
import numpy as np 

def load_indicies(*json_paths: str) -> List[Dict]:
    items = []
    for p in json_paths:
        with open(p, 'r', encoding="utf-8") as f:
            items.extend(json.load(f))
    return items

def load_npz_items(item: Dict) -> np.ndarray:
    d = np.load(item["npz"])
    return d["signals"].astype(np.float32)
