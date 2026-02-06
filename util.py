from pathlib import Path
import re
import pandas as pd


def normalize_text(text):
    text = text.lower().strip()
    text = re.sub(r"[^a-zåäö0-9\s]", "", text)
    text = re.sub(r"\s+", " ", text)
    
    return text


def tokenize_text(text):
    pattern = r"\w+(?:-\w+)*"

    return re.findall(pattern, text)


def load_pfstar(root: str):
    root_path = Path(root)
    data = []
    for file_path in root_path.glob("**/prompt.txt"):
        wav_path = file_path.parent / "head.wav"
        with open(file_path, "r", encoding="latin-1") as f:
            content = f.read().strip()

            if not content or content == "REFERENS":
                continue

        data.append({
            "wav_path": str(wav_path),
            "prompt": content
        })

    df = pd.DataFrame(data)
    return df
