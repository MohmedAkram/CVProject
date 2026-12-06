import os, re

BASE = r"C:\Users\moham\Downloads\CVProject\dataset\processed"
PAT = re.compile(r"^(\d+)_(\d+)\.(\w+)$")

def load_split(base=BASE):
    """Returns (train, test), each a list of (path, landmark_label)."""
    train, test = [], []
    for lm in range(1, 7):
        folder = os.path.join(base, f"landmark_{lm}")
        for f in sorted(os.listdir(folder)):
            m = PAT.match(f)
            if not m:
                continue
            item = (os.path.join(folder, f), lm)
            (test if int(m[2]) <= 5 else train).append(item)
    return train, test

if __name__ == "__main__":
    tr, te = load_split()
    print("train:", len(tr), "test:", len(te))