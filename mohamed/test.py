import os, re, collections

base = r"C:\Users\moham\Downloads\CVProject\dataset\processed"
pat = re.compile(r"^(\d+)_(\d+)\.(\w+)$")

try:
    from PIL import Image
except ImportError:
    Image = None

exts = collections.Counter()
sizes = collections.Counter()
odd = []

for lm in range(1, 7):
    folder = os.path.join(base, f"landmark_{lm}")
    if not os.path.isdir(folder):
        print(f"landmark_{lm}: FOLDER NOT FOUND")
        continue

    nums, wrong_lm = [], []
    for f in sorted(os.listdir(folder)):
        m = pat.match(f)
        if not m:
            odd.append(f"landmark_{lm}/{f}")
            continue
        if int(m[1]) != lm:
            wrong_lm.append(f)
        nums.append(int(m[2]))
        exts[m[3].lower()] += 1
        if Image:
            with Image.open(os.path.join(folder, f)) as im:
                sizes[im.size] += 1

    nums.sort()
    test = [n for n in nums if n <= 5]
    train = [n for n in nums if n >= 6]
    missing = [n for n in range(1, max(nums) + 1) if n not in nums] if nums else []
    print(f"landmark_{lm}: {len(nums)} photos (test {len(test)}, train {len(train)}), "
          f"max index {max(nums) if nums else None}, missing {missing}, "
          f"prefix mismatch {wrong_lm}")

print("extensions:", dict(exts))
print("unmatched names:", odd)
print("image sizes:", dict(sizes))