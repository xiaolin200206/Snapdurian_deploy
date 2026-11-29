"""Compare the training inputs of deployed versions and their re-runs.

Each argument is a training folder written by `dl.py build-train` / `build-swap`
(it contains train.txt, data.yaml, train_kwargs.json), for example on Colab:

    python check_training_inputs.py /content/drive/MyDrive/.../train/v1 \
        /content/drive/MyDrive/.../train/R1_s1 /content/drive/MyDrive/.../train/R1_s2

For every folder it fingerprints the image list, each image file and its YOLO label file
(…/images/x.jpg -> …/labels/x.txt, as Ultralytics reads them), and the training arguments.
Then it compares every folder with the first one and prints what differs.
A deployed version and its re-runs should differ only in `seed` and `name`.
"""
import hashlib, json, sys
from pathlib import Path


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def label_of(img):
    parts = list(img.parts)
    i = len(parts) - 1 - parts[::-1].index('images')
    parts[i] = 'labels'
    return Path(*parts).with_suffix('.txt')


def fingerprint(folder):
    folder = Path(folder)
    imgs = [Path(l.strip()) for l in (folder / 'train.txt').read_text(encoding='utf-8').splitlines() if l.strip()]
    files = {}
    for im in imgs:
        lab = label_of(im)
        files[im.name] = (sha(im) if im.exists() else 'MISSING',
                          sha(lab) if lab.exists() else 'NO_LABEL_FILE')
    kw = json.loads((folder / 'train_kwargs.json').read_text(encoding='utf-8'))
    return {'n': len(imgs), 'files': files, 'kwargs': kw}


def main(folders):
    fps = {Path(f).name: fingerprint(f) for f in folders}
    names = list(fps)
    for n in names:
        fp = fps[n]
        missing = sum(v[0] == 'MISSING' for v in fp['files'].values())
        nolab = sum(v[1] == 'NO_LABEL_FILE' for v in fp['files'].values())
        print(f'{n}: {fp["n"]} images, {missing} image files missing, {nolab} without a label file')
    ref = names[0]
    a = fps[ref]
    for n in names[1:]:
        b = fps[n]
        print(f'\n=== {n} vs {ref}')
        only_a = sorted(set(a['files']) - set(b['files']))
        only_b = sorted(set(b['files']) - set(a['files']))
        both = set(a['files']) & set(b['files'])
        img_diff = sorted(k for k in both if a['files'][k][0] != b['files'][k][0])
        lab_diff = sorted(k for k in both if a['files'][k][1] != b['files'][k][1])
        print(f'images only in {ref}: {len(only_a)}   only in {n}: {len(only_b)}')
        print(f'same name, different image bytes: {len(img_diff)}')
        print(f'same name, different label file: {len(lab_diff)}')
        for k in lab_diff[:20]:
            print('   label differs:', k)
        ka, kb = a['kwargs'], b['kwargs']
        kdiff = {k: (ka.get(k), kb.get(k)) for k in set(ka) | set(kb)
                 if ka.get(k) != kb.get(k) and k not in ('seed', 'name', 'data')}
        print('training arguments that differ (besides seed/name/data):', kdiff or 'none')


if __name__ == '__main__':
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    main(sys.argv[1:])
