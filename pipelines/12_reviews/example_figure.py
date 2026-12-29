"""Example-image figure of the paper (seed 43). Run from the repo root on a GPU.

Environment: U = metadata CSV, FIG_SAL = saliency checkpoint, FIG_MODELS = folder with
rev_{white,sanc,asanc}_128_T1000_s43.pth, FIG_OUT = output folder; PYTHONPATH must contain the repo root.
"""
import os, sys
sys.path.insert(0, 'pipelines/12_reviews')
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt, pandas as pd, torch
import adaptive_noise as A, study as S
from sanc.data import make_loader
from sanc.diffusion import DiffusionSchedule
from sanc.metrics import psnr_batch
from sanc.models import load_reverse_model, load_saliency_model
U, SAL, MR, OUT = (os.environ[k] for k in ('U', 'FIG_SAL', 'FIG_MODELS', 'FIG_OUT'))
SIZE, SEED = os.environ.get('SANC_IMAGE_SIZE', '128'), 43
# fixed before looking at any image: per dataset, the test image with the median SANC-minus-white exposure-normalised PSNR (mean of seeds 42-46)
IMAGES = [x.split(':') for x in os.environ.get('FIG_IMAGES',
          'Kvasir-SEG:cju30ajhw09sx0988qyahx9s8.jpg ORIGA:031.png HAM10000:ISIC_0027274.png').split()]
dev = S.device(); df = S.load_metadata(U); test = S.split(df, 'test')
rows = [test[(test.dataset == d) & (test.filename == f)] for d, f in IMAGES]
assert all(len(r) == 1 for r in rows), 'STOP: test image not found'
b = next(iter(make_loader(pd.concat(rows, ignore_index=True), 3)))
low, ref = b['low_light'].to(dev), b['original'].to(dev)
tr = pd.concat([g.sample(min(len(g), 40), random_state=0) for _, g in S.split(df, 'train').groupby('dataset')], ignore_index=True)
print('fitting the gain on', len(tr), 'training images', flush=True)
gains = S.fit_gains(tr)
g = torch.tensor([gains[d] for d in b['dataset']], device=dev).view(-1, 1, 1, 1)
with torch.no_grad():
    M = load_saliency_model(SAL, dev, return_probs=True)(low)
cols = [('Low-light input', low, False), ('Fitted gain', S.gain(low, g), True)]
for noise, label in (('white', 'White noise'), ('sanc', 'SANC'), ('asanc', 'A-SANC')):
    path = f'{MR}/rev_{noise}_{SIZE}_T1000_s{SEED}.pth'
    meta = torch.load(path, map_location='cpu', weights_only=False)['meta']
    assert (meta['noise'], meta['seed']) == (noise, SEED), path
    nf = A.get_noise_fn(noise, meta.get('radius', 'corner'))
    out = S.sample(load_reverse_model(path, dev, verbose=False), low, M, lambda z, MM: nf(z, MM, low), DiffusionSchedule(T=1000, device=dev),
                   n_steps=int(os.environ.get('FIG_STEPS', 50)), eta=1.0, gen=torch.Generator(device=dev).manual_seed(0), clip_x0=True)
    cols.append((label, out, True)); print('sampled', label, flush=True)
cols.append(('Reference', ref, False))
fig, ax = plt.subplots(3, len(cols), figsize=(1.55 * len(cols), 4.95))
for j, (title, im, score) in enumerate(cols):
    p = psnr_batch(S.exposure_normalise(im.clamp(0, 1), ref), ref).cpu() if score else None
    for i in range(3):
        a = ax[i, j]; a.imshow(im[i].clamp(0, 1).permute(1, 2, 0).cpu().numpy()); a.set_xticks([]); a.set_yticks([])
        if score: a.set_xlabel(f'{float(p[i]):.2f} dB', fontsize=7, labelpad=1)
        if i == 0: a.set_title(title, fontsize=8)
        if j == 0: a.set_ylabel(IMAGES[i][0], fontsize=8)
fig.tight_layout(pad=0.3); os.makedirs(OUT, exist_ok=True)
for e in ('pdf', 'png'): fig.savefig(f'{OUT}/qualitative_s43_new.{e}', dpi=200)
print('saved', f'{OUT}/qualitative_s43_new.pdf')
