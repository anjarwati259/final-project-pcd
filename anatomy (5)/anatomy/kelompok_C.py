"""
kelompok_C.py - Pembanding dengan ANGGARAN LABEL YANG SAMA dengan usulan (per seed: 30 normal + 30 OA berlabel).

  cnn      : CNN supervised biasa. ResNet-18 pralatih ImageNet, seluruh jaringan dilatih, BCE normal (0) vs OA (1).
  dra_asli : reimplementasi DRA (Ding dkk., CVPR 2022) tanpa komponen anatomi:
             ResNet-18 pralatih ImageNet (dilatih), 4 kepala
               N  normalitas (holistik, global pooling)  -> normal dianggap "kelas positif"
               S  seen      : normal vs OA berlabel           (skor patch, rata-rata top-k)
               P  pseudo    : normal vs anomali CutPaste       (potongan gambar normal ditempel acak)
               R  residual  : |fitur - fitur rata-rata normal acuan| , normal vs (OA berlabel + CutPaste)
             loss deviasi (Pang dkk., 2019) per kepala; skor = S + P + R - N.
Keduanya: gambar ASLI 224 x 224 (tanpa penyejajaran, tanpa potongan, tanpa OA sintetis), seed Belton yang sama,
30 normal = meta/train_seed_<seed>.csv, 30 OA = meta/oa_seed_<seed>.csv (sama persis dengan usulan).
Model dipilih di VAL (AUC_KL tertinggi, dicek berkala), lalu dilaporkan di TEST -> sama dengan prosedur Stage 1 usulan.

Keluaran per model (format sama dengan evaluasi_pipeline.py, jadi bisa langsung dipakai bandingkan_hasil.py):
  <out>/<model>/skor/seed_<s>_{val,test}.csv
  <out>/<model>/hasil/per_seed.csv, ensemble_stage_1_test.csv, ensemble_final_test.csv, ringkasan.csv, ringkasan.txt
  Model ini satu tahap saja; skornya dicatat sebagai "Stage 1" DAN "FINAL" supaya bisa dibandingkan dengan
  Stage 1 usulan maupun FINAL usulan.

  python kelompok_C.py --model cnn
  python kelompok_C.py --model dra_asli
"""

import argparse
import os
import sys
import time

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..'))
sys.path.insert(0, HERE)
from evaluasi_pipeline import METRICS, belton_metrics, bootstrap, norm_id  # noqa: E402

SEEDS = [1001, 138647, 193, 34, 44, 71530, 875688, 8765, 985772, 244959]
MEAN, STD = np.array([0.485, 0.456, 0.406], np.float32), np.array([0.229, 0.224, 0.225], np.float32)


# ----------------------------------------------------------------------------- data
def ids_csv(path):
    d = pd.read_csv(path)
    for c in d.columns:
        if d[c].astype(str).str.contains(r'\.png', case=False).any():
            return d[c].map(norm_id).tolist()
    raise SystemExit('Kolom id (.png) tidak ditemukan di ' + path)


def baca(path, size):
    im = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if im is None:
        raise SystemExit('Gagal membaca ' + path)
    return cv2.resize(im, (size, size), interpolation=cv2.INTER_AREA)


def daftar_split(data, split):
    rows = []
    for g in '01234':
        d = os.path.join(data, split, g)
        for fn in sorted(os.listdir(d)) if os.path.isdir(d) else []:
            if fn.lower().endswith('.png'):
                rows.append((g + '/' + fn, os.path.join(d, fn), int(g)))
    return rows


def ke_tensor(batch_u8):
    x = batch_u8.astype(np.float32) / 255.0
    x = np.repeat(x[:, None], 3, axis=1)
    x = (x - MEAN[None, :, None, None]) / STD[None, :, None, None]
    return torch.from_numpy(x)


def augment(im, rng):
    """flip horizontal, rotasi +-10 derajat, skala 0,9-1,1, kecerahan/kontras +-10 %."""
    s = im.shape[0]
    if rng.random() < 0.5:
        im = im[:, ::-1]
    M = cv2.getRotationMatrix2D((s / 2, s / 2), rng.uniform(-10, 10), rng.uniform(0.9, 1.1))
    im = cv2.warpAffine(np.ascontiguousarray(im), M, (s, s), borderMode=cv2.BORDER_REFLECT)
    im = im.astype(np.float32) * rng.uniform(0.9, 1.1) + rng.uniform(-0.1, 0.1) * 255
    return np.clip(im, 0, 255).astype(np.uint8)


def cutpaste(im, rng):
    """Anomali semu DRA: potongan persegi dari gambar normal ditempel di lokasi lain (sedikit diubah kecerahannya)."""
    s = im.shape[0]
    out = im.copy()
    h, w = int(s * rng.uniform(0.08, 0.25)), int(s * rng.uniform(0.08, 0.25))
    y0, x0 = rng.integers(0, s - h), rng.integers(0, s - w)
    y1, x1 = rng.integers(0, s - h), rng.integers(0, s - w)
    p = im[y0:y0 + h, x0:x0 + w].astype(np.float32) * rng.uniform(0.8, 1.2)
    out[y1:y1 + h, x1:x1 + w] = np.clip(p, 0, 255).astype(np.uint8)
    return out


# ----------------------------------------------------------------------------- model
def resnet18(pretrained=True):
    import torchvision
    try:
        return torchvision.models.resnet18(weights='IMAGENET1K_V1' if pretrained else None)
    except TypeError:
        return torchvision.models.resnet18(pretrained=pretrained)


class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = resnet18()
        self.net.fc = nn.Linear(512, 1)

    def forward(self, x):
        return self.net(x).squeeze(1)


class DRA(nn.Module):
    def __init__(self, topk_frac=0.1):
        super().__init__()
        r = resnet18()
        self.feat = nn.Sequential(r.conv1, r.bn1, r.relu, r.maxpool, r.layer1, r.layer2, r.layer3, r.layer4)
        self.normal = nn.Sequential(nn.Linear(512, 256), nn.ReLU(), nn.Linear(256, 1))
        self.seen = nn.Conv2d(512, 1, 1)
        self.pseudo = nn.Conv2d(512, 1, 1)
        self.resid = nn.Conv2d(512, 1, 1)
        self.topk_frac = topk_frac

    def topk(self, m):
        m = m.flatten(1)
        k = max(1, int(round(self.topk_frac * m.shape[1])))
        return m.topk(k, dim=1).values.mean(1)

    def forward(self, x, ref_feat):
        f = self.feat(x)
        return dict(N=self.normal(f.mean((2, 3))).squeeze(1), S=self.topk(self.seen(f)), P=self.topk(self.pseudo(f)),
                    R=self.topk(self.resid((f - ref_feat).abs())))


def deviation_loss(s, y, a=5.0):
    """Pang dkk. (2019): skor acuan N(0,1); normal didorong ke 0, anomali ke >= a simpangan baku."""
    ref = torch.randn(5000, device=s.device)
    dev = (s - ref.mean()) / ref.std()
    return ((1 - y) * dev.abs() + y * F.relu(a - dev)).mean()


# ----------------------------------------------------------------------------- latih + skor
def auc_kl(score, label):
    return belton_metrics(score, label)['auc_mid']


@torch.no_grad()
def skor_cnn(model, imgs, dev, bs=64):
    model.eval()
    out = [model(ke_tensor(imgs[i:i + bs]).to(dev)).float().cpu().numpy() for i in range(0, len(imgs), bs)]
    return np.concatenate(out)


@torch.no_grad()
def ref_dra(model, normals, dev):
    model.eval()
    return model.feat(ke_tensor(normals).to(dev)).mean(0, keepdim=True)


@torch.no_grad()
def skor_dra(model, imgs, ref, dev, bs=64):
    model.eval()
    out = []
    for i in range(0, len(imgs), bs):
        o = model(ke_tensor(imgs[i:i + bs]).to(dev), ref)
        out.append((o['S'] + o['P'] + o['R'] - o['N']).float().cpu().numpy())
    return np.concatenate(out)


def latih_cnn(nrm, oa, val_x, val_y, a, seed, dev, log):
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    model = CNN().to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=a.lr, weight_decay=1e-4)
    X = np.concatenate([nrm, oa])
    Y = np.array([0] * len(nrm) + [1] * len(oa), np.float32)
    best, best_state, best_ep = -1, None, 0
    for ep in range(1, a.epochs + 1):
        model.train()
        for b in np.array_split(rng.permutation(len(X)), max(1, len(X) // a.batch)):
            xb = ke_tensor(np.stack([augment(X[i], rng) for i in b])).to(dev)
            loss = F.binary_cross_entropy_with_logits(model(xb), torch.from_numpy(Y[b]).to(dev))
            opt.zero_grad()
            loss.backward()
            opt.step()
        if ep % a.eval_every == 0 or ep == a.epochs:
            v = auc_kl(skor_cnn(model, val_x, dev), val_y)
            log('    epoch {:>3}  loss {:.4f}  VAL AUC_KL {:.4f}'.format(ep, loss.item(), v))
            if v > best:
                best, best_ep = v, ep
                best_state = {k: t.detach().cpu().clone() for k, t in model.state_dict().items()}
    model.load_state_dict(best_state)
    return model, dict(terpilih=best_ep, val_auc_kl=best)


def latih_dra(nrm, oa, val_x, val_y, a, seed, dev, log):
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    model = DRA().to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=a.lr_dra, weight_decay=1e-5)
    nN, nA, nP = a.batch_dra // 2, a.batch_dra // 4, a.batch_dra // 4
    best, best_state, best_it = -1, None, 0
    for it in range(1, a.iters + 1):
        model.train()
        n_idx = rng.integers(0, len(nrm), nN)
        a_idx = rng.integers(0, len(oa), nA)
        p_idx = rng.integers(0, len(nrm), nP)
        r_idx = rng.choice(len(nrm), min(a.n_ref, len(nrm)), replace=False)
        xb = np.stack([augment(nrm[i], rng) for i in n_idx] + [augment(oa[i], rng) for i in a_idx] +
                      [cutpaste(augment(nrm[i], rng), rng) for i in p_idx])
        jenis = np.array([0] * nN + [1] * nA + [2] * nP)          # 0 normal, 1 OA berlabel, 2 CutPaste
        with torch.no_grad():
            ref = model.feat(ke_tensor(np.stack([nrm[i] for i in r_idx])).to(dev)).mean(0, keepdim=True)
        o = model(ke_tensor(xb).to(dev), ref)
        j = torch.from_numpy(jenis).to(dev)
        is_n, is_a, is_p = (j == 0), (j == 1), (j == 2)
        loss = (deviation_loss(o['N'], is_n.float()) +                                       # normalitas
                deviation_loss(o['S'][is_n | is_a], is_a[is_n | is_a].float()) +             # seen
                deviation_loss(o['P'][is_n | is_p], is_p[is_n | is_p].float()) +             # pseudo
                deviation_loss(o['R'], (~is_n).float()))                                      # residual
        opt.zero_grad()
        loss.backward()
        opt.step()
        if it % a.eval_every_dra == 0 or it == a.iters:
            v = auc_kl(skor_dra(model, val_x, ref_dra(model, nrm, dev), dev), val_y)
            log('    iterasi {:>4}  loss {:.4f}  VAL AUC_KL {:.4f}'.format(it, loss.item(), v))
            if v > best:
                best, best_it = v, it
                best_state = {k: t.detach().cpu().clone() for k, t in model.state_dict().items()}
    model.load_state_dict(best_state)
    return model, dict(terpilih=best_it, val_auc_kl=best)


# ----------------------------------------------------------------------------- evaluasi (format evaluasi_pipeline.py)
def evaluasi(model_dir, nama, n_boot):
    skor = os.path.join(model_dir, 'skor')
    out = os.path.join(model_dir, 'hasil')
    os.makedirs(out, exist_ok=True)
    rows, frames = [], []
    for s in SEEDS:
        f = os.path.join(skor, 'seed_{}_test.csv'.format(s))
        if not os.path.exists(f):
            continue
        d = pd.read_csv(f).set_index('id')
        frames.append(d)
        m = belton_metrics(d['score'].values, d['label'].values)
        for st in ('Stage 1', 'FINAL'):
            rows.append(dict(stage=st, split='test', seed=s, **m))
    if not frames:
        raise SystemExit('Belum ada skor di ' + skor)
    ids = sorted(set.intersection(*[set(d.index) for d in frames]))
    ens = pd.DataFrame(dict(score=np.mean([d.loc[ids, 'score'].values for d in frames], axis=0),
                            label=frames[0].loc[ids, 'label'].values), index=ids)
    per_seed = pd.DataFrame(rows)
    per_seed.to_csv(os.path.join(out, 'per_seed.csv'), index=False)
    for st in ('stage_1', 'final'):
        ens.to_csv(os.path.join(out, 'ensemble_{}_test.csv'.format(st)), index_label='id')
    em = belton_metrics(ens['score'].values, ens['label'].values)
    b = bootstrap(ens['score'].values, ens['label'].values, n_boot=n_boot)
    d = per_seed[per_seed.stage == 'FINAL']
    ring = []
    for st in ('Stage 1', 'FINAL'):
        ring.append(dict(stage=st, split='test', n_seed=len(d), **{'ens_' + k: v for k, v in em.items()},
                         **{'mean_' + k: d[k].mean() for k, _ in METRICS}, **{'sd_' + k: d[k].std() for k, _ in METRICS}, **b))
    pd.DataFrame(ring).to_csv(os.path.join(out, 'ringkasan.csv'), index=False)
    lines = ['=' * 80, 'KELOMPOK C - {} (30 normal + 30 OA berlabel per seed) - TEST'.format(nama),
             'mean +- SD antar seed | ensemble [CI 95% bootstrap]', '=' * 80, '  {} seed'.format(len(d))]
    for k, lab in METRICS:
        ci = ''
        if k == 'auc_mid':
            ci = '  [{:.3f}-{:.3f}]'.format(b['AUC_KL_lo'], b['AUC_KL_hi'])
        if k == 'spearman':
            ci = '  [{:.3f}-{:.3f}]'.format(b['SRC_lo'], b['SRC_hi'])
        lines.append('  {:<10} {:.4f} +- {:.4f} | {:.4f}{}'.format(lab, d[k].mean(), d[k].std(), em[k], ci))
    info = os.path.join(model_dir, 'pemilihan_val.csv')
    if os.path.exists(info):
        lines.append('\nTitik pelatihan terpilih di VAL per seed:\n' + pd.read_csv(info).to_string(index=False))
    txt = '\n'.join(lines)
    print('\n' + txt)
    with open(os.path.join(out, 'ringkasan.txt'), 'w', encoding='utf-8') as fh:
        fh.write(txt + '\n')
    return out


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description='Kelompok C: pembanding dengan anggaran label sama (30 normal + 30 OA per seed)')
    ap.add_argument('--model', required=True, choices=['cnn', 'dra_asli'])
    ap.add_argument('--data', default=os.path.join(ROOT, 'ss_fewsome', 'data'), help='dataset asli train/val/test/0..4')
    ap.add_argument('--meta', default=os.path.join(ROOT, 'hasil_stage1', 'meta'), help='train_seed_*.csv dan oa_seed_*.csv')
    ap.add_argument('--out', default=os.path.join(ROOT, 'hasil_pembanding', 'kelompok_C'))
    ap.add_argument('--size', type=int, default=224)
    ap.add_argument('--device', default='cuda:0')
    # CNN
    ap.add_argument('--epochs', type=int, default=60)
    ap.add_argument('--batch', type=int, default=16)
    ap.add_argument('--lr', type=float, default=1e-4)
    ap.add_argument('--eval_every', type=int, default=5)
    # DRA (pengaturan bawaan DRA: Adam 2e-4, 30 epoch x 20 langkah = 600 iterasi, 5 normal acuan)
    ap.add_argument('--iters', type=int, default=600)
    ap.add_argument('--batch_dra', type=int, default=32, help='1/2 normal, 1/4 OA berlabel, 1/4 CutPaste')
    ap.add_argument('--lr_dra', type=float, default=2e-4)
    ap.add_argument('--n_ref', type=int, default=5)
    ap.add_argument('--eval_every_dra', type=int, default=50)
    ap.add_argument('--n_boot', type=int, default=1000)
    ap.add_argument('--hanya_evaluasi', type=int, default=0)
    a = ap.parse_args()

    dev = torch.device(a.device if torch.cuda.is_available() or not a.device.startswith('cuda') else 'cpu')
    mdir = os.path.join(a.out, a.model)
    sdir = os.path.join(mdir, 'skor')
    os.makedirs(sdir, exist_ok=True)
    logf = open(os.path.join(mdir, 'log.txt'), 'a', encoding='utf-8')

    def log(t):
        print(t, flush=True)
        logf.write(t + '\n')
        logf.flush()

    if not a.hanya_evaluasi:
        log('\n### {} | device {} | data {}'.format(a.model, dev, a.data))
        val = daftar_split(a.data, 'val')
        test = daftar_split(a.data, 'test')
        if not val or not test:
            raise SystemExit('Folder val/test kosong di ' + a.data)
        log('  memuat {} gambar VAL dan {} gambar TEST ...'.format(len(val), len(test)))
        val_x = np.stack([baca(p, a.size) for _, p, _ in val])
        val_y = np.array([k for _, _, k in val])
        test_x = np.stack([baca(p, a.size) for _, p, _ in test])
        pilih_f = os.path.join(mdir, 'pemilihan_val.csv')
        pilih = pd.read_csv(pilih_f).to_dict('records') if os.path.exists(pilih_f) else []
        for s in SEEDS:
            if os.path.exists(os.path.join(sdir, 'seed_{}_test.csv'.format(s))):
                log('  seed {}: sudah ada, dilewati'.format(s))
                continue
            nid = ids_csv(os.path.join(a.meta, 'train_seed_{}.csv'.format(s)))
            oid = ids_csv(os.path.join(a.meta, 'oa_seed_{}.csv'.format(s)))
            nrm = np.stack([baca(os.path.join(a.data, 'train', *i.split('/')), a.size) for i in nid])
            oa = np.stack([baca(os.path.join(a.data, 'train', *i.split('/')), a.size) for i in oid])
            log('  seed {}: {} normal + {} OA berlabel (KL {})'.format(
                s, len(nrm), len(oa), dict(pd.Series([int(i.split('/')[0]) for i in oid]).value_counts().sort_index())))
            t0 = time.time()
            if a.model == 'cnn':
                model, info = latih_cnn(nrm, oa, val_x, val_y, a, s, dev, log)
                sv, st = skor_cnn(model, val_x, dev), skor_cnn(model, test_x, dev)
            else:
                model, info = latih_dra(nrm, oa, val_x, val_y, a, s, dev, log)
                ref = ref_dra(model, nrm, dev)
                sv, st = skor_dra(model, val_x, ref, dev), skor_dra(model, test_x, ref, dev)
            for sp, rows, sc in (('val', val, sv), ('test', test, st)):
                pd.DataFrame(dict(id=[i for i, _, _ in rows], label=[k for _, _, k in rows], score=sc)).to_csv(
                    os.path.join(sdir, 'seed_{}_{}.csv'.format(s, sp)), index=False)
            m = belton_metrics(st, np.array([k for _, _, k in test]))
            pilih = [r for r in pilih if r['seed'] != s] + [dict(seed=s, **info, test_auc_kl=m['auc_mid'], test_src=m['spearman'])]
            pd.DataFrame(pilih).to_csv(pilih_f, index=False)
            log('  seed {}: terpilih di {} (VAL AUC_KL {:.4f}) -> TEST AUC_KL {:.4f}, SRC {:.4f}  [{:.1f} menit]'.format(
                s, info['terpilih'], info['val_auc_kl'], m['auc_mid'], m['spearman'], (time.time() - t0) / 60))
            del model
            if dev.type == 'cuda':
                torch.cuda.empty_cache()
    evaluasi(mdir, {'cnn': 'CNN supervised (ResNet-18)', 'dra_asli': 'DRA asli (reimplementasi)'}[a.model], a.n_boot)


if __name__ == '__main__':
    main()
