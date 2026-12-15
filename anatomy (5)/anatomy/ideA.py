"""
ideA.py - Ide A: 263 pseudo-label DCRL iterasi 2 dipilih dari GABUNGAN skor Stage 1 + skor DCRL iterasi 1.

Dipakai dua cara:
  1) CEK tanpa training (dijalankan langsung):
       python ideA.py --pipeline D:\\PCD\\PCD-KNEE\\hasil_stage1\\pipeline_old --meta D:\\PCD\\PCD-KNEE\\hasil_stage1\\meta
     -> membandingkan grade asli 263 pseudo-label bila dipilih dari: iterasi 1 saja (Belton), Stage 1 saja, gabungan.
  2) Diimpor oleh main_stage2baru.py (--iter2 gabungan) saat main.py Belton meminta 263 pseudo-label.

Aturan pemilihan (ditetapkan di awal, sama untuk semua sumber skor):
  skor per seed j (data train):
     iterasi 1 saja : (w_centre + 2) / 4                      <- persis Belton
     Stage 1 saja   : (centre_mean + 1) / 2                   <- persis Belton
     gabungan       : ( minmax(Stage 1_j) + minmax(iterasi 1_j) ) / 2      (minmax di data train, tanpa label)
  lalu seperti get_pseudo_labels/get_anoms Belton:
     col_j = skor_j / max(skor_j) ; av = rata-rata col ; patokan_j = av tertinggi normal berlabel seed j
     r = min_j col_j / patokan_j ; lolos CLIP (sim < persentil 95 sim normal train_ids) ; ambil N dengan r tertinggi
  (himpunan N teratas menurut r = himpunan yang dihasilkan pencarian margin Belton bila jumlah tepat N tercapai)
"""

import argparse
import os
import re

import numpy as np
import pandas as pd

SEEDS = [1001, 71530, 138647, 875688, 985772, 44, 34, 193, 244959, 8765]   # urutan di utils.py Belton


def nid(x):
    x = str(x).replace('\\', '/')
    return x.split('/')[-2] + '/' + x.split('/')[-1]


def ids_csv(path):
    d = pd.read_csv(path)
    for c in d.columns:
        if d[c].astype(str).str.contains(r'\.png', case=False).any():
            return d[c].map(nid).tolist()
    raise SystemExit('Kolom id (.png) tidak ditemukan di ' + path)


def get_best_epoch(logdir, last_epoch, prefix, metric='ref_centre'):
    """Sama dengan utils.get_best_epoch (versi yang sudah di-patch di folder ss_fewsome)."""
    from scipy.ndimage import uniform_filter1d
    best = {}
    for f in os.listdir(logdir):
        if 'on_test_set' in f or prefix not in f or '_seed_' not in f:
            continue
        logs = pd.read_csv(os.path.join(logdir, f))[metric]
        if len(logs) == 0:
            continue
        seed = f.split('_seed_')[1].split('_')[0]
        if len(logs) > 20:
            dz = np.abs(0 - np.gradient(uniform_filter1d(logs, size=20)))
            m = int(np.where(dz == np.min(dz))[0][0])
            m = min(max(m, 40), len(logs) - 1)
        else:
            m = len(logs) - 1
        best[seed] = m * 10 + (last_epoch[seed] if isinstance(last_epoch, dict) else last_epoch)
    return best


def file_seed(folder, seed, prefix, epoch):
    best = None
    for f in os.listdir(folder):
        m, s = re.search(r'_epoch_(\d+)$', f), re.search(r'_seed_(\d+)_', f)
        if not m or not s or int(s.group(1)) != seed or 'on_test_set' in f or prefix not in f:
            continue
        d = abs(int(m.group(1)) - int(epoch))
        if best is None or d < best[0] or (d == best[0] and int(m.group(1)) > best[2]):
            best = (d, f, int(m.group(1)))
    if best is None:
        raise SystemExit('Tidak ada file skor train untuk seed {} di {}'.format(seed, folder))
    return os.path.join(folder, best[1])


def baca(folder, metric, prefix, epochs):
    """DataFrame (index id): kolom label + skor mentah tiap seed (s_0..s_9, urutan SEEDS)."""
    out = None
    for j, s in enumerate(SEEDS):
        ep = epochs[str(s)] if isinstance(epochs, dict) else epochs
        d = pd.read_csv(file_seed(folder, s, prefix, ep))
        d['id'] = d['id'].map(nid)
        d = d.drop_duplicates('id').set_index('id')
        if out is None:
            out = pd.DataFrame({'label': d['label']})
        out['s_{}'.format(j)] = d[metric]
    return out.dropna()


def pilih(skor, label, meta, n):
    """skor: DataFrame kolom k_0..k_9 (positif). Aturan get_pseudo_labels Belton -> daftar id (urut av menurun)."""
    col = skor / skor.max(axis=0)
    av = col.mean(axis=1)
    pat = []
    for j, s in enumerate(SEEDS):
        ids = [i for i in ids_csv(os.path.join(meta, 'train_seed_{}.csv'.format(s))) if i in col.index]
        pat.append(av.loc[ids].max())
    r = np.min(np.stack([col.iloc[:, j] / pat[j] for j in range(len(SEEDS))]), axis=0)
    r = pd.Series(r, index=col.index)
    sim = pd.read_csv(os.path.join(meta, 'sim_scores.csv'))
    sim['id'] = sim['id'].map(nid)
    sim = sim.drop_duplicates('id').set_index('id')['sim'].reindex(col.index)
    normal = [i for i in ids_csv(os.path.join(meta, 'train_ids.csv')) if i in col.index]
    thr = np.percentile(sim.loc[normal].dropna(), 95)
    kand = r[sim < thr].sort_values(ascending=False)
    sel = list(kand.index[:n])
    margin = float(kand.iloc[min(n, len(kand)) - 1]) if len(kand) else float('nan')
    return sorted(sel, key=lambda i: -av[i]), margin


def sumber(ss_dir, it1_dir, it1_epochs, prefix):
    """Tiga sumber skor (positif) untuk aturan pemilihan + label (hanya untuk laporan)."""
    s1 = baca(ss_dir, 'centre_mean', prefix, 400)
    i1 = baca(it1_dir, 'w_centre', prefix, it1_epochs)
    ids = s1.index.intersection(i1.index)
    s1, i1 = s1.loc[ids], i1.loc[ids]
    k = ['s_{}'.format(j) for j in range(len(SEEDS))]
    mm = lambda d: (d - d.min(axis=0)) / (d.max(axis=0) - d.min(axis=0) + 1e-12)
    return {'iterasi 1 saja (Belton)': (i1[k] + 2) / 4,
            'Stage 1 saja': (s1[k] + 1) / 2,
            'GABUNGAN Stage 1 + iterasi 1': (mm(s1[k]) + mm(i1[k])) / 2 + 1e-6}, s1['label']


def pilih_gabungan(ss_dir, it1_dir, it1_epochs, prefix, meta, n):
    src, _ = sumber(ss_dir, it1_dir, it1_epochs, prefix)
    return pilih(src['GABUNGAN Stage 1 + iterasi 1'], None, meta, n)


def main():
    ap = argparse.ArgumentParser(description='Cek ide A tanpa training: kualitas 263 pseudo-label iterasi 2')
    ap.add_argument('--pipeline', required=True, help='folder run usulan berisi outputs/dfs/ss, dfs/stage2, logs/stage2')
    ap.add_argument('--meta', required=True)
    ap.add_argument('--prefix', default='usulan_')
    ap.add_argument('--n', type=int, default=263)
    ap.add_argument('--out', default='cek_ideA')
    a = ap.parse_args()
    o = os.path.join(a.pipeline, 'outputs')
    ep = get_best_epoch(os.path.join(o, 'logs', 'stage2'), 400, a.prefix)
    if len(ep) < len(SEEDS):
        raise SystemExit('Epoch DCRL iterasi 1 hanya ditemukan untuk {} seed: {}'.format(len(ep), ep))
    src, label = sumber(os.path.join(o, 'dfs', 'ss'), os.path.join(o, 'dfs', 'stage2'), ep, a.prefix)
    os.makedirs(a.out, exist_ok=True)
    lines = []
    log = lambda t='': (print(t), lines.append(t))
    log('=' * 92)
    log('CEK IDE A (tanpa training): {} pseudo-label untuk DCRL iterasi 2'.format(a.n))
    log('run: {} | gambar train: {}'.format(os.path.abspath(a.pipeline), len(label)))
    log('epoch DCRL iterasi 1 (get_best_epoch Belton): {}'.format(ep))
    log('=' * 92)
    log('  {:<32} {:>5} {:>9} {:>7} {:>7}   {}'.format('dipilih dari', 'n', '% KL>=2', '% KL0', '% KL1', 'KL0 KL1 KL2 KL3 KL4'))
    rows = []
    for nama, sk in src.items():
        sel, m = pilih(sk, label, a.meta, a.n)
        g = label.loc[sel].astype(int).values
        c = [int((g == k).sum()) for k in range(5)]
        log('  {:<32} {:>5} {:>9.1f} {:>7.1f} {:>7.1f}   {:>3} {:>3} {:>3} {:>3} {:>3}'.format(
            nama, len(g), 100 * (g >= 2).mean(), 100 * (g == 0).mean(), 100 * (g == 1).mean(), *c))
        rows.append(dict(sumber=nama, n=len(g), pct_kl2plus=100 * (g >= 2).mean(), **{'KL{}'.format(k): c[k] for k in range(5)}))
        pd.DataFrame({'id': sel, 'grade_asli': g}).to_csv(
            os.path.join(a.out, 'pseudo_{}.csv'.format(nama.split(' (')[0].replace(' ', '_').replace('+', ''))), index=False)
    ld = os.path.join(o, 'label_details', 'stage3')
    fs = [f for f in os.listdir(ld) if 'iter2_pseudo_anom_labels' in f and a.prefix in f] if os.path.isdir(ld) else []
    if fs:
        ids = pd.read_csv(os.path.join(ld, sorted(fs)[-1])).iloc[:, -1].map(nid)
        g = label.reindex(ids).dropna().astype(int).values
        c = [int((g == k).sum()) for k in range(5)]
        log('  {:<32} {:>5} {:>9.1f} {:>7.1f} {:>7.1f}   {:>3} {:>3} {:>3} {:>3} {:>3}   <- yang benar-benar dipakai run ini'.format(
            'asli (main.py)', len(g), 100 * (g >= 2).mean(), 100 * (g == 0).mean(), 100 * (g == 1).mean(), *c))
    log('\nIde A layak dijalankan bila baris GABUNGAN lebih murni (% KL>=2 lebih tinggi, KL0-KL1 lebih sedikit)')
    log('daripada "iterasi 1 saja". Grade asli hanya untuk dilaporkan, tidak dipakai untuk memilih.')
    pd.DataFrame(rows).to_csv(os.path.join(a.out, 'cek_ideA.csv'), index=False)
    with open(os.path.join(a.out, 'cek_ideA.txt'), 'w', encoding='utf-8') as fh:
        fh.write('\n'.join(lines) + '\n')
    print('\nTersimpan: ' + os.path.join(a.out, 'cek_ideA.txt'))


if __name__ == '__main__':
    main()
