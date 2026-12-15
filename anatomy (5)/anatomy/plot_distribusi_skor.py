"""
Gambar distribusi skor per grade KL pada data TEST: Stage 1 usulan vs CNN supervised vs DRA asli.

TIDAK PERLU RUNNING ULANG. Script ini hanya membaca file skor ensemble yang sudah ada:
    Stage 1 usulan : hasil_stage1/hasil_akhir/stage1/ensemble_test.csv            (dari export_belton.py)
    CNN supervised : hasil_pembanding/kelompok_C/cnn/hasil/ensemble_stage_1_test.csv      (dari kelompok_C.py)
    DRA asli       : hasil_pembanding/kelompok_C/dra_asli/hasil/ensemble_stage_1_test.csv (dari kelompok_C.py)
Ketiganya berisi kolom id, label (grade KL), score; skor sudah rata-rata 10 seed (= nilai ensemble Table 3).

Cara pakai (taruh file ini di folder anatomy/, sejajar Run_all.py):
    python plot_distribusi_skor.py
    python plot_distribusi_skor.py --final 1      # tambah panel pipeline penuh (C1 + C2 FINAL)
Hasil: <root>/gambar_paper/distribusi_skor_per_kl.png (300 dpi) dan .pdf
"""

import argparse
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..'))

# Warna disamakan dengan Fig. 6
WARNA = {
    'Stage 1 usulan': '#E07B1A',
    'CNN supervised': '#2F6DB5',
    'DRA asli': '#2A9D7C',
    'Pipeline penuh (C1 + C2)': '#7A7A7A',
}
# SRC ensemble di Table 3, untuk pengecekan otomatis
SRC_TABLE3 = {'Stage 1 usulan': 0.656, 'CNN supervised': 0.619, 'DRA asli': 0.639, 'Pipeline penuh (C1 + C2)': 0.601}


def baca(path):
    if not os.path.exists(path):
        sys.exit('File tidak ditemukan: {}\nCek lagi argumen folder (--stage1 / --pembanding / --c1c2).'.format(path))
    d = pd.read_csv(path)
    for c in ('id', 'label', 'score'):
        if c not in d.columns:
            sys.exit('Kolom "{}" tidak ada di {} (kolom: {})'.format(c, path, list(d.columns)))
    d['id'] = d['id'].astype(str).str.replace('\\', '/', regex=False).map(lambda s: '/'.join(s.split('/')[-2:]))
    d['kl'] = d['label'].astype(float).astype(int)
    return d[['id', 'kl', 'score']]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage1', default=os.path.join(ROOT, 'hasil_stage1'), help='folder hasil Run_all.py')
    ap.add_argument('--pembanding', default=os.path.join(ROOT, 'hasil_pembanding'), help='folder hasil run_pembanding.py')
    ap.add_argument('--c1c2', default=os.path.join(ROOT, 'hasil_C1C2'), help='folder hasil run_C1C2.py')
    ap.add_argument('--final', type=int, default=0, help='1 = tambah panel pipeline penuh C1 + C2 (FINAL)')
    ap.add_argument('--skala', default='persentil', choices=['persentil', 'asli'])
    ap.add_argument('--out', default=os.path.join(ROOT, 'gambar_paper'))
    a = ap.parse_args()

    files = {
        'Stage 1 usulan': os.path.join(a.stage1, 'hasil_akhir', 'stage1', 'ensemble_test.csv'),
        'CNN supervised': os.path.join(a.pembanding, 'kelompok_C', 'cnn', 'hasil', 'ensemble_stage_1_test.csv'),
        'DRA asli': os.path.join(a.pembanding, 'kelompok_C', 'dra_asli', 'hasil', 'ensemble_stage_1_test.csv'),
    }
    if a.final:
        files['Pipeline penuh (C1 + C2)'] = os.path.join(a.c1c2, 'hasil', 'ensemble_final_test.csv')

    data = {k: baca(f) for k, f in files.items()}
    ids = set.intersection(*[set(d['id']) for d in data.values()])
    print('Gambar TEST yang ada di semua metode: {}'.format(len(ids)))

    print('\nPengecekan terhadap Table 3:')
    print('{:<26}{:>8}{:>10}   median persentil KL0..KL4'.format('Metode', 'SRC', 'Table 3'))
    for k in data:
        d = data[k][data[k]['id'].isin(ids)].copy()
        d['nilai'] = d['score'].rank(pct=True) * 100 if a.skala == 'persentil' else d['score']
        data[k] = d
        rho = spearmanr(d['score'], d['kl']).correlation
        med = [d.loc[d['kl'] == g, 'nilai'].median() for g in range(5)]
        tanda = '' if abs(rho - SRC_TABLE3[k]) < 0.002 else '   <-- BEDA, cek file'
        print('{:<26}{:>8.3f}{:>10.3f}   '.format(k, rho, SRC_TABLE3[k]) + '  '.join('{:5.1f}'.format(m) for m in med) + tanda)

    n = len(data)
    fig, axes = plt.subplots(1, n, figsize=(3.3 * n, 3.3), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, (k, d) in zip(axes, data.items()):
        grup = [d.loc[d['kl'] == g, 'nilai'].values for g in range(5)]
        w = WARNA[k]
        bp = ax.boxplot(grup, positions=range(5), widths=0.6, patch_artist=True, showfliers=False,
                        medianprops=dict(color='black', linewidth=1.2))
        for b in bp['boxes']:
            b.set(facecolor=w, alpha=0.35, edgecolor=w)
        for el in ('whiskers', 'caps'):
            for l in bp[el]:
                l.set(color=w)
        ax.plot(range(5), [np.median(g) for g in grup], color=w, marker='o', markersize=4, linewidth=1.5)
        rho = spearmanr(d['score'], d['kl']).correlation
        ax.set_title('{}\nSRC = {:.3f}'.format(k, rho).replace('.', ','), fontsize=10)
        ax.set_xticks(range(5))
        ax.set_xticklabels(['KL{}'.format(g) for g in range(5)])
        ax.grid(axis='y', alpha=0.3)
        ax.spines[['top', 'right']].set_visible(False)
    axes[0].set_ylabel('Persentil skor (%)' if a.skala == 'persentil' else 'Skor')
    fig.tight_layout()
    os.makedirs(a.out, exist_ok=True)
    base = os.path.join(a.out, 'distribusi_skor_per_kl')
    fig.savefig(base + '.png', dpi=300)
    fig.savefig(base + '.pdf')
    print('\nTersimpan: {}.png dan .pdf'.format(base))


if __name__ == '__main__':
    main()
