"""
rangkum_kurva_label.py - Langkah 3 kurva jumlah label: kumpulkan hasil semua titik ke satu tabel dan satu grafik.

Membaca hasil run_kurva_label.py di <root>/n<K>/ lalu menulis:
  <root>/kurva_label.csv   angka lengkap (TEST; VAL juga untuk metode usulan)
  <root>/kurva_label.txt   tabel ringkas
  <root>/kurva_label.png / .pdf  grafik: AUC_KL, SRC, AUC_KL>3 (ensemble) dan AUC_KL mean +- SD terhadap jumlah label

Skor metode usulan dihitung dengan fungsi yang sama dengan run_ablasi_stage1.py dan export_belton.py
(fusi z-score memory bank k1c + DRA-OA utama, statistik VAL, tanpa label).
Titik yang belum lengkap dilewati dan disebutkan di layar.

Contoh (dari folder anatomy):
    python rangkum_kurva_label.py --root ..\\hasil_label
    python rangkum_kurva_label.py --root ..\\hasil_label --lang en
"""
import argparse
import glob
import os
import re
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

WARNA = {'usulan': '#D55E00', 'cnn': '#0072B2', 'dra_asli': '#009E73'}
PENANDA = {'usulan': 'o', 'cnn': 's', 'dra_asli': '^'}
TXT = {
    'id': dict(usulan='Stage 1 usulan', cnn='CNN supervised', dra_asli='DRA asli',
               x='Jumlah OA berlabel per seed', utama='pengaturan utama',
               auc='AUC$_{KL}$ (ensemble)', src='SRC (ensemble)', sev='AUC$_{KL>3}$ (ensemble)',
               mean='AUC$_{KL}$ (mean ± SD 10 seed)'),
    'en': dict(usulan='Proposed Stage 1', cnn='Supervised CNN', dra_asli='Original DRA',
               x='Labelled OA images per seed', utama='main setting',
               auc='AUC$_{KL}$ (ensemble)', src='SRC (ensemble)', sev='AUC$_{KL>3}$ (ensemble)',
               mean='AUC$_{KL}$ (mean ± SD, 10 seeds)'),
}
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8, 'axes.titlesize': 8,
                     'savefig.dpi': 300, 'pdf.fonttype': 42})


def hasil_usulan(W):
    """Metrik val & test metode usulan untuk satu titik, atau None bila belum lengkap."""
    import run_ablasi_stage1 as RA
    k1, dra = os.path.join(W, 'k1_out', 'seeds'), os.path.join(W, 'k2_out', 'dra')
    if not (os.path.exists(os.path.join(k1, 'keputusan_k1.json')) and
            os.path.exists(os.path.join(dra, 'utama', 'keputusan.json'))):
        return None
    try:
        sc, labs, _ = RA.skor_metode('fusi_utama+k1c', [k1], [dra])
    except (SystemExit, FileNotFoundError, KeyError) as e:
        print('  [!] {}: usulan belum lengkap ({})'.format(os.path.basename(W), e))
        return None
    r = RA.ringkas(sc, labs)
    out = {}
    for sp in ('val', 'test'):
        per, em = r[sp]['per'], r[sp]['ens_m']
        for m, nama in (('auc_mid', 'auc_kl'), ('spearman', 'src'), ('auc_sev', 'auc_kl3'), ('auc', 'auc_kl0')):
            out['{}_{}_mean'.format(sp, nama)] = per[m].mean()
            out['{}_{}_sd'.format(sp, nama)] = per[m].std()
            out['{}_{}_ens'.format(sp, nama)] = em[m]
    return out


def hasil_pembanding(W, model):
    f = os.path.join(W, 'kelompok_C', model, 'hasil', 'ringkasan.csv')
    if not os.path.exists(f):
        return None
    d = pd.read_csv(f)
    d = d[(d['stage'] == 'Stage 1') & (d['split'] == 'test')]
    if d.empty:
        return None
    x = d.iloc[0]
    out = {}
    for m, nama in (('auc_mid', 'auc_kl'), ('spearman', 'src'), ('auc_sev', 'auc_kl3'), ('auc', 'auc_kl0')):
        out['test_{}_mean'.format(nama)] = x['mean_' + m]
        out['test_{}_sd'.format(nama)] = x['sd_' + m]
        out['test_{}_ens'.format(nama)] = x['ens_' + m]
    return out


def main():
    ap = argparse.ArgumentParser(description='Rangkum kurva jumlah label')
    ap.add_argument('--root', required=True, help='folder induk hasil kurva label')
    ap.add_argument('--utama', type=int, default=30, help='jumlah label pengaturan utama (diberi garis)')
    ap.add_argument('--lang', default='id', choices=['id', 'en'])
    a = ap.parse_args()
    t = TXT[a.lang]

    titik = sorted(int(re.findall(r'\d+', os.path.basename(p))[0])
                   for p in glob.glob(os.path.join(a.root, 'n*')) if re.fullmatch(r'n\d+', os.path.basename(p)))
    if not titik:
        raise SystemExit('Tidak ada folder n<K> di ' + a.root)

    rows = []
    for K in titik:
        W = os.path.join(a.root, 'n{}'.format(K))
        for m in ('usulan', 'cnn', 'dra_asli'):
            r = hasil_usulan(W) if m == 'usulan' else hasil_pembanding(W, m)
            if r is None:
                print('  n{:<3} {:<9}: belum ada, dilewati'.format(K, m))
                continue
            rows.append(dict(jumlah_label=K, metode=m, **r))
    if not rows:
        raise SystemExit('Belum ada hasil yang lengkap.')
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(a.root, 'kurva_label.csv'), index=False)

    # ---------------------------------------------------------------- tabel teks
    lines = ['KURVA JUMLAH LABEL - TEST (mean ± SD 10 seed | ensemble)',
             'Bank taji per titik hanya dari OA berlabel titik itu, jadi titik {} BERBEDA dari hasil utama paper.'.format(a.utama),
             '',
             '  {:>5}  {:<16} {:>16} {:>8} {:>8} {:>9}'.format('label', 'metode', 'AUC_KL mean±SD', 'AUC ens', 'SRC ens', 'KL>3 ens')]
    for K in titik:
        for m in ('usulan', 'cnn', 'dra_asli'):
            d = df[(df.jumlah_label == K) & (df.metode == m)]
            if d.empty:
                continue
            x = d.iloc[0]
            lines.append('  {:>5}  {:<16} {:>16} {:>8.4f} {:>8.4f} {:>9.4f}'.format(
                K, t[m], '{:.4f}±{:.4f}'.format(x.test_auc_kl_mean, x.test_auc_kl_sd),
                x.test_auc_kl_ens, x.test_src_ens, x.test_auc_kl3_ens))
        lines.append('')
    # selisih usulan terhadap pembanding di setiap titik
    lines.append('Selisih AUC_KL ensemble (usulan - pembanding):')
    for K in titik:
        u = df[(df.jumlah_label == K) & (df.metode == 'usulan')]
        if u.empty:
            continue
        parts = []
        for m in ('cnn', 'dra_asli'):
            p = df[(df.jumlah_label == K) & (df.metode == m)]
            if not p.empty:
                parts.append('vs {} {:+.4f}'.format(t[m], u.iloc[0].test_auc_kl_ens - p.iloc[0].test_auc_kl_ens))
        lines.append('  {:>5} label: {}'.format(K, ' | '.join(parts) if parts else '-'))
    txt = '\n'.join(lines)
    print('\n' + txt)
    with open(os.path.join(a.root, 'kurva_label.txt'), 'w', encoding='utf-8') as f:
        f.write(txt + '\n')

    # ---------------------------------------------------------------- grafik
    fig, axs = plt.subplots(1, 4, figsize=(11, 2.8))
    panel = [('test_auc_kl_ens', t['auc']), ('test_src_ens', t['src']), ('test_auc_kl3_ens', t['sev'])]
    for ax, (kol, judul) in zip(axs[:3], panel):
        for m in ('usulan', 'cnn', 'dra_asli'):
            d = df[df.metode == m].sort_values('jumlah_label')
            if not d.empty:
                ax.plot(d.jumlah_label, d[kol], marker=PENANDA[m], color=WARNA[m], lw=1.6, ms=5, label=t[m])
        ax.set_title(judul)
    ax = axs[3]
    for j, m in enumerate(('usulan', 'cnn', 'dra_asli')):
        d = df[df.metode == m].sort_values('jumlah_label')
        if not d.empty:
            geser = (j - 1) * 0.012 * (max(titik) - min(titik) + 1)      # sedikit digeser agar error bar tidak menumpuk
            ax.errorbar(d.jumlah_label + geser, d.test_auc_kl_mean, yerr=d.test_auc_kl_sd, marker=PENANDA[m],
                        color=WARNA[m], lw=1.4, ms=4, capsize=2.5, label=t[m])
    ax.set_title(t['mean'])
    for ax in axs:
        ax.set_xticks(titik)
        ax.set_xlabel(t['x'])
        if a.utama in titik:
            ax.axvline(a.utama, color='0.6', ls=':', lw=1)
        ax.grid(axis='y', color='0.9', lw=0.6)
        ax.set_axisbelow(True)
        for s in ('top', 'right'):
            ax.spines[s].set_visible(False)
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc='lower center', ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.06))
    if a.utama in titik:
        axs[0].text(a.utama, axs[0].get_ylim()[1], ' ' + t['utama'], color='0.45', fontsize=6.5, va='top')
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    for ext in ('png', 'pdf'):
        fig.savefig(os.path.join(a.root, 'kurva_label.' + ext), bbox_inches='tight', facecolor='white')
    print('\nTersimpan: {}  (+ .txt, .png, .pdf)'.format(os.path.join(a.root, 'kurva_label.csv')))


if __name__ == '__main__':
    main()
