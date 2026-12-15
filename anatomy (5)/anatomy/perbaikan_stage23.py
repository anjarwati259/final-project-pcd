"""
perbaikan_stage23.py - Perbaikan Stage 2 dan Stage 3 TANPA training ulang, dari file hasil evaluasi_pipeline.py.

Stage 1 tidak diubah. Semua aturan di bawah DITETAPKAN DI AWAL (tidak ada bobot/ambang yang dicoba-coba di test).

STAGE 3 - aturan skor akhir baru (model DCRL yang sudah dilatih dipakai apa adanya):
  FINAL Belton    : DCRL iterasi 2 + prediktor parah (combine_results Belton)          <- pembanding
  FINAL-S1parah   : sama dengan aturan Belton, tetapi detektor "parah" diganti skor Stage 1
                    (5% skor Stage 1 tertinggi -> 1 + skor Stage 1; sisanya skor DCRL iterasi 2)
  FINAL-fusi      : rata-rata z-score Stage 1 dan DCRL iterasi 2 (bobot sama 50:50)
  z-score dan min-max memakai statistik skor itu sendiri di data yang sama (tanpa label).

STAGE 2 - simulasi cara memilih 30 pseudo-label dari skor Stage 1 data train (tanpa training):
  Belton (atas-30)      : 30 skor tertinggi (inti cara Belton, tanpa syarat 10 seed + CLIP)
  berlapis-N            : dari N skor tertinggi (N = 150, 300, 600, 1000, 1500, 2000), ambil 30 dengan jarak
                          peringkat sama (peringkat 1, ..., N tersebar rata)
  Yang dilihat: % KL>=2 (kemurnian OA) dan sebaran grade. Efeknya pada FINAL baru terlihat
  kalau DCRL dilatih ulang dengan pseudo-label itu.

  python perbaikan_stage23.py --hasil hasil_usulan --out perbaikan_usulan
  python perbaikan_stage23.py --hasil hasil_baseline --out perbaikan_baseline
"""

import argparse
import os
import warnings

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score

METRICS = [('auc_mid', 'AUC_KL'), ('spearman', 'SRC'), ('auc_sev', 'AUC_KL>3'), ('auc', 'AUC KL>0')]


def metrik(score, label):
    score, label = np.asarray(score, float), np.asarray(label)
    out = dict(spearman=float(stats.spearmanr(score, label)[0]))
    for name, pos in (('auc', label > 0), ('auc_mid', label > 1), ('auc_sev', label == 4)):
        out[name] = float(roc_auc_score(pos.astype(int), score)) if 0 < pos.sum() < len(pos) else float('nan')
    return out


def bootstrap(score, label, n_boot, seed=0):
    score, label = np.asarray(score, float), np.asarray(label)
    rng = np.random.RandomState(seed)
    a, s = [], []
    for _ in range(n_boot):
        i = rng.randint(0, len(score), len(score))
        pos = label[i] > 1
        if 0 < pos.sum() < len(i):
            a.append(roc_auc_score(pos, score[i]))
            s.append(stats.spearmanr(score[i], label[i])[0])
    return np.percentile(a, [2.5, 97.5]), np.nanpercentile(s, [2.5, 97.5])


def baca(folder, nama):
    f = os.path.join(folder, 'ensemble_{}.csv'.format(nama))
    if not os.path.exists(f):
        raise SystemExit('File tidak ada: {}  (jalankan evaluasi_pipeline.py dulu)'.format(f))
    return pd.read_csv(f).set_index('id')


z = lambda x: (x - x.mean()) / (x.std() + 1e-12)
mm = lambda x: (x - x.min()) / (x.max() - x.min() + 1e-12)


def main():
    warnings.filterwarnings('ignore')
    ap = argparse.ArgumentParser(description='Perbaikan Stage 2-3 tanpa training ulang')
    ap.add_argument('--hasil', required=True, help='folder keluaran evaluasi_pipeline.py')
    ap.add_argument('--out', required=True)
    ap.add_argument('--n_boot', type=int, default=1000)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    lines = []
    log = lambda t='': (print(t), lines.append(t))
    log('=' * 96)
    log('PERBAIKAN STAGE 2-3 TANPA TRAINING ULANG   (hasil: {})'.format(os.path.abspath(a.hasil)))
    log('=' * 96)

    # ------------------------------------------------------------------ STAGE 3
    s1 = baca(a.hasil, 'stage_1_test')
    it2 = baca(a.hasil, 'stage_3_dcrl_iterasi_2_test')
    fin = baca(a.hasil, 'final_test')
    ids = sorted(set(s1.index) & set(it2.index) & set(fin.index))
    lab = it2.loc[ids, 'label'].values
    S1, D2 = s1.loc[ids, 'score'], it2.loc[ids, 'score']
    sev = mm(S1)
    aturan = {
        'Stage 1 (tetap)': S1.values,
        'DCRL iterasi 2': D2.values,
        'FINAL Belton': fin.loc[ids, 'score'].values,
        'FINAL-S1parah (baru)': np.where(sev > np.percentile(sev, 95), 1 + sev, mm(D2)),
        'FINAL-fusi 50:50 (baru)': ((z(S1) + z(D2)) / 2).values,
    }
    log('\nSTAGE 3 - aturan skor akhir (TEST, ensemble, {} gambar)'.format(len(ids)))
    log('  {:<26} {:>8} {:>8} {:>9} {:>9}   {}'.format('aturan', 'AUC_KL', 'SRC', 'AUC_KL>3', 'AUC KL>0',
                                                     'CI 95% AUC_KL | SRC'))
    rows = []
    for nama, sc in aturan.items():
        m = metrik(sc, lab)
        ca, cs = bootstrap(sc, lab, a.n_boot) if a.n_boot else ([np.nan] * 2, [np.nan] * 2)
        log('  {:<26} {:>8.4f} {:>8.4f} {:>9.4f} {:>9.4f}   [{:.3f}-{:.3f}] | [{:.3f}-{:.3f}]'.format(
            nama, m['auc_mid'], m['spearman'], m['auc_sev'], m['auc'], ca[0], ca[1], cs[0], cs[1]))
        rows.append(dict(bagian='stage3', aturan=nama, **m, ci_auc_lo=ca[0], ci_auc_hi=ca[1], ci_src_lo=cs[0], ci_src_hi=cs[1]))
        pd.DataFrame(dict(id=ids, label=lab, score=sc)).to_csv(
            os.path.join(a.out, 'skor_{}.csv'.format(nama.split(' (')[0].replace(' ', '_').replace(':', '-'))), index=False)

    # ------------------------------------------------------------------ STAGE 2
    tr = baca(a.hasil, 'stage_1_train').sort_values('score', ascending=False)
    kl = tr['label'].astype(int).values
    pilih = {'Belton (atas-30)': np.arange(30)}
    for pool in (150, 300, 600, 1000, 1500, 2000):
        pilih['berlapis-{}'.format(pool)] = np.round(np.linspace(0, pool - 1, 30)).astype(int)
    log('\nSTAGE 2 - simulasi 30 pseudo-label dari skor Stage 1 train ({} gambar, tanpa training)'.format(len(tr)))
    log('  {:<20} {:>9} {:>7}   {}'.format('cara pilih', '% KL>=2', '% KL0', 'KL0 KL1 KL2 KL3 KL4'))
    for nama, idx in pilih.items():
        idx = idx[idx < len(kl)]
        g = kl[idx]
        c = [int((g == k).sum()) for k in range(5)]
        log('  {:<20} {:>9.1f} {:>7.1f}   {:>3} {:>3} {:>3} {:>3} {:>3}'.format(
            nama, 100 * (g >= 2).mean(), 100 * (g == 0).mean(), *c))
        rows.append(dict(bagian='stage2', aturan=nama, pct_kl2plus=100 * (g >= 2).mean(), pct_kl0=100 * (g == 0).mean(),
                         **{'KL{}'.format(k): c[k] for k in range(5)}))
    f = os.path.join(a.hasil, 'pseudo_label.csv')
    if os.path.exists(f):
        p = pd.read_csv(f)
        p = p[p.jenis.str.startswith('iterasi 1')]
        if len(p):
            r = p.iloc[0]
            log('  {:<20} {:>9.1f} {:>7.1f}   {:>3} {:>3} {:>3} {:>3} {:>3}   <- yang benar-benar dipilih main.py'.format(
                'asli (run)', r.pct_kl2plus, r.pct_kl0, *[int(r['KL{}'.format(k)]) for k in range(5)]))
    log('\nCatatan: aturan Stage 3 ditetapkan di awal, tidak dipilih dari hasil test. Simulasi Stage 2 hanya menilai')
    log('kualitas pseudo-label; FINAL dengan pseudo-label baru baru diketahui setelah DCRL dilatih ulang.')
    pd.DataFrame(rows).to_csv(os.path.join(a.out, 'perbaikan.csv'), index=False)
    with open(os.path.join(a.out, 'perbaikan.txt'), 'w', encoding='utf-8') as fh:
        fh.write('\n'.join(lines) + '\n')
    print('\nTersimpan: ' + os.path.join(a.out, 'perbaikan.txt'))


if __name__ == '__main__':
    main()
