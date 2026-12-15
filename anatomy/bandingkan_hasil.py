"""
bandingkan_hasil.py - Bandingkan hasil metode usulan dengan baseline Belton, stage demi stage.

Input: dua folder keluaran evaluasi_pipeline.py (masing-masing berisi per_seed.csv dan ensemble_<stage>_test.csv).
  --baseline  mis. D:\\PCD\\SS-FewSOME...\\ss_fewsome\\hasil_baseline
  --usulan    mis. D:\\PCD\\...\\hasil_stage1\\hasil_akhir\\stage1_3

Yang dihitung (hanya data TEST):
  * mean +- SD antar seed dan skor ensemble untuk kedua metode, lalu selisihnya (usulan - baseline)
  * uji t berpasangan per seed (seed yang sama di kedua metode)
  * bootstrap berpasangan pada gambar test yang sama -> CI 95% selisih ensemble AUC_KL dan SRC + p-value
Stage yang belum ada di salah satu folder dilewati (misalnya Stage 3 baseline yang belum selesai).

  python bandingkan_hasil.py --baseline hasil_baseline --usulan ..\\hasil_stage1\\hasil_akhir\\stage1_3 --out perbandingan
"""

import argparse
import os
import warnings

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score

STAGES = ['Stage 1', 'Stage 3 DCRL iterasi 1', 'Stage 3 DCRL iterasi 2', 'Prediktor parah', 'FINAL']
METRICS = [('auc_mid', 'AUC_KL'), ('spearman', 'SRC'), ('auc_sev', 'AUC_KL>3'), ('auc', 'AUC KL>0')]


def metrik(score, label):
    score, label = np.asarray(score, float), np.asarray(label)
    out = dict(spearman=float(stats.spearmanr(score, label)[0]))
    for name, pos in (('auc', label > 0), ('auc_mid', label > 1), ('auc_sev', label == 4)):
        out[name] = float(roc_auc_score(pos.astype(int), score)) if 0 < pos.sum() < len(pos) else float('nan')
    return out


def ens_file(folder, stage):
    f = os.path.join(folder, 'ensemble_{}_test.csv'.format(stage.replace(' ', '_').lower()))
    return pd.read_csv(f).set_index('id') if os.path.exists(f) else None


def paired_bootstrap(eb, eu, n_boot, seed=0):
    """Ambil ulang gambar test yang sama untuk kedua metode; selisih = usulan - baseline."""
    ids = sorted(set(eb.index) & set(eu.index))
    sb, su, lab = eb.loc[ids, 'score'].values, eu.loc[ids, 'score'].values, eb.loc[ids, 'label'].values
    rng = np.random.RandomState(seed)
    d = {'auc_mid': [], 'spearman': []}
    for _ in range(n_boot):
        i = rng.randint(0, len(ids), len(ids))
        pos = lab[i] > 1
        if not 0 < pos.sum() < len(i):
            continue
        d['auc_mid'].append(roc_auc_score(pos, su[i]) - roc_auc_score(pos, sb[i]))
        d['spearman'].append(stats.spearmanr(su[i], lab[i])[0] - stats.spearmanr(sb[i], lab[i])[0])
    out = {}
    for k, v in d.items():
        v = np.asarray(v)
        p = 2 * min((v <= 0).mean(), (v >= 0).mean())          # dua sisi: seberapa sering selisih berganti tanda
        out[k] = (np.percentile(v, 2.5), np.percentile(v, 97.5), min(1.0, p))
    return out, len(ids)


def main():
    warnings.filterwarnings('ignore')
    ap = argparse.ArgumentParser(description='Bandingkan metode usulan dengan baseline Belton per stage (TEST)')
    ap.add_argument('--baseline', required=True, help='folder hasil evaluasi_pipeline.py untuk Belton')
    ap.add_argument('--usulan', required=True, help='folder hasil evaluasi_pipeline.py untuk metode usulan')
    ap.add_argument('--out', default='perbandingan')
    ap.add_argument('--n_boot', type=int, default=2000)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    pb = pd.read_csv(os.path.join(a.baseline, 'per_seed.csv'))
    pu = pd.read_csv(os.path.join(a.usulan, 'per_seed.csv'))
    pb, pu = pb[pb.split == 'test'], pu[pu.split == 'test']

    lines, rows = [], []
    log = lambda t='': (print(t), lines.append(t))
    log('=' * 108)
    log('PERBANDINGAN METODE USULAN vs BASELINE BELTON (data TEST)')
    log('baseline: {}'.format(os.path.abspath(a.baseline)))
    log('usulan  : {}'.format(os.path.abspath(a.usulan)))
    log('mean +- SD antar seed | ensemble.  Selisih = usulan - baseline.')
    log('=' * 108)
    for st in STAGES:
        db, du = pb[pb.stage == st], pu[pu.stage == st]
        eb, eu = ens_file(a.baseline, st), ens_file(a.usulan, st)
        if not len(db) or not len(du) or eb is None or eu is None:
            log('\n{}: dilewati (belum ada di {})'.format(
                st, ' dan '.join(n for n, d in (('baseline', db), ('usulan', du)) if not len(d)) or 'file ensemble'))
            continue
        seeds = sorted(set(db.seed) & set(du.seed))
        mb, mu = metrik(eb['score'], eb['label']), metrik(eu['score'], eu['label'])
        boot, n_img = paired_bootstrap(eb, eu, a.n_boot)
        log('\n{}   ({} seed berpasangan, {} gambar test)'.format(st, len(seeds), n_img))
        log('  {:<10} {:>27} {:>27} {:>14} {:>12}   {}'.format('metrik', 'baseline', 'usulan', 'selisih ens.',
                                                               'p (uji t)', 'CI 95% selisih [p bootstrap]'))
        for k, lab in METRICS:
            xb = db.set_index('seed').loc[seeds, k].values
            xu = du.set_index('seed').loc[seeds, k].values
            p_t = stats.ttest_rel(xu, xb).pvalue if len(seeds) > 1 else float('nan')
            ci = ''
            if k in boot:
                lo, hi, p_b = boot[k]
                ci = '[{:+.3f} .. {:+.3f}]  p={:.4f}'.format(lo, hi, p_b)
            log('  {:<10} {:>27} {:>27} {:>+14.4f} {:>12.4f}   {}'.format(
                lab, '{:.4f} +- {:.4f} | {:.4f}'.format(xb.mean(), xb.std(ddof=1), mb[k]),
                '{:.4f} +- {:.4f} | {:.4f}'.format(xu.mean(), xu.std(ddof=1), mu[k]), mu[k] - mb[k], p_t, ci))
            rows.append(dict(stage=st, metrik=lab, n_seed=len(seeds), baseline_mean=xb.mean(), baseline_sd=xb.std(ddof=1),
                             baseline_ens=mb[k], usulan_mean=xu.mean(), usulan_sd=xu.std(ddof=1), usulan_ens=mu[k],
                             selisih_ens=mu[k] - mb[k], p_uji_t=p_t,
                             **({'ci_lo': boot[k][0], 'ci_hi': boot[k][1], 'p_bootstrap': boot[k][2]} if k in boot else {})))
    log('\nCara baca: selisih positif = usulan lebih tinggi. Beda dianggap bermakna bila p < 0,05 dan CI 95% tidak memuat 0.')
    pd.DataFrame(rows).to_csv(os.path.join(a.out, 'perbandingan.csv'), index=False)
    with open(os.path.join(a.out, 'perbandingan.txt'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines) + '\n')
    print('\nTersimpan: {}'.format(os.path.join(a.out, 'perbandingan.txt')))


if __name__ == '__main__':
    main()
