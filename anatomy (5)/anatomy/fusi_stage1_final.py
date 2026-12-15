"""
fusi_stage1_final.py - OPSI B: skor akhir = gabungan skor Stage 1 dan skor FINAL Belton (Stage 3).

Kenapa: DCRL (Stage 3) hanya memakai skor Stage 1 untuk MEMILIH pseudo-label; skor akhirnya dihitung ulang dari nol,
sehingga informasi skor Stage 1 untuk gambar lain hilang. Opsi B mengembalikannya dengan menggabungkan keduanya.

Aturan (ditetapkan SEBELUM melihat hasil, tanpa label):
  * skor Stage 1 (centre_mean) dan skor FINAL (combine_results Belton) dinormalisasi z-score memakai mean/SD
    skor itu sendiri pada gambar test (tanpa label; Belton tidak menskor val di Stage 2-3)
  * skor B = 0.5 * z(Stage 1) + 0.5 * z(FINAL)   (bobot sama)
  * ensemble : Stage 1 ensemble 10 seed + FINAL ensemble 5 seed (sama dengan angka di ringkasan_stage1_3.txt)
  * per seed : 5 seed FINAL (1001, 138647, 193, 34, 44) digabung dengan Stage 1 seed yang sama

HANYA MEMBACA <folder>/outputs (hasil main.py). Semua keluaran ditulis ke --out (folder sendiri); hasil Stage 1,
Stage 1-3 (opsi A) dan FINAL tidak diubah. Bisa juga dipakai untuk run Belton asli (--folder/--prefix), supaya
kalau opsi B dibandingkan, Belton diperlakukan dengan cara yang sama.

  python fusi_stage1_final.py                                    # default: hasil_stage1/pipeline, prefix usulan_
  python fusi_stage1_final.py --folder <folder run Belton> --prefix belton_ --out <folder hasil>
Keluaran di --out (default <work>/hasil_akhir/opsi_B_fusi_stage1_final/):
  ringkasan_opsiB.txt, ringkasan_opsiB.csv, per_seed.csv, ensemble_test.csv, info.json
"""

import argparse
import json
import os

import numpy as np
import pandas as pd

import eval_scores as ES
import evaluasi_pipeline as EP
from export_belton import belton_metrics

HERE = os.path.dirname(os.path.abspath(__file__))
W_STAGE1 = 0.5          # bobot tetap (ditetapkan sebelum melihat hasil)
METRICS = [('auc_mid', 'AUC_KL'), ('spearman', 'SRC'), ('auc_sev', 'AUC_KL>3'), ('auc', 'AUC KL>0')]


def z(s):
    s = np.asarray(s, float)
    return (s - s.mean()) / (s.std() + 1e-12)


def skor(folder, prefix):
    """Skor test per seed dan ensemble untuk Stage 1 dan FINAL, dihitung persis seperti evaluasi_pipeline.py."""
    o = os.path.join(folder, 'outputs')
    s1 = {s: EP.read_scores(f, 'centre_mean') for s, f in
          EP.stage_files(os.path.join(o, 'dfs', 'ss'), EP.SS_EPOCH, prefix).items()}
    if len(s1) == 0:
        raise SystemExit('Skor Stage 1 tidak ditemukan di {}/dfs/ss (prefix {})'.format(o, prefix))
    e2 = EP.get_best_epoch(os.path.join(o, 'logs', 'stage2'), EP.SS_EPOCH, 'ref_centre', prefix)
    e3 = EP.get_best_epoch(os.path.join(o, 'logs', 'stage3'), e2, 'ref_centre', prefix) if e2 else {}
    sev = EP.stage_files(os.path.join(o, 'dfs', 'stage_severe_pred'), EP.SEVERE_EPOCH, '')
    oa = EP.stage_files(os.path.join(o, 'dfs', 'stage3'), e3, prefix)
    if not sev or not oa:
        raise SystemExit('FINAL belum lengkap (dfs/stage3 atau dfs/stage_severe_pred kosong): main.py belum selesai?')
    se = EP.ensemble([EP.read_scores(f, 'w_centre') for f in sev.values()], 'w_centre')
    sev_c = (se['score'] + 2) / 4
    thr = np.percentile(sev_c, 95)

    def comb(frames):          # = combine_results Belton
        e = EP.ensemble(frames, 'w_centre')
        j = [i for i in e.index if i in sev_c.index]
        c = (e.loc[j, 'score'].values + 2) / 4
        sv = sev_c.loc[j].values
        return pd.DataFrame(dict(score=np.where(sv > thr, 1 + sv, c), label=e.loc[j, 'label'].values), index=j)
    f3 = {s: EP.read_scores(f, 'w_centre') for s, f in oa.items()}
    final_seed = {s: comb([d]) for s, d in f3.items()}
    final_ens = comb(list(f3.values()))
    s1_seed = {s: pd.DataFrame(dict(score=d['centre_mean'].values, label=d['label'].values), index=d.index)
               for s, d in s1.items()}
    s1_ens = EP.ensemble(list(s1.values()), 'centre_mean')
    return s1_seed, s1_ens, final_seed, final_ens, dict(dcrl_iterasi1=e2, dcrl_iterasi2=e3)


def fuse(a, b):
    j = sorted(set(a.index) & set(b.index))
    sc = W_STAGE1 * z(a.loc[j, 'score']) + (1 - W_STAGE1) * z(b.loc[j, 'score'])
    return pd.DataFrame(dict(score=sc, label=a.loc[j, 'label'].values), index=j)


def main():
    ap = argparse.ArgumentParser(description='Opsi B: fusi skor Stage 1 + FINAL (hasil terpisah)')
    ap.add_argument('--work', default=os.path.join(HERE, '..', 'hasil_stage1'), help='folder hasil run_all.py')
    ap.add_argument('--folder', default=None, help='folder tempat main.py dijalankan (default <work>/pipeline)')
    ap.add_argument('--prefix', default='usulan_', help='--model_name main.py')
    ap.add_argument('--out', default=None, help='default <work>/hasil_akhir/opsi_B_fusi_stage1_final')
    ap.add_argument('--n_boot', type=int, default=1000)
    a = ap.parse_args()
    W = os.path.abspath(a.work)
    folder = os.path.abspath(a.folder or os.path.join(W, 'pipeline'))
    out = os.path.abspath(a.out or os.path.join(W, 'hasil_akhir', 'opsi_B_fusi_stage1_final'))
    os.makedirs(out, exist_ok=True)

    s1_seed, s1_ens, fin_seed, fin_ens, epochs = skor(folder, a.prefix)
    seeds = sorted(set(s1_seed) & set(fin_seed), key=lambda s: list(fin_seed).index(s))
    B_seed = {s: fuse(s1_seed[s], fin_seed[s]) for s in seeds}
    B_ens = fuse(s1_ens, fin_ens)
    labels = B_ens['label']

    rows = []
    for name, per, ens in (('Stage 1 (opsi A)', {s: s1_seed[s] for s in seeds}, s1_ens),
                           ('FINAL Belton', fin_seed, fin_ens),
                           ('Opsi B: fusi Stage 1 + FINAL', B_seed, B_ens)):
        pm = pd.DataFrame([dict(seed=s, **belton_metrics(d['score'].values, d['label'].values)) for s, d in per.items()])
        j = list(B_ens.index)
        e = ens.loc[j]
        em = belton_metrics(e['score'].values, e['label'].values)
        bs = ES.bootstrap(e['score'].values, e['label'].values, n_boot=a.n_boot)
        r = dict(skor=name, n_seed=len(pm), **{'mean_' + k: pm[k].mean() for k, _ in METRICS},
                 **{'sd_' + k: pm[k].std() for k, _ in METRICS}, **{'ens_' + k: em[k] for k, _ in METRICS},
                 AUC_KL_lo=bs['AUC_KL_lo'], AUC_KL_hi=bs['AUC_KL_hi'], SRC_lo=bs['SRC_lo'], SRC_hi=bs['SRC_hi'])
        rows.append(r)
        if name.startswith('Opsi B'):
            pm.to_csv(os.path.join(out, 'per_seed.csv'), index=False)
    R = pd.DataFrame(rows)

    lines = []
    log = lambda t='': (print(t), lines.append(t))
    log('=' * 100)
    log('OPSI B - FUSI SKOR STAGE 1 + FINAL   (model: {} | folder: {})'.format(a.prefix, folder))
    log('skor B = {:.1f} * z(Stage 1) + {:.1f} * z(FINAL); z dari mean/SD skor test masing-masing (tanpa label)'.format(
        W_STAGE1, 1 - W_STAGE1))
    log('test; mean +- SD per seed ({} seed: {}) | ensemble [CI 95% bootstrap]'.format(len(seeds), ', '.join(seeds)))
    log('=' * 100)
    for _, r in R.iterrows():
        log('\n' + r['skor'])
        for k, lab in METRICS:
            ci = ''
            if k == 'auc_mid':
                ci = '  [{:.3f}-{:.3f}]'.format(r['AUC_KL_lo'], r['AUC_KL_hi'])
            if k == 'spearman':
                ci = '  [{:.3f}-{:.3f}]'.format(r['SRC_lo'], r['SRC_hi'])
            log('  {:<10} {:.4f} +- {:.4f} | {:.4f}{}'.format(lab, r['mean_' + k], r['sd_' + k], r['ens_' + k], ci))
    log('\nSelisih ensemble (bootstrap berpasangan, gambar test yang sama):')
    j = list(B_ens.index)
    for ref_name, ref in (('FINAL Belton', fin_ens), ('Stage 1', s1_ens)):
        b = ES.bootstrap(B_ens['score'].values, labels.values, ref.loc[j, 'score'].values, n_boot=a.n_boot)
        log('  B - {:<13} AUC_KL {:+.4f} [{:+.4f}, {:+.4f}] p={}   SRC {:+.4f} [{:+.4f}, {:+.4f}] p={}'.format(
            ref_name, b['d_AUC_KL'], b['d_AUC_KL_lo'], b['d_AUC_KL_hi'], ES.fmt_p(b['p_AUC_KL'], a.n_boot),
            b['d_SRC'], b['d_SRC_lo'], b['d_SRC_hi'], ES.fmt_p(b['p_SRC'], a.n_boot)))
    log('\nCatatan: angka "Stage 1 (opsi A)" dan "FINAL Belton" di sini dihitung dari file yang sama dengan')
    log('ringkasan_stage1_3.txt (hanya dibaca). Per seed hanya {} seed karena FINAL Belton memakai 5 seed.'.format(len(seeds)))
    R.to_csv(os.path.join(out, 'ringkasan_opsiB.csv'), index=False)
    B_ens.to_csv(os.path.join(out, 'ensemble_test.csv'), index_label='id')
    json.dump(dict(folder=folder, prefix=a.prefix, bobot_stage1=W_STAGE1, bobot_final=1 - W_STAGE1,
                   normalisasi='z-score dari skor test masing-masing (tanpa label)', seeds=seeds, epochs=epochs),
              open(os.path.join(out, 'info.json'), 'w', encoding='utf-8'), indent=1)
    with open(os.path.join(out, 'ringkasan_opsiB.txt'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines) + '\n')
    print('\nTersimpan di: ' + out)


if __name__ == '__main__':
    main()