"""
report_dra_oa.py - K2 TAHAP 3: keputusan akhir berbasis VAL + laporan TEST untuk semua varian DRA-OA,
dibandingkan dengan pemenang K1 (dual_global_c, ensemble 10 seed dari run_seeds.py).

Aturan keputusan (sama dengan run_seeds.py, ditetapkan SEBELUM melihat test):
  1. Kandidat = setiap varian DRA-OA yang sudah selesai (../k2_out/dra/<nama>/ensemble_val.csv),
     dual_global_c (pembanding), dan FUSI tiap varian dengan dual_global_c
     (rata-rata z-score kedua ensemble; z memakai mean/SD VAL, tanpa label).
  2. Pemenang = kandidat dengan "pilih" = (AUC_KL+SRC)/2 tertinggi di VAL.
  3. TEST: ensemble + CI 95% bootstrap untuk semua kandidat; uji beda berpasangan pemenang vs
     dual_global_c dan vs setiap varian lain (tabel ablation).

Cara pakai (dari folder anatomy/):
    python report_dra_oa.py
    python report_dra_oa.py --variants utama,besar,acak,taji_saja,jsn_saja,tanpa_sintetis
Output: ../k2_out/dra/laporan_dra_oa.txt + ../k2_out/dra/ablation_dra_oa.csv
"""

import argparse
import json
import os

import numpy as np
import pandas as pd

import eval_scores as ES


def load(path):
    d = pd.read_csv(path)
    d['id'] = d['id'].map(ES.norm_id)
    return d.drop_duplicates('id').set_index('id')


def main():
    ap = argparse.ArgumentParser(description='Laporan & keputusan DRA-OA (berbasis val)')
    ap.add_argument('--root', default='../k2_out/dra')
    ap.add_argument('--variants', default='auto', help="'auto' = semua folder yang punya ensemble_val.csv")
    ap.add_argument('--ref', default='../k1_out/seeds/ensemble_dual_global_c_expected_{split}.csv',
                    help='ensemble pembanding K1 ({split} diganti val/test)')
    ap.add_argument('--ref_name', default='dual_global_c')
    ap.add_argument('--fusion', type=int, default=1, help='1 = sertakan fusi varian + pembanding')
    ap.add_argument('--n_boot', type=int, default=1000)
    args = ap.parse_args()

    if args.variants == 'auto':
        vs = sorted(d for d in os.listdir(args.root)
                    if os.path.exists(os.path.join(args.root, d, 'ensemble_val.csv'))
                    and os.path.exists(os.path.join(args.root, d, 'ensemble_test.csv')))
    else:
        vs = [v.strip() for v in args.variants.split(',')]
    if not vs:
        raise SystemExit('Belum ada varian selesai di ' + args.root)

    S, lab = {}, {}
    if not os.path.exists(args.ref.format(split='val')):      # nama lama run_seeds.py (tanpa akhiran _expected)
        alt = args.ref.replace('_expected_{split}', '_{split}')
        if os.path.exists(alt.format(split='val')):
            args.ref = alt
    for sp in ('val', 'test'):
        ref = load(args.ref.format(split=sp)) if os.path.exists(args.ref.format(split=sp)) else None
        base = load(os.path.join(args.root, vs[0], 'ensemble_{}.csv'.format(sp)))
        ids = base.index
        lab[sp] = base['label'].values
        for v in vs:
            d = load(os.path.join(args.root, v, 'ensemble_{}.csv'.format(sp)))
            if set(d.index) != set(ids):
                raise SystemExit('Gambar {} pada {} berbeda dengan {}'.format(sp, v, vs[0]))
            S[(v, sp)] = d.reindex(ids)['score'].values
        if ref is not None:
            miss = set(ids) - set(ref.index)
            if miss:
                raise SystemExit('{} gambar {} tidak ada di pembanding {}'.format(len(miss), sp, args.ref))
            S[(args.ref_name, sp)] = ref.reindex(ids)['score'].values
        elif sp == 'val':
            print('  [!] pembanding tidak ditemukan: {} -> dilewati'.format(args.ref.format(split=sp)))
    has_ref = (args.ref_name, 'val') in S and (args.ref_name, 'test') in S
    if has_ref and args.fusion:
        z = lambda name, sp: (S[(name, sp)] - S[(name, 'val')].mean()) / (S[(name, 'val')].std() + 1e-12)
        for v in vs:
            for sp in ('val', 'test'):
                S[('fusi_{}+{}'.format(v, args.ref_name), sp)] = (z(v, sp) + z(args.ref_name, sp)) / 2
    cands = sorted({c for c, _ in S})
    pilih = lambda m: (m['AUC_KL'] + m['SRC']) / 2

    lines = []

    def log(t=''):
        print(t)
        lines.append(t)
    log('=' * 92)
    log('DRA-OA - keputusan berbasis VAL | varian: {}{}'.format(', '.join(vs), ' | pembanding: ' + args.ref_name if has_ref else ''))
    log('=' * 92)
    rows = []
    for c in cands:
        mv, mt = ES.metrics(S[(c, 'val')], lab['val']), ES.metrics(S[(c, 'test')], lab['test'])
        b = ES.bootstrap(S[(c, 'test')], lab['test'], n_boot=args.n_boot)
        rows.append(dict(kandidat=c, val_AUC_KL=mv['AUC_KL'], val_SRC=mv['SRC'], val_pilih=pilih(mv),
                         test_AUC_KL=mt['AUC_KL'], test_AUC_lo=b['AUC_KL_lo'], test_AUC_hi=b['AUC_KL_hi'],
                         test_SRC=mt['SRC'], test_SRC_lo=b['SRC_lo'], test_SRC_hi=b['SRC_hi'],
                         test_KL4=mt['AUC_KL4'], test_KLgt0=mt['AUC_KLgt0']))
    R = pd.DataFrame(rows).sort_values('val_pilih', ascending=False)
    win = R.iloc[0]['kandidat']
    log('{:<34} {:>8} {:>8} {:>8} | {:>22} {:>22} {:>7}'.format(
        'kandidat (urut pilih VAL)', 'val AUC', 'val SRC', 'pilih', 'TEST AUC_KL [CI]', 'TEST SRC [CI]', 'KL4'))
    for _, r in R.iterrows():
        log('{:<34} {:>8.4f} {:>8.4f} {:>8.4f} | {:.4f} [{:.3f}-{:.3f}] {:.4f} [{:.3f}-{:.3f}] {:>7.4f}{}'.format(
            r.kandidat, r.val_AUC_KL, r.val_SRC, r.val_pilih, r.test_AUC_KL, r.test_AUC_lo, r.test_AUC_hi,
            r.test_SRC, r.test_SRC_lo, r.test_SRC_hi, r.test_KL4, '  <- PEMENANG' if r.kandidat == win else ''))
    log('\nKEPUTUSAN (VAL): pemenang = {}'.format(win))
    with open(os.path.join(args.root, 'keputusan_akhir.json'), 'w', encoding='utf-8') as f:   # dipakai export_belton.py
        json.dump(dict(pemenang=win, pembanding=args.ref_name if has_ref else None, varian_dra=vs,
                       val_pilih={r.kandidat: float(r.val_pilih) for _, r in R.iterrows()}), f, indent=1)

    log('\nUji beda berpasangan di TEST (pemenang - lainnya), bootstrap {} ulangan:'.format(args.n_boot))
    diffs = []
    for c in [c for c in R['kandidat'] if c != win]:
        b = ES.bootstrap(S[(win, 'test')], lab['test'], S[(c, 'test')], n_boot=args.n_boot)
        sig = b['p_AUC_KL'] < 0.05 or b['p_SRC'] < 0.05
        log('  vs {:<32} AUC_KL {:+.4f} [{:+.4f},{:+.4f}] p={:<7} SRC {:+.4f} [{:+.4f},{:+.4f}] p={:<7} {}'.format(
            c, b['d_AUC_KL'], b['d_AUC_KL_lo'], b['d_AUC_KL_hi'], ES.fmt_p(b['p_AUC_KL'], args.n_boot),
            b['d_SRC'], b['d_SRC_lo'], b['d_SRC_hi'], ES.fmt_p(b['p_SRC'], args.n_boot),
            'signifikan' if sig else 'setara'))
        diffs.append(dict(kandidat=c, d_AUC_KL=b['d_AUC_KL'], p_AUC_KL=b['p_AUC_KL'], d_SRC=b['d_SRC'], p_SRC=b['p_SRC']))
    R = R.merge(pd.DataFrame(diffs), on='kandidat', how='left') if diffs else R
    R.round(4).to_csv(os.path.join(args.root, 'ablation_dra_oa.csv'), index=False)
    log('\nPembanding: Belton Stage 1 (paper) 72.9 / 0.432 ; Belton pipeline lengkap (paper) 81.0 / 0.583')
    with open(os.path.join(args.root, 'laporan_dra_oa.txt'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines))
    print('\nTersimpan: {} dan ablation_dra_oa.csv'.format(os.path.join(args.root, 'laporan_dra_oa.txt')))


if __name__ == '__main__':
    main()