"""
simulasi_stage2_baru.py - Simulasi aturan Stage 2 BARU (pembanding normal + OA berlabel) TANPA training.

Membaca skor Stage 1 data train per seed (outputs/dfs/ss) + daftar berlabel (meta), lalu memilih pseudo-label
dengan dua aturan dan melaporkan grade KL ASLI pilihannya. Grade asli HANYA untuk dilaporkan, tidak untuk memilih.

ATURAN BELTON (pembanding):
  rasio_s = skor / skor normal tertinggi seed s ; r = min rasio di 10 seed ; lolos CLIP ; 30 r tertinggi.
  Parah: 3 r tertinggi.

ATURAN BARU (ditetapkan di awal):
  Pembanding per seed s:  N_s  = skor tertinggi 30 normal berlabel
                          K2_s = median skor KL2 berlabel,  K3_s = median skor KL3 berlabel
  Perkiraan grade per seed (interpolasi garis lurus):  skor N_s -> 1,  K2_s -> 2,  K3_s -> 3
                          (di atas K3_s diteruskan dengan kemiringan K2->K3)
  Syarat (semua seed sepakat): perkiraan grade di SEMUA seed >= 1,5  (lebih dekat ke KL2 daripada ke normal)
  Perkiraan grade gambar = median 10 seed. Lalu lolos CLIP (sama dengan Belton).
  Pilih berlapis 10 + 10 + 10:
     pita KL2   [1,5 - 2,5) : 10 gambar paling dekat ke 2
     pita KL3   [2,5 - 3,5) : 10 gambar paling dekat ke 3
     pita parah [3,5 - ... ) : 10 gambar dengan perkiraan grade tertinggi
  Parah (3 gambar): skor di SEMUA seed di atas skor KL3 berlabel tertinggi seed itu, ambil 3 perkiraan grade tertinggi.
  OA berlabel tidak ikut dipilih sebagai pseudo-label (nanti ditambahkan langsung sebagai contoh OA).

  python simulasi_stage2_baru.py --pipeline D:\\PCD\\PCD-KNEE\\hasil_stage1\\pipeline --meta D:\\PCD\\PCD-KNEE\\hasil_stage1\\meta --prefix usulan_ --out simulasi_stage2
"""

import argparse
import glob
import os
import re
import warnings

import numpy as np
import pandas as pd

SEEDS = [1001, 138647, 193, 34, 44, 71530, 875688, 8765, 985772, 244959]


def norm_id(x):
    return '/'.join(str(x).replace('\\', '/').split('/')[-2:])


def id_col(df):
    for c in df.columns:
        if df[c].astype(str).str.contains(r'\.png', case=False).any():
            return c
    raise SystemExit('Kolom id (berisi .png) tidak ditemukan: {}'.format(list(df.columns)))


def baca_ids(f):
    d = pd.read_csv(f)
    return set(d[id_col(d)].map(norm_id))


def skor_train(dfs, prefix):
    """{seed: Series(skor, index=id)} dari file Stage 1 train (bukan on_test_set) epoch 400."""
    out, label = {}, None
    for f in glob.glob(os.path.join(dfs, '*')):
        b = os.path.basename(f)
        if 'on_test_set' in b or not b.endswith('_epoch_400') or prefix not in b:
            continue
        m = re.search(r'_seed_(\d+)_', b)
        if not m or int(m.group(1)) not in SEEDS:
            continue
        d = pd.read_csv(f)
        d['key'] = d['id'].map(norm_id)
        d = d.drop_duplicates('key').set_index('key')
        out[int(m.group(1))] = d['centre_mean'].astype(float)
        label = d['label'].astype(int) if label is None else label
    return out, label


def saringan_clip(meta, ids):
    """True = lolos (sim < persentil 95 sim normal berlabel di train_ids.csv). None bila file tidak bisa dibaca."""
    try:
        s = pd.read_csv(os.path.join(meta, 'sim_scores.csv'))
        sc = [c for c in s.columns if 'sim' in c.lower()]
        s = s.assign(key=s[id_col(s)].map(norm_id)).drop_duplicates('key').set_index('key')[sc[-1]]
        known = baca_ids(os.path.join(meta, 'train_ids.csv'))
        thr = np.percentile(s.reindex(list(known)).dropna(), 95)
        return pd.Series(s.reindex(ids).values < thr, index=ids).fillna(False), thr
    except Exception as e:
        print('[!] saringan CLIP dilewati ({})'.format(str(e)[:80]))
        return None, None


def sebaran(idx, label):
    g = label.reindex(idx).astype(int).values
    c = [int((g == k).sum()) for k in range(5)]
    pct = 100.0 * (g >= 2).mean() if len(g) else float('nan')
    return len(g), pct, c


def main():
    warnings.filterwarnings('ignore')
    ap = argparse.ArgumentParser(description='Simulasi aturan Stage 2 baru tanpa training')
    ap.add_argument('--pipeline', required=True, help='folder berisi outputs/ (tempat main.py dijalankan)')
    ap.add_argument('--meta', required=True, help='folder meta (train_seed_*, oa_seed_*, sim_scores, train_ids)')
    ap.add_argument('--prefix', default='usulan_')
    ap.add_argument('--out', default='simulasi_stage2')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    S, label = skor_train(os.path.join(a.pipeline, 'outputs', 'dfs', 'ss'), a.prefix)
    if len(S) < len(SEEDS):
        raise SystemExit('Hanya {} dari 10 seed ditemukan di outputs/dfs/ss (cek --prefix)'.format(len(S)))
    seeds = [s for s in SEEDS if s in S]
    ids = sorted(set.intersection(*[set(S[s].index) for s in seeds]))
    M = pd.DataFrame({s: S[s].reindex(ids) for s in seeds})

    normal, oa = {}, {}
    semua_berlabel = set()
    for s in seeds:
        normal[s] = baca_ids(os.path.join(a.meta, 'train_seed_{}.csv'.format(s)))
        oa[s] = baca_ids(os.path.join(a.meta, 'oa_seed_{}.csv'.format(s)))
        semua_berlabel |= normal[s] | oa[s]

    # ---- pembanding per seed
    N, K2, K3, K3max = {}, {}, {}, {}
    for s in seeds:
        N[s] = M.loc[[i for i in normal[s] if i in M.index], s].max()
        o = [i for i in oa[s] if i in M.index]
        k2 = [i for i in o if i.split('/')[0] == '2']
        k3 = [i for i in o if i.split('/')[0] == '3']
        K2[s], K3[s], K3max[s] = M.loc[k2, s].median(), M.loc[k3, s].median(), M.loc[k3, s].max()
        if N[s] >= K2[s]:      # normal tertinggi tidak di bawah median KL2: jarak N-K2 dianggap sama dengan K2-K3
            print('[!] seed {}: skor normal tertinggi ({:.4f}) >= median KL2 ({:.4f}); N diganti {:.4f}'.format(
                s, N[s], K2[s], 2 * K2[s] - K3[s]))
            N[s] = 2 * K2[s] - K3[s]

    def grade(col, s):
        x = col.values
        g = np.where(x <= K2[s], 1 + (x - N[s]) / (K2[s] - N[s] + 1e-12), 2 + (x - K2[s]) / (K3[s] - K2[s] + 1e-12))
        return pd.Series(g, index=col.index)

    G = pd.DataFrame({s: grade(M[s], s) for s in seeds})
    R = pd.DataFrame({s: M[s] / (N[s] + 1e-12) for s in seeds})

    pool = [i for i in ids if i not in semua_berlabel]
    lolos, thr = saringan_clip(a.meta, pool)
    pool_clip = [i for i in pool if lolos is None or lolos[i]]

    lines = []
    log = lambda t='': (print(t), lines.append(t))
    log('=' * 92)
    log('SIMULASI STAGE 2 BARU (tanpa training)   prefix: {}   seed: {}'.format(a.prefix, len(seeds)))
    log('gambar train: {} | bukan berlabel: {} | lolos CLIP: {}{}'.format(
        len(ids), len(pool), len(pool_clip), '' if thr is None else ' (batas sim {:.4f})'.format(thr)))
    log('=' * 92)
    log('\nPembanding per seed (skor Stage 1): normal tertinggi N | median KL2 berlabel | median KL3 berlabel')
    for s in seeds:
        log('  seed {:<7} N={:.4f}   K2={:.4f}   K3={:.4f}'.format(s, N[s], K2[s], K3[s]))

    # ---- aturan Belton
    r = R.loc[pool_clip].min(axis=1).sort_values(ascending=False)
    belton30, belton3 = list(r.index[:30]), list(r.index[:3])

    # ---- aturan baru
    gmin = G.loc[pool_clip].min(axis=1)
    gmed = G.loc[pool_clip].median(axis=1)
    cand = gmed[gmin >= 1.5]
    p2 = cand[(cand >= 1.5) & (cand < 2.5)]
    p3 = cand[(cand >= 2.5) & (cand < 3.5)]
    p4 = cand[cand >= 3.5]
    pil2 = list((p2 - 2).abs().sort_values().index[:10])
    pil3 = list((p3 - 3).abs().sort_values().index[:10])
    pil4 = list(p4.sort_values(ascending=False).index[:10])
    baru30 = pil2 + pil3 + pil4
    sev_ok = pd.concat([M.loc[pool_clip, s] > K3max[s] for s in seeds], axis=1).all(axis=1)
    baru3 = list(gmed[sev_ok.reindex(gmed.index).fillna(False)].sort_values(ascending=False).index[:3])

    log('\nKandidat aturan baru (semua seed >= 1,5): {}  ->  pita KL2: {} | pita KL3: {} | pita parah: {}'.format(
        len(cand), len(p2), len(p3), len(p4)))
    log('\nGRADE KL ASLI PSEUDO-LABEL (hanya untuk dilaporkan)')
    log('  {:<34} {:>4} {:>9}   {}'.format('aturan', 'n', '% KL>=2', 'KL0 KL1 KL2 KL3 KL4'))
    rows = []
    for nama, sel in (('Belton: 30 pseudo-label', belton30),
                      ('BARU : 30 pseudo-label (10+10+10)', baru30),
                      ('   - pita KL2', pil2), ('   - pita KL3', pil3), ('   - pita parah', pil4),
                      ('Belton: 3 parah', belton3), ('BARU : 3 parah', baru3)):
        n, pct, c = sebaran(sel, label)
        log('  {:<34} {:>4} {:>9.1f}   {:>3} {:>3} {:>3} {:>3} {:>3}'.format(nama, n, pct, *c))
        rows.append(dict(aturan=nama.strip(' -'), n=n, pct_kl2plus=pct, **{'KL{}'.format(k): c[k] for k in range(5)}))
    lab_oa = sorted(set().union(*oa.values()))
    n, pct, c = sebaran(lab_oa, label)
    log('  {:<34} {:>4} {:>9.1f}   {:>3} {:>3} {:>3} {:>3} {:>3}   (gabungan 10 seed)'.format(
        '+ OA berlabel (ditambahkan)', n, pct, *c))
    if len(baru30) < 30:
        log('\n[!] Aturan baru hanya mendapat {} dari 30 (pita yang kurang tidak diisi dari pita lain).'.format(len(baru30)))
    log('\nCatatan: aturan ditetapkan di awal; grade asli tidak dipakai untuk memilih. Efek pada FINAL baru diketahui')
    log('setelah DCRL dilatih ulang dengan pseudo-label ini.')

    pd.DataFrame(rows).to_csv(os.path.join(a.out, 'sebaran.csv'), index=False)
    pd.DataFrame(dict(id=baru30, pita=['KL2'] * len(pil2) + ['KL3'] * len(pil3) + ['parah'] * len(pil4),
                      perkiraan_grade=[gmed[i] for i in baru30], grade_asli=label.reindex(baru30).values)).to_csv(
        os.path.join(a.out, 'pseudo_label_baru.csv'), index=False)
    pd.DataFrame(dict(id=baru3, grade_asli=label.reindex(baru3).values)).to_csv(
        os.path.join(a.out, 'pseudo_parah_baru.csv'), index=False)
    with open(os.path.join(a.out, 'simulasi.txt'), 'w', encoding='utf-8') as fh:
        fh.write('\n'.join(lines) + '\n')
    print('\nTersimpan: ' + os.path.join(a.out, 'simulasi.txt'))


if __name__ == '__main__':
    main()
