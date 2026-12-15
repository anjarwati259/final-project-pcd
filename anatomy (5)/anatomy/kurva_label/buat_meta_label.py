"""
buat_meta_label.py - Langkah 1 kurva jumlah label: buat folder meta untuk setiap jumlah OA berlabel.

Untuk setiap jumlah K (default 10, 20, 30, 60, 90) dibuat <root>/n<K>/meta/ berisi:
  - semua file meta lama (train_seed_*.csv = 30 normal, oa_pool.csv, file Belton lain) -> disalin apa adanya
  - oa_seed_<seed>.csv baru berisi K gambar OA berlabel (K/2 KL2 + K/2 KL3)

Daftar dibuat BERTINGKAT per seed, sehingga beda hasil hanya karena jumlah label:
  10 di dalam 20, 20 di dalam 30, 30 di dalam 60, 60 di dalam 90.
  - K <= 30 : diambil dari daftar 30 OA lama seed itu (urutan acak tetap per seed)
  - K >  30 : daftar 30 OA lama + tambahan dari pool 150 OA (KL yang sama, urutan acak tetap per seed)
  Titik K = 30 berisi daftar 30 OA lama yang sama persis.

File lama tidak diubah sama sekali.

Contoh (dari folder anatomy):
    python buat_meta_label.py --meta ..\\hasil_stage1\\meta --root ..\\hasil_label
    python buat_meta_label.py --meta ..\\hasil_stage1\\meta --root ..\\hasil_label --jumlah 10,30,90
"""
import argparse
import os
import shutil

import numpy as np
import pandas as pd

BELTON_SEEDS = [1001, 138647, 193, 34, 44, 71530, 875688, 8765, 985772, 244959]
GRADES = (2, 3)


def norm_id(x):
    return '/'.join(str(x).replace('\\', '/').split('/')[-2:])


def baca_ids(f):
    return [norm_id(i) for i in pd.read_csv(f)['id']]


def kl(i):
    return int(i.split('/')[0])


def urutan_seed(base, pool_g, seed, g):
    """Urutan tetap untuk satu seed & grade: daftar lama (diacak) lalu sisa pool (diacak)."""
    rng = np.random.default_rng([seed, g])
    lama = sorted(base)
    sisa = sorted(set(pool_g) - set(lama))
    return list(rng.permutation(lama)) + list(rng.permutation(sisa))


def main():
    ap = argparse.ArgumentParser(description='Buat folder meta bertingkat untuk kurva jumlah label')
    ap.add_argument('--meta', required=True, help='folder meta run utama, mis. ..\\hasil_stage1\\meta')
    ap.add_argument('--root', required=True, help='folder induk hasil kurva label, mis. ..\\hasil_label')
    ap.add_argument('--jumlah', default='10,20,30,60,90', help='jumlah OA berlabel per seed (genap)')
    a = ap.parse_args()

    jumlah = sorted({int(x) for x in a.jumlah.split(',') if x.strip()})
    for K in jumlah:
        if K % 2:
            raise SystemExit('Jumlah harus genap supaya KL2 dan KL3 seimbang: {}'.format(K))

    pool = baca_ids(os.path.join(a.meta, 'oa_pool.csv'))
    pool_g = {g: [i for i in pool if kl(i) == g] for g in GRADES}
    base = {}
    for s in BELTON_SEEDS:
        f = os.path.join(a.meta, 'oa_seed_{}.csv'.format(s))
        if not os.path.exists(f):
            raise SystemExit('Tidak ada ' + f)
        ids = baca_ids(f)
        base[s] = {g: [i for i in ids if kl(i) == g] for g in GRADES}
        luar = [i for i in ids if i not in set(pool)]
        if luar:
            raise SystemExit('oa_seed_{}.csv berisi gambar di luar pool, mis. {}'.format(s, luar[0]))

    n_lama = {g: min(len(base[s][g]) for s in BELTON_SEEDS) for g in GRADES}
    for K in jumlah:
        for g in GRADES:
            if K // 2 > len(pool_g[g]):
                raise SystemExit('K={} butuh {} gambar KL{}, pool hanya {}'.format(K, K // 2, g, len(pool_g[g])))
        if K // 2 > max(len(v) for v in pool_g.values()) * 0.7:
            print('[!] K={}: lebih dari 70% pool dipakai setiap seed, isi antar seed akan sangat mirip'.format(K))

    urut = {s: {g: urutan_seed(base[s][g], pool_g[g], s, g) for g in GRADES} for s in BELTON_SEEDS}
    files_lama = [f for f in os.listdir(a.meta)
                  if os.path.isfile(os.path.join(a.meta, f)) and not f.startswith('oa_seed_')]

    ringkas = []
    for K in jumlah:
        out = os.path.join(a.root, 'n{}'.format(K), 'meta')
        os.makedirs(out, exist_ok=True)
        for f in files_lama:
            shutil.copy2(os.path.join(a.meta, f), os.path.join(out, f))
        semua = set()
        for s in BELTON_SEEDS:
            ids = []
            for g in GRADES:
                ids += urut[s][g][:K // 2]
            ids = sorted(ids)
            semua |= set(ids)
            pd.DataFrame({'id': ids}).to_csv(os.path.join(out, 'oa_seed_{}.csv'.format(s)), index=False)
        ringkas.append((K, len(semua)))
        with open(os.path.join(out, 'label_budget.txt'), 'w', encoding='utf-8') as f:
            f.write('KURVA JUMLAH LABEL - n{}\n'.format(K))
            f.write('  OA berlabel per seed : {} ({} KL2 + {} KL3)\n'.format(K, K // 2, K // 2))
            f.write('  normal per seed      : sama dengan run utama (train_seed_*.csv)\n')
            f.write('  OA unik gabungan 10 seed : {} dari pool {}\n'.format(len(semua), len(pool)))
            f.write('  daftar bertingkat: n{} berisi semua gambar n yang lebih kecil (per seed)\n'.format(K))

    # cek sifat bertingkat
    for s in BELTON_SEEDS:
        prev = set()
        for K in jumlah:
            cur = set(baca_ids(os.path.join(a.root, 'n{}'.format(K), 'meta', 'oa_seed_{}.csv'.format(s))))
            assert prev <= cur, 'daftar tidak bertingkat (seed {}, K {})'.format(s, K)
            prev = cur
        k_lama = os.path.join(a.root, 'n{}'.format(sum(n_lama.values())), 'meta', 'oa_seed_{}.csv'.format(s))
        if os.path.exists(k_lama):       # titik 30 harus sama persis dengan daftar lama
            assert set(baca_ids(k_lama)) == set(base[s][2] + base[s][3]), 'titik lama tidak sama (seed {})'.format(s)

    print('Folder meta dibuat di {}:'.format(os.path.abspath(a.root)))
    for K, n in ringkas:
        print('  n{:<3}: {:>3} OA per seed ({} KL2 + {} KL3) | {:>3} OA unik di 10 seed'.format(K, K, K // 2, K // 2, n))
    print('Daftar bertingkat: OK | titik {} sama dengan daftar lama: OK'.format(sum(n_lama.values())))


if __name__ == '__main__':
    main()
