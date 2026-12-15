"""
run_ablasi_stage1.py - ABLATION LEVEL STAGE 1. Hasil DIPISAH dari hasil utama: <work>/ablasi_stage1/.

Setiap ablation = metode usulan dengan SATU modul diganti/dibuang. Prosedurnya sama dengan metode usulan:
pengaturan di dalam komponen (region:agregasi memory bank, kandidat skor DRA-OA) dipilih di VAL, fusi = rata-rata
z-score (statistik VAL per seed), lalu dilaporkan di TEST (10 seed, mean +- SD, ensemble + CI 95%) dan dibandingkan
dengan metode usulan (uji t berpasangan antar seed + bootstrap berpasangan ensemble).

Memakai ulang hasil run_all.py (tidak diubah): anatomi, penyejajaran, memory bank k1c, bank taji, DRA-OA 'utama'.
Yang dijalankan di sini hanya komponen yang berbeda (varian memory bank lain, preset DRA-OA lain, bank taji besar),
semuanya ditulis ke <work>/ablasi_stage1/. Hanya val dan test (Stage 2-3 untuk ablation dikerjakan nanti terpisah).

DAFTAR ABLATION (lihat ABLASI di bawah) - dikelompokkan per komponen Stage 1:
  penyejajaran P1 | memory_bank M1-M2 | bank_taji B1-B3 | generator G1-G3 | dra_oa D1-D3 | fusi F1-F2

BANK TAJI PER SEED (--taji_dari seed, default): preset DRA-OA yang menempelkan taji dilatih ulang ke
  <work>/ablasi_stage1/dra_seed/. Preset tanpa bank taji (tanpa_sintetis, seen_saja, jsn_saja) dipakai ulang dari
  <work>/ablasi_stage1/dra/ (run lama) karena hasilnya tidak bergantung pada bank taji.

CARA PAKAI (dari folder ini, SETELAH run_all.py selesai minimal sampai langkah stage1):
  python run_ablasi_stage1.py                          # semua varian
  python run_ablasi_stage1.py --ablasi bank_taji,dra_oa   # per komponen
  python run_ablasi_stage1.py --ablasi G1,D2           # per kode
Hasil:
  <work>/ablasi_stage1/tabel_ablasi_stage1.txt     tabel utama (usulan vs tiap ablation, test)
  <work>/ablasi_stage1/tabel_ablasi_stage1.csv     semua angka (val & test, p-value)
  <work>/ablasi_stage1/hasil/<kode>/               per_seed.csv, ensemble_val.csv, ensemble_test.csv per varian
"""

import argparse
import json
import os
import subprocess
import sys
import time

import numpy as np
import pandas as pd
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import eval_scores as ES                    # noqa: E402
from export_belton import belton_metrics    # noqa: E402

SEEDS = [1001, 138647, 193, 34, 44, 71530, 875688, 8765, 985772, 244959]
USULAN = ('fusi_utama+k1c', 'metode usulan lengkap')

#   Disusun mengikuti alur Stage 1 (Fig. 1): penyejajaran -> memory bank -> bank taji -> generator OA sintetis
#   -> DRA-OA -> penggabungan skor. Setiap varian membuang/mengganti SATU hal dari metode usulan.
#   kode   spesifikasi (fusi_<DRA>+<K1> | <K1> | <DRA>)   komponen        keterangan
ABLASI = {
    # 1. penyejajaran
    'P1': ('fusi_utama+dual_global_c',   'penyejajaran', 'memory bank tanpa penyejajaran (pembanding global)'),
    # 2. memory bank
    'M1': ('fusi_utama+location',        'memory_bank',  'tanpa bank OA (hanya bank normal per lokasi)'),
    'M2': ('fusi_utama+k1b',             'memory_bank',  'bank OA tidak dipisah per grade'),
    # 3. bank taji
    'B1': ('fusi_acak+k1c',              'bank_taji',    'potongan acak dari lutut normal, bukan taji asli'),
    'B2': ('fusi_besar+k1c',             'bank_taji',    'bank taji tanpa syarat tonjolan'),
    'B3': ('fusi_utama_pool+k1c',        'bank_taji',    'bank taji dari pool 150 OA (versi lama, opsional)'),
    # 4. generator OA sintetis
    'G1': ('fusi_tanpa_sintetis+k1c',    'generator',    'tanpa OA sintetis'),
    'G2': ('fusi_taji_saja+k1c',         'generator',    'OA sintetis hanya taji'),
    'G3': ('fusi_jsn_saja+k1c',          'generator',    'OA sintetis hanya penyempitan celah'),
    # 5. DRA-OA
    'D1': ('fusi_tanpa_residual+k1c',    'dra_oa',       'tanpa head R'),
    'D2': ('fusi_seen_saja+k1c',         'dra_oa',       'head S saja'),
    'D3': ('fusi_pseudo_saja+k1c',       'dra_oa',       'head P saja (tanpa OA berlabel asli)'),
    # 6. penggabungan skor
    'F1': ('k1c',                        'fusi',         'memory bank saja (tanpa DRA-OA)'),
    'F2': ('utama',                      'fusi',         'DRA-OA saja (tanpa memory bank)'),
}
# Ablation BERTAHAP: mulai dari PatchCore, komponen ditambah satu per satu (setiap baris membawa semua baris di atasnya)
#   centang: Penyejajaran, Bank OA, Bank per grade, Head S, Head R, Taji sintetis + head P, Penyempitan celah
BERTAHAP = [
    ('global',                  'PatchCore',                                              '-------'),
    ('location',                'PatchCore + Penyejajaran',                               'v------'),
    ('k1b',                     'PatchCore + Penyejajaran + Bank OA',                     'vv-----'),
    ('k1c',                     'PatchCore + Penyejajaran + Bank OA per grade',           'vvv----'),
    ('fusi_seen_saja+k1c',      'Memory bank usulan + DRA-OA (head S)',                   'vvvv---'),
    ('fusi_tanpa_sintetis+k1c', 'Memory bank usulan + DRA-OA (head S + R)',               'vvvvv--'),
    ('fusi_taji_saja+k1c',      'Memory bank usulan + DRA-OA (S + R + P) + taji sintetis', 'vvvvvv-'),
    ('fusi_utama+k1c',          'Metode usulan lengkap (+ penyempitan celah)',            'vvvvvvv'),
]
KOLOM_CENTANG = ['Align', 'BankOA', 'Grade', 'S', 'R', 'Taji+P', 'JSN']
KOMPONEN = ['penyejajaran', 'memory_bank', 'bank_taji', 'generator', 'dra_oa', 'fusi']
# preset DRA-OA yang TIDAK memakai bank taji -> hasil lama boleh dipakai ulang (tidak dilatih ulang)
TANPA_BANK = {'tanpa_sintetis', 'seen_saja', 'jsn_saja'}
LAMA_DIRS = set()   # folder run lama; hanya boleh dipakai untuk preset TANPA_BANK
K1_VARIAN = ['global', 'location', 'k1b', 'k1c', 'dual_global', 'dual_global_c']
MAIN_K1, MAIN_DRA = 'k1c', 'utama'          # komponen run utama (dipakai ulang)


def komponen(spec):
    if spec.startswith('fusi_'):
        d, k = spec[len('fusi_'):].rsplit('+', 1)
        return [('dra', d), ('k1', k)]
    return [('k1', spec)] if spec in K1_VARIAN else [('dra', spec)]


class Runner:
    def __init__(self, logdir):
        self.logdir = logdir
        os.makedirs(logdir, exist_ok=True)

    def __call__(self, step, script, args):
        cmd = [sys.executable, '-u', os.path.join(HERE, script)] + [str(a) for a in args]
        print('\n$ ' + ' '.join(cmd), flush=True)
        log = open(os.path.join(self.logdir, step + '.log'), 'a', encoding='utf-8')
        log.write('\n$ ' + ' '.join(cmd) + '\n')
        p = subprocess.Popen(cmd, cwd=HERE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        for line in p.stdout:
            sys.stdout.write(line)
            log.write(line)
        p.wait()
        log.close()
        if p.returncode != 0:
            raise SystemExit('\n[GAGAL] {} ({}). Lihat {}'.format(step, script, os.path.join(self.logdir, step + '.log')))


# ----------------------------------------------------------------------------- skor komponen (val & test)
class Komp:
    def __init__(self, kind, name, k1_dirs, dra_dirs):
        self.kind, self.name = kind, name
        if kind == 'k1':
            for d in k1_dirs:
                f = os.path.join(d, 'keputusan_k1.json')
                if os.path.exists(f) and name in json.load(open(f, encoding='utf-8'))['varian']:
                    self.dir, self.kep = d, json.load(open(f, encoding='utf-8'))['varian'][name]
                    break
            else:
                raise SystemExit('Memory bank {} belum ada (cari di {})'.format(name, k1_dirs))
        else:
            for d in dra_dirs:
                if d in LAMA_DIRS and name not in TANPA_BANK:
                    continue
                f = os.path.join(d, name, 'keputusan.json')
                if os.path.exists(f):
                    self.dir, self.kep = os.path.join(d, name), json.load(open(f, encoding='utf-8'))
                    break
            else:
                raise SystemExit('DRA-OA {} belum ada (cari di {})'.format(name, dra_dirs))

    def label(self):
        if self.kind == 'k1':
            return 'memory bank {} [{}:{}]'.format(self.name, self.kep['region'], self.kep['agregasi'])
        return 'DRA-OA {} [{}]'.format(self.name, self.kep['terpilih'])

    def raw(self, split, seed):
        if self.kind == 'k1':
            mp = os.path.join(self.dir, self.kep['folder'], 'seed_{}_{}'.format(seed, split), 'maps_{}.npz'.format(split))
            cfg, labels, ids = ES.all_configs(mp, self.kep['landmarks'].format(split=split), 32, 8)
            return pd.Series(cfg[(self.kep['region'], self.kep['agregasi'])], index=ids), pd.Series(labels, index=ids)
        d = pd.read_csv(os.path.join(self.dir, 'scores_{}_seed_{}.csv'.format(split, seed)))
        d['id'] = d['id'].map(ES.norm_id)
        d = d.drop_duplicates('id').set_index('id')
        c = self.kep['terpilih']
        if c == 'gabungan':
            v = pd.read_csv(os.path.join(self.dir, 'scores_val_seed_{}.csv'.format(seed)))
            s = sum((d[h] - v[h].mean()) / (v[h].std() + 1e-12) for h in self.kep['kepala']) / len(self.kep['kepala'])
        else:
            s = d[c]
        return s.astype(float), d['label']

    def z(self, split, seed):
        s, lab = self.raw(split, seed)
        v, _ = self.raw('val', seed)
        return (s - v.mean()) / (v.std(ddof=0) + 1e-12), lab


def skor_metode(spec, k1_dirs, dra_dirs):
    """{split: {seed: Series skor fusi}}, labels, label komponen - sama dengan export_belton (val & test)."""
    comps = [Komp(k, n, k1_dirs, dra_dirs) for k, n in komponen(spec)]
    out, labs = {'val': {}, 'test': {}}, {}
    for sp in ('val', 'test'):
        for s in SEEDS:
            zs, lab = [], None
            for c in comps:
                z, l = c.z(sp, s)
                lab = l if lab is None else lab
                zs.append(z)
            df = pd.concat(zs, axis=1, join='inner')
            df = df.loc[sorted(df.index)]
            out[sp][s] = df.mean(axis=1)
            labs[sp] = lab.reindex(df.index).astype(int)
    return out, labs, [c.label() for c in comps]


def ringkas(sc, labs):
    r = {}
    for sp in ('val', 'test'):
        per = pd.DataFrame([dict(seed=s, **belton_metrics(v.values, labs[sp].values)) for s, v in sc[sp].items()])
        ens = np.mean([v.values for v in sc[sp].values()], axis=0)
        r[sp] = dict(per=per, ens=ens, ens_m=belton_metrics(ens, labs[sp].values))
    return r


def tabel_bertahap(AB, hasil, usulan, k1_dirs, dra_dirs):
    """Ablation bertahap: tiap baris menambah satu komponen. Hasil TEST (mean +- SD 10 seed | ensemble)."""
    cache = {}                                   # hasil yang sudah dihitung di tabel per komponen dipakai ulang
    for k, v in hasil.items():
        cache[ABLASI[k][0] if k in ABLASI else usulan[0]] = v[4]
    lines, rows = [], []
    log = lambda t='': (print(t), lines.append(t))
    log('\n' + '=' * 132)
    log('ABLATION BERTAHAP STAGE 1 - TEST. Setiap baris = baris di atasnya + satu komponen. '
        'Delta = selisih terhadap baris sebelumnya.')
    log('=' * 132)
    hdr = '  {:>2}  {:<56} {:<7} {:<7} {:<6} {:<2} {:<2} {:<6} {:<4} {:>16} {:>7} {:>7} {:>8} {:>9}'
    log(hdr.format('No', 'Metode', *KOLOM_CENTANG, 'AUC_KL mean+-SD', 'AUC ens', 'SRC ens', 'KL>3 ens', 'dAUC mean'))
    prev = None
    for no, (spec, nama, cen) in enumerate(BERTAHAP, 1):
        if spec not in cache:
            cache[spec] = ringkas(*skor_metode(spec, k1_dirs, dra_dirs)[:2])
        r = cache[spec]['test']
        per, em = r['per'], r['ens_m']
        mean, sd = per['auc_mid'].mean(), per['auc_mid'].std()
        d = '-' if prev is None else '{:+.4f}'.format(mean - prev)
        tanda = ['\u2713' if c == 'v' else '' for c in cen]
        log(hdr.format(no, nama, *tanda, '{:.4f}+-{:.4f}'.format(mean, sd), '{:.4f}'.format(em['auc_mid']),
                       '{:.4f}'.format(em['spearman']), '{:.4f}'.format(em['auc_sev']), d))
        row = dict(no=no, metode=nama, spesifikasi=spec, **{c: (x == 'v') for c, x in zip(KOLOM_CENTANG, cen)})
        for sp in ('val', 'test'):
            pv, ev = cache[spec][sp]['per'], cache[spec][sp]['ens_m']
            for m in ('auc_mid', 'spearman', 'auc_sev', 'auc'):
                row['{}_{}_mean'.format(sp, m)], row['{}_{}_sd'.format(sp, m)] = pv[m].mean(), pv[m].std()
                row['{}_{}_ens'.format(sp, m)] = ev[m]
        row['delta_test_auc_mid_mean'] = None if prev is None else mean - prev
        rows.append(row)
        prev = mean
    log('Align = penyejajaran | BankOA = bank OA di memory bank | Grade = bank OA dipisah KL2/KL3 | '
        'S, R = head DRA-OA | Taji+P = OA sintetis taji + head P | JSN = penyempitan celah sintetis')
    log('Kolom VAL ada di tabel_bertahap_stage1.csv (cek apakah pola di VAL sama dengan TEST).')
    pd.DataFrame(rows).to_csv(os.path.join(AB, 'tabel_bertahap_stage1.csv'), index=False)
    with open(os.path.join(AB, 'tabel_bertahap_stage1.txt'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines) + '\n')
    print('Tersimpan:', os.path.join(AB, 'tabel_bertahap_stage1.txt'))


def main():
    ap = argparse.ArgumentParser(description='Ablation level Stage 1 (hasil dipisah di <work>/ablasi_stage1)')
    ap.add_argument('--work', default=os.path.join(HERE, '..', 'hasil_stage1'), help='folder hasil run_all.py')
    ap.add_argument('--data', default=os.path.join(HERE, '..', 'data'), help='folder dataset')
    ap.add_argument('--ablasi', default='semua',
                    help='semua (default) | nama komponen, mis. bank_taji,dra_oa | daftar kode, mis. G1,D2')
    ap.add_argument('--bertahap', type=int, default=1, help='1 = buat juga tabel ablation bertahap (default)')
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--pretrained', type=int, default=1)
    ap.add_argument('--iters', type=int, default=1000, help='iterasi DRA-OA per seed (samakan dengan run utama)')
    ap.add_argument('--n_boot', type=int, default=1000)
    ap.add_argument('--bank_pct', type=float, default=90)
    ap.add_argument('--taji_dari', default='pool', choices=['pool', 'seed'],
                    help='pool = bank taji dari 150 OA (dipakai di paper, default); seed = bank taji per seed')
    ap.add_argument('--pakai_lama', type=int, default=0,
                    help='1 = varian tanpa bank taji (G1, G3, D2) memakai hasil run lama, tidak dilatih ulang')
    ap.add_argument('--cepat', type=int, default=0, help='1 = uji cepat (hasil tidak untuk dilaporkan)')
    a = ap.parse_args()
    if a.cepat:
        a.iters, a.n_boot = min(a.iters, 30), min(a.n_boot, 50)

    W, D = os.path.abspath(a.work), os.path.abspath(a.data)
    M, AO, AL = os.path.join(W, 'meta'), os.path.join(W, 'anatomy_out'), os.path.join(W, 'aligned')
    K1_MAIN, K2_MAIN = os.path.join(W, 'k1_out', 'seeds'), os.path.join(W, 'k2_out')
    DRA_MAIN = os.path.join(K2_MAIN, 'dra')
    AB = os.path.join(W, 'ablasi_stage1')
    K1_AB, BANK_BESAR = os.path.join(AB, 'k1_out'), os.path.join(AB, 'bank_besar')
    DRA_LAMA = os.path.join(AB, 'dra')                                    # run lama (bank taji pool)
    DRA_AB = os.path.join(AB, 'dra' if a.taji_dari == 'pool' else 'dra_' + a.taji_dari)
    LM = os.path.join(AO, 'train', 'landmarks.csv')
    for need in (os.path.join(K1_MAIN, 'keputusan_k1.json'), os.path.join(DRA_MAIN, MAIN_DRA, 'keputusan.json')):
        if not os.path.exists(need):
            raise SystemExit('Run utama belum selesai sampai Stage 1 (tidak ada {}). Jalankan run_all.py dulu.'.format(need))
    cfg = os.path.join(DRA_MAIN, MAIN_DRA, 'config.json')
    td = json.load(open(cfg, encoding='utf-8')).get('taji_dari', 'pool') if os.path.exists(cfg) else 'pool'
    if td != a.taji_dari:
        raise SystemExit('Model utama {} dilatih dengan bank taji "{}", bukan "{}".\n'
                         '  -> pindahkan folder itu ke k2_out/dra/utama_pool, lalu jalankan ulang:\n'
                         '     python Run_all.py --data <data> --mulai_dari dra_oa --sampai stage1 --ulang stage1'.format(
                             os.path.join(DRA_MAIN, MAIN_DRA), td, a.taji_dari))
    print('Model utama: bank taji per {} -> OK'.format(td))
    os.makedirs(AB, exist_ok=True)
    run = Runner(os.path.join(AB, 'log'))
    common = ['--device', a.device, '--pretrained', a.pretrained]
    t0 = time.time()

    kode = []
    for k in (x.strip() for x in a.ablasi.split(',') if x.strip()):
        if k == 'semua':                 # B3 hanya untuk --taji_dari seed dan bila hasil pool tersedia
            kode += [c for c in ABLASI if c != 'B3' or (a.taji_dari == 'seed' and os.path.exists(
                os.path.join(DRA_MAIN, 'utama_pool', 'keputusan.json')))]
        elif k in KOMPONEN:
            kode += [c for c, v in ABLASI.items() if v[1] == k]
        elif k in ABLASI:
            kode.append(k)
        else:
            raise SystemExit('Tidak dikenal: {}. Pilihan: semua, {}, atau kode {}'.format(
                k, ', '.join(KOMPONEN), ', '.join(ABLASI)))
    kode = list(dict.fromkeys(kode))
    specs = [ABLASI[k][0] for k in kode] + ([b[0] for b in BERTAHAP] if a.bertahap else [])
    k1_need = sorted({n for sp in specs for t, n in komponen(sp) if t == 'k1' and n != MAIN_K1}, key=K1_VARIAN.index)
    dra_need = sorted({n for sp in specs for t, n in komponen(sp) if t == 'dra' and n != MAIN_DRA})
    print('Ablation per komponen: ' + ', '.join(kode) + ('  | + tabel bertahap ({} baris)'.format(len(BERTAHAP)) if a.bertahap else ''))
    print('  memory bank tambahan: {} | DRA-OA tambahan: {}'.format(', '.join(k1_need) or '-', ', '.join(dra_need) or '-'))

    # 1) varian memory bank lain (val & test, tuning di VAL) -> ablasi_stage1/k1_out
    if k1_need:
        kj = os.path.join(K1_AB, 'keputusan_k1.json')
        have = set(json.load(open(kj, encoding='utf-8'))['varian']) if os.path.exists(kj) else set()
        todo = sorted(set(k1_need) | have, key=K1_VARIAN.index)
        if not set(k1_need) <= have:
            run('memory_bank', 'run_seeds.py', ['--seeds', 'all', '--variants', ','.join(todo), '--out', K1_AB,
                                                '--meta_path', M, '--data', D, '--aligned', AL, '--anatomy_out', AO,
                                                '--n_boot', a.n_boot] + common)
        else:
            print('[memory_bank] sudah ada, dilewati')

    # 2) bank taji besar (hanya untuk T4)
    if 'besar' in dra_need and not os.path.exists(os.path.join(BANK_BESAR, 'osteophyte_bank.csv')):
        run('bank_besar', 'extract_osteophyte_bank.py', ['--img_root', D, '--meta_path', M, '--landmarks', LM,
                                                         '--out', BANK_BESAR, '--pct', a.bank_pct,
                                                         '--auto_rule', 'kandidat'] + common)

    # 3) preset DRA-OA lain (val & test) -> ablasi_stage1/dra
    def lengkap(d, p):
        return os.path.exists(os.path.join(d, p, 'keputusan.json')) and all(
            os.path.exists(os.path.join(d, p, 'scores_{}_seed_{}.csv'.format(sp, s))) for sp in ('val', 'test') for s in SEEDS)
    boleh_lama = lambda p: p == 'utama_pool' or (a.pakai_lama and (a.taji_dari == 'pool' or p in TANPA_BANK))
    for p in dra_need:
        if lengkap(DRA_AB, p) or lengkap(DRA_MAIN, p) or (boleh_lama(p) and lengkap(DRA_LAMA, p)):
            print('[dra {}] sudah ada, dipakai ulang'.format(p))
            continue
        if p == 'utama_pool':
            raise SystemExit('B3 butuh hasil lama: pindahkan folder k2_out/dra/utama (run lama) ke '
                             'k2_out/dra/utama_pool sebelum Run_all.py dijalankan ulang')
        bank = BANK_BESAR if p == 'besar' else os.path.join(K2_MAIN, 'bank_bersih')
        run('dra_' + p, 'train_dra_oa.py', ['--preset', p, '--bank', bank, '--out_root', DRA_AB, '--img_root', D,
                                            '--meta_path', M, '--landmarks', LM, '--seeds', 'all', '--iters', a.iters,
                                            '--n_boot', a.n_boot, '--taji_dari', a.taji_dari] + common)

    # 4) tabel: usulan vs tiap ablation (val untuk tuning, test untuk laporan)
    k1_dirs = [K1_MAIN, K1_AB]
    dra_dirs = [DRA_MAIN, DRA_AB] + ([DRA_LAMA] if DRA_LAMA != DRA_AB else [])
    if DRA_LAMA != DRA_AB:
        LAMA_DIRS.add(DRA_LAMA)
        if not a.pakai_lama:
            TANPA_BANK.clear()          # folder lama tidak dipakai sama sekali (kecuali utama_pool di DRA_MAIN)
    rows, lines = [], []
    log = lambda t='': (print(t), lines.append(t))
    hasil = {}
    for k, (spec, ket) in [('USULAN', USULAN)] + [(k, (ABLASI[k][0], ABLASI[k][2])) for k in kode]:
        sc, labs, comp = skor_metode(spec, k1_dirs, dra_dirs)
        hasil[k] = (sc, labs, comp, ket, ringkas(sc, labs))
        od = os.path.join(AB, 'hasil', k)
        os.makedirs(od, exist_ok=True)
        r = hasil[k][4]
        pd.concat([r[sp]['per'].assign(split=sp) for sp in ('val', 'test')]).to_csv(os.path.join(od, 'per_seed.csv'), index=False)
        for sp in ('val', 'test'):
            pd.DataFrame(dict(id=labs[sp].index, label=labs[sp].values, score=r[sp]['ens'])).to_csv(
                os.path.join(od, 'ensemble_{}.csv'.format(sp)), index=False)
        json.dump(dict(kode=k, spesifikasi=spec, komponen=comp, keterangan=ket),
                  open(os.path.join(od, 'info.json'), 'w', encoding='utf-8'), indent=1)

    U = hasil['USULAN']
    log('=' * 118)
    log('ABLATION LEVEL STAGE 1 - TEST (mean +- SD 10 seed | ensemble). Selisih = ablation - usulan; p dari uji t per seed / bootstrap ensemble')
    log('=' * 118)
    hdr = '  {:<7} {:<23} {:<23} {:<23} {:>17} {:>17}'
    log(hdr.format('kode', 'AUC_KL', 'SRC', 'AUC_KL>3', 'dAUC_KL (p_t|p_b)', 'dSRC (p_t|p_b)'))
    labs_t = U[1]['test']
    NAMA_KOMP = dict(penyejajaran='1. PENYEJAJARAN', memory_bank='2. MEMORY BANK', bank_taji='3. BANK TAJI',
                     generator='4. GENERATOR OA SINTETIS', dra_oa='5. DRA-OA', fusi='6. PENGGABUNGAN SKOR')
    grup_lalu = None
    for k, (sc, labs, comp, ket, r) in hasil.items():
        grup = ABLASI[k][1] if k in ABLASI else None
        if grup and grup != grup_lalu:
            log('  -- {} '.format(NAMA_KOMP.get(grup, grup)) + '-' * 90)
            grup_lalu = grup
        per, em = r['test']['per'], r['test']['ens_m']
        cell = lambda m: '{:.4f}+-{:.4f}|{:.4f}'.format(per[m].mean(), per[m].std(), em[m])
        row = dict(kode=k, komponen_stage1=ABLASI[k][1] if k in ABLASI else '-', spesifikasi=ABLASI[k][0] if k in ABLASI else USULAN[0], keterangan=ket, komponen=' + '.join(comp))
        for sp in ('val', 'test'):
            pv, ev = r[sp]['per'], r[sp]['ens_m']
            for m in ('auc_mid', 'spearman', 'auc_sev', 'auc'):
                row['{}_{}_mean'.format(sp, m)], row['{}_{}_sd'.format(sp, m)] = pv[m].mean(), pv[m].std()
                row['{}_{}_ens'.format(sp, m)] = ev[m]
        dcol = ['-', '-']
        if k != 'USULAN':
            uper = U[4]['test']['per'].set_index('seed')
            aper = per.set_index('seed')
            j = sorted(set(labs_t.index) & set(labs['test'].index))
            ua = pd.Series(U[4]['test']['ens'], index=labs_t.index).loc[j].values
            aa = pd.Series(r['test']['ens'], index=labs['test'].index).loc[j].values
            bs = ES.bootstrap(aa, labs_t.loc[j].values, ua, n_boot=a.n_boot)
            for i, (m, key) in enumerate((('auc_mid', 'AUC_KL'), ('spearman', 'SRC'))):
                x, y = aper.loc[SEEDS, m].values, uper.loc[SEEDS, m].values
                pt = float(stats.ttest_rel(x, y).pvalue) if np.any(x != y) else 1.0
                row['d_' + key + '_seed'], row['p_t_' + key] = float(np.mean(x - y)), pt
                row['d_' + key + '_ens'], row['p_boot_' + key] = bs['d_' + key], bs['p_' + key]
                dcol[i] = '{:+.4f} ({:.3f}|{})'.format(np.mean(x - y), pt, ES.fmt_p(bs['p_' + key], a.n_boot))
        rows.append(row)
        log(hdr.format(k, cell('auc_mid'), cell('spearman'), cell('auc_sev'), dcol[0], dcol[1]))
        log('  {:<7} {}  [{}]'.format('', ket, ' + '.join(comp)))
    b = ES.bootstrap(U[4]['test']['ens'], labs_t.values, n_boot=a.n_boot)
    log('\nUSULAN ensemble test CI 95%: AUC_KL [{:.3f}-{:.3f}]  SRC [{:.3f}-{:.3f}]'.format(
        b['AUC_KL_lo'], b['AUC_KL_hi'], b['SRC_lo'], b['SRC_hi']))
    log('Semua varian memakai prosedur yang sama: pengaturan dipilih di VAL, fusi z-score, dilaporkan di TEST.')
    log('p_t = uji t berpasangan per seed (n=10); p_b = bootstrap berpasangan ensemble ({} ulangan).'.format(a.n_boot))
    log('Ini ablation level Stage 1. Untuk Stage 2-3, ablation terpilih dijalankan terpisah nanti.')
    pd.DataFrame(rows).to_csv(os.path.join(AB, 'tabel_ablasi_stage1.csv'), index=False)
    with open(os.path.join(AB, 'tabel_ablasi_stage1.txt'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines) + '\n')
    if a.bertahap:
        tabel_bertahap(AB, hasil, USULAN, k1_dirs, dra_dirs)
    print('\nTersimpan: {}  (selesai dalam {:.1f} menit)'.format(os.path.join(AB, 'tabel_ablasi_stage1.txt'),
                                                                (time.time() - t0) / 60))


if __name__ == '__main__':
    main()