"""
run_pembanding.py - Pembanding yang ADIL untuk paper (dijalankan SETELAH run_C1C2.py --tahap lanjut selesai).

  1. belton_label  Pipeline Belton ASLI (Stage 1 SS-FewSOME, gambar utuh, tanpa anatomi), tetapi DCRL iterasi 1
                   diberi 30 OA berlabel yang SAMA dengan usulan (30 pseudo + 30 berlabel). Sampai FINAL.
                   -> menjawab: "apakah usulan unggul hanya karena memakai label?"
                   Stage 1 tidak dilatih ulang (skor Stage 1 baseline disalin). Prediktor parah juga disalin dari
                   baseline, karena modelnya hanya bergantung pada skor Stage 1 Belton (identik).
  2. c2_setara     Seperti C1 + C2, tetapi contoh OA iterasi 1 tetap 30 (sama dengan Belton):
                   10 pseudo (aturan Belton, N = 10) + 10 OA berlabel (5 KL2 + 5 KL3) + 10 sintetis (3 KL2, 3 KL3, 4 KL4),
                   diambil dari contoh C1 + C2 yang sudah ada. DCRL iterasi 1 saja.
                   -> menjawab: "kualitas/jenis contoh OA, atau jumlahnya (90 vs 30)?"
  3. kelompok_C    CNN supervised dan DRA asli, 30 normal + 30 OA berlabel per seed (kelompok_C.py).
  4. ringkasan     Tabel gabungan semua pembanding -> hasil_pembanding\\ringkasan_pembanding.txt

Folder (semua terpisah, tidak menimpa hasil lain):
  hasil_pembanding\\belton_label\\pipeline\\      run Belton + label
  hasil_pembanding\\belton_label\\tambahan_oa\\   daftar 30 OA berlabel per seed (gambar asli)
  hasil_pembanding\\belton_label\\hasil\\         evaluasi; eval_baseline\\ = evaluasi ulang baseline
  hasil_pembanding\\belton_label\\vs_baseline\\   efek label saja (Belton+label vs Belton)
  hasil_pembanding\\belton_label\\vs_usulan\\     efek desain usulan dengan label setara (usulan vs Belton+label)
  hasil_pembanding\\C2_setara\\...                pipeline, tambahan_oa, hasil, vs_C1C2
  hasil_pembanding\\kelompok_C\\{cnn,dra_asli}\\  skor, hasil, vs_usulan
  hasil_pembanding\\log\\

Dari folder anatomy:
  python run_pembanding.py                       # semua berurutan (belton_label -> c2_setara -> kelompok_C -> ringkasan)
  python run_pembanding.py --tahap belton_label  # satu tahap saja (bisa diulang; bagian yang sudah selesai dilewati)
"""

import argparse
import os
import re
import shutil
import subprocess
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..'))
SEEDS = [1001, 138647, 193, 34, 44, 71530, 875688, 8765, 985772, 244959]
TAHAP = ['belton_label', 'c2_setara', 'kelompok_C', 'ringkasan']


def nid(x):
    return '/'.join(str(x).replace('\\', '/').split('/')[-2:])


def ids_csv(path):
    d = pd.read_csv(path)
    for c in d.columns:
        if d[c].astype(str).str.contains(r'\.png', case=False).any():
            return d[c].map(nid).tolist()
    raise SystemExit('Kolom id (.png) tidak ditemukan di ' + path)


def main():
    ap = argparse.ArgumentParser(description='Pembanding adil: Belton + label, C2 setara, kelompok C')
    ap.add_argument('--tahap', default='semua', choices=['semua'] + TAHAP)
    ap.add_argument('--baseline', default=os.path.join(ROOT, 'ss_fewsome'),
                    help='folder run baseline Belton (berisi outputs\\dfs\\ss dari run asli)')
    ap.add_argument('--baseline_prefix', default=None, help='--model_name run baseline (default: dibaca dari nama file)')
    ap.add_argument('--pipeline', default=None, help='run usulan lama (sumber skor Stage 1 usulan: outputs\\dfs\\ss)')
    ap.add_argument('--stage1', default=os.path.join(ROOT, 'hasil_stage1'))
    ap.add_argument('--data', default=os.path.join(ROOT, 'ss_fewsome', 'data'))
    ap.add_argument('--belton_main', default=os.path.join(ROOT, 'ss_fewsome', 'main.py'))
    ap.add_argument('--c1c2', default=os.path.join(ROOT, 'hasil_C1C2'))
    ap.add_argument('--ablasi', default=os.path.join(ROOT, 'hasil_ablasi_C1C2'))
    ap.add_argument('--work', default=os.path.join(ROOT, 'hasil_pembanding'))
    ap.add_argument('--prefix', default='usulan_', help='--model_name run usulan')
    ap.add_argument('--parah_dari_baseline', type=int, default=1,
                    help='1 = salin prediktor parah baseline untuk Belton + label (modelnya identik); 0 = latih ulang')
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--n_boot', type=int, default=2000)
    a = ap.parse_args()
    if a.pipeline is None:
        old = os.path.join(a.stage1, 'pipeline_old')
        a.pipeline = old if os.path.isdir(old) else os.path.join(a.stage1, 'pipeline')
    for k in ('baseline', 'pipeline', 'stage1', 'data', 'belton_main', 'c1c2', 'ablasi', 'work'):
        setattr(a, k, os.path.abspath(getattr(a, k)))

    W = os.path.abspath(a.work)
    os.makedirs(os.path.join(W, 'log'), exist_ok=True)
    meta = os.path.join(a.stage1, 'meta')
    meta_s = meta.replace('\\', '/').rstrip('/') + '/'
    hasil_usulan = os.path.join(a.c1c2, 'hasil')
    jalan = TAHAP if a.tahap == 'semua' else [a.tahap]

    def run(nama, script, args, cwd=HERE):
        cmd = [sys.executable, '-u', script if os.path.isabs(script) else os.path.join(HERE, script)] + [str(x) for x in args]
        print('\n$ ' + ' '.join(c if c else '""' for c in cmd) + ('   (di {})'.format(cwd) if cwd != HERE else ''), flush=True)
        with open(os.path.join(W, 'log', nama + '.log'), 'a', encoding='utf-8') as log:
            p = subprocess.Popen(cmd, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
            for line in p.stdout:
                sys.stdout.write(line)
                log.write(line)
            p.wait()
        if p.returncode != 0:
            raise SystemExit('\n[GAGAL] langkah "{}". Lihat {}'.format(nama, os.path.join(W, 'log', nama + '.log')))

    def n_seed_log(pipe, sub, prefix):
        ld = os.path.join(pipe, 'outputs', 'logs', sub)
        return len({f.split('_seed_')[1].split('_')[0] for f in (os.listdir(ld) if os.path.isdir(ld) else [])
                    if '_seed_' in f and 'on_test_set' not in f and prefix in f})

    def salin(src_root, dst_root, subs):
        for sub in subs:
            src, dst = os.path.join(src_root, 'outputs', *sub), os.path.join(dst_root, 'outputs', *sub)
            if not os.path.isdir(src):
                continue
            # main.py Belton membuat folder output KOSONG di awal run -> salin isi ke folder yang sudah ada,
            # file yang sudah ada tidak ditimpa
            n = 0
            for root, _, files in os.walk(src):
                tujuan = os.path.join(dst, os.path.relpath(root, src))
                os.makedirs(tujuan, exist_ok=True)
                for f in files:
                    if not os.path.exists(os.path.join(tujuan, f)):
                        shutil.copy2(os.path.join(root, f), os.path.join(tujuan, f))
                        n += 1
            if n:
                print('[siapkan] disalin {} file: {} -> {}'.format(n, src, dst))

    def wrapper(nama, pipe, data_path, model_name, tambahan, extra_main, sampai_iter1):
        args = ['--belton_main', os.path.abspath(a.belton_main), '--pseudo', 'belton', '--iter2', 'belton', '--parah', 'belton']
        if sampai_iter1:
            args += ['--sampai_iter1', 1]
        if tambahan:
            args += ['--tambahan_oa', tambahan]
        args += ['--', '--train_ss', 0, '--model_name', model_name, '--data_path',
                 data_path.replace('\\', '/').rstrip('/') + '/', '--train_ids_path', meta_s, '--device', a.device] + extra_main
        run(nama, 'main_stage2baru.py', args, cwd=pipe)

    def bandingkan(nama, base, usul, out):
        if os.path.exists(os.path.join(base, 'per_seed.csv')) and os.path.exists(os.path.join(usul, 'per_seed.csv')):
            run(nama, 'bandingkan_hasil.py', ['--baseline', base, '--usulan', usul, '--out', out, '--n_boot', a.n_boot])
        else:
            print('[lewati] perbandingan {} (belum ada: {})'.format(out, base if not os.path.exists(
                os.path.join(base, 'per_seed.csv')) else usul))

    for f in (a.data, a.belton_main, meta):
        if not os.path.exists(f):
            raise SystemExit('Tidak ditemukan: {!r}. Atur path dengan argumen.'.format(f))

    # ======================================================================== 1. BELTON + LABEL
    if 'belton_label' in jalan:
        print('\n' + '#' * 90 + '\n### 1. BELTON + LABEL (pipeline Belton asli + 30 OA berlabel di DCRL iterasi 1)\n' + '#' * 90)
        B = os.path.join(W, 'belton_label')
        pipe = os.path.join(B, 'pipeline')
        ss = os.path.join(a.baseline, 'outputs', 'dfs', 'ss')
        if not os.path.isdir(ss):
            raise SystemExit('Skor Stage 1 baseline tidak ada: {}\nIsi --baseline dengan folder tempat main.py baseline '
                             'dijalankan (yang berisi outputs\\).'.format(ss))
        pref = a.baseline_prefix
        if pref is None:
            cand = sorted({m.group(1) for f in os.listdir(ss) for m in [re.search(r'ss_training_(.*?)_bs_', f)] if m})
            if len(cand) != 1:
                raise SystemExit('Tidak bisa menentukan --model_name baseline dari nama file {} (kandidat: {}). '
                                 'Isi --baseline_prefix.'.format(ss, cand))
            pref = cand[0]
        print('[cek] --model_name baseline = {!r} (dibaca dari outputs\\dfs\\ss)'.format(pref))
        # normal per seed harus sama dengan yang dipakai baseline
        for mb in (os.path.join(a.baseline, '..', 'meta'), os.path.join(ROOT, 'meta')):
            if os.path.isdir(mb):
                beda = [s for s in SEEDS if os.path.exists(os.path.join(mb, 'train_seed_{}.csv'.format(s))) and
                        set(ids_csv(os.path.join(mb, 'train_seed_{}.csv'.format(s)))) !=
                        set(ids_csv(os.path.join(meta, 'train_seed_{}.csv'.format(s))))]
                print('[cek] 30 normal per seed: {} vs {} -> {}'.format(
                    os.path.abspath(mb), meta, 'SAMA (OK)' if not beda else '[!] BERBEDA untuk seed {}'.format(beda)))
                break
        # daftar 30 OA berlabel (gambar asli)
        T = os.path.join(B, 'tambahan_oa')
        os.makedirs(T, exist_ok=True)
        for s in SEEDS:
            oas = ids_csv(os.path.join(meta, 'oa_seed_{}.csv'.format(s)))
            pd.DataFrame([dict(path=os.path.join(a.data, 'train', *i.split('/')).replace('\\', '/'), jenis='OA berlabel',
                               grade=int(i.split('/')[0])) for i in oas]).to_csv(
                os.path.join(T, 'seed_{}.csv'.format(s)), index=False)
        print('[siapkan] 30 OA berlabel per seed -> {}'.format(T))
        salin(a.baseline, pipe, [('dfs', 'ss'), ('results', 'ss')])
        # iterasi 1
        if n_seed_log(pipe, 'stage2', pref) >= 10:
            print('[belton_label] DCRL iterasi 1 sudah ada, dilewati')
        else:
            wrapper('belton_label_iter1', pipe, a.data, pref, T, [], sampai_iter1=True)
        # iterasi 2 + parah + FINAL
        def ada_file(sub, epoch=None):
            d = os.path.join(pipe, 'outputs', 'dfs', sub)
            fs = [f for f in (os.listdir(d) if os.path.isdir(d) else []) if pref in f]
            return [f for f in fs if '_seed_' in f]

        sev_base = os.path.join(a.baseline, 'outputs', 'dfs', 'stage_severe_pred')
        pakai_sev_base = bool(a.parah_dari_baseline and os.path.isdir(sev_base) and
                              [f for f in os.listdir(sev_base) if pref in f and '_seed_' in f])
        if pakai_sev_base:
            salin(a.baseline, pipe, [('dfs', 'stage_severe_pred'), ('logs', 'stage_severe_pred'),
                                     ('label_details', 'stage_severe_pred')])
            print('[belton_label] prediktor parah disalin dari baseline ({} file skor) - tidak dilatih ulang'.format(
                len(ada_file('stage_severe_pred', 990))))
        elif a.parah_dari_baseline:
            print('[belton_label] [!] skor prediktor parah baseline (prefix {!r}) tidak ditemukan di {} '
                  '-> prediktor parah dilatih ulang'.format(pref, sev_base))
        iter2_ada = n_seed_log(pipe, 'stage3', pref) >= 5
        sev_ada = len(ada_file('stage_severe_pred', 990)) > 0
        if iter2_ada and sev_ada:
            # hanya hitung ulang hasil + FINAL dari file yang sudah ada (tanpa training)
            print('[belton_label] iterasi 2 sudah ada -> lanjut tanpa melatih ulang (hanya FINAL)')
            wrapper('belton_label_lanjut', pipe, a.data, pref, '', ['--stage2', 0, '--stage3', 0, '--stage_severe_pred', 0],
                    sampai_iter1=False)
        else:
            extra = ['--stage2', 0]
            if iter2_ada:
                extra += ['--stage3', 0]
                print('[belton_label] iterasi 2 sudah ada -> tidak dilatih ulang')
            if sev_ada:
                extra += ['--stage_severe_pred', 0]
            wrapper('belton_label_lanjut', pipe, a.data, pref, '', extra, sampai_iter1=False)
        run('belton_label_eval', 'evaluasi_pipeline.py', ['--folder', pipe, '--prefix', pref, '--meta', meta,
                                                          '--out', os.path.join(B, 'hasil')])
        run('belton_label_eval', 'evaluasi_pipeline.py', ['--folder', a.baseline, '--prefix', pref, '--meta', meta,
                                                          '--out', os.path.join(B, 'eval_baseline')])
        bandingkan('belton_label_eval', os.path.join(B, 'eval_baseline'), os.path.join(B, 'hasil'), os.path.join(B, 'vs_baseline'))
        bandingkan('belton_label_eval', os.path.join(B, 'hasil'), hasil_usulan, os.path.join(B, 'vs_usulan'))
        bandingkan('belton_label_eval', os.path.join(B, 'eval_baseline'), hasil_usulan, os.path.join(B, 'usulan_vs_baseline'))

    # ======================================================================== 2. C2 SETARA
    if 'c2_setara' in jalan:
        print('\n' + '#' * 90 + '\n### 2. C2 SETARA (30 contoh OA: 10 pseudo + 10 berlabel + 10 sintetis, potongan C1)\n' + '#' * 90)
        C = os.path.join(W, 'C2_setara')
        pipe = os.path.join(C, 'pipeline')
        crop = os.path.join(a.c1c2, 'data_crop')
        src_t = os.path.join(a.c1c2, 'tambahan_oa')
        for f in (crop, src_t, a.pipeline):
            if not os.path.exists(f):
                raise SystemExit('Tidak ditemukan: {!r}. Jalankan run_C1C2.py dulu.'.format(f))
        T = os.path.join(C, 'tambahan_oa')
        os.makedirs(T, exist_ok=True)
        ringkas = []
        for s in SEEDS:
            d = pd.read_csv(os.path.join(src_t, 'seed_{}.csv'.format(s)))
            rng = np.random.default_rng(s)
            pick = []
            for jenis, kuota in (('OA berlabel', {2: 5, 3: 5}), ('sintetis', {2: 3, 3: 3, 4: 4})):
                for g, n in kuota.items():
                    c = d[(d.jenis == jenis) & (d.grade == g)]
                    if len(c) < n:
                        raise SystemExit('Seed {}: {} KL{} hanya {} (butuh {})'.format(s, jenis, g, len(c), n))
                    pick.append(c.iloc[np.sort(rng.choice(len(c), n, replace=False))])
            p = pd.concat(pick)
            p.to_csv(os.path.join(T, 'seed_{}.csv'.format(s)), index=False)
            ringkas.append('  seed {:<7}: {} berlabel + {} sintetis'.format(
                s, (p.jenis == 'OA berlabel').sum(), (p.jenis == 'sintetis').sum()))
        print('[siapkan] contoh OA tambahan per seed (+ 10 pseudo dari aturan Belton N = 10):\n' + '\n'.join(ringkas))
        salin(a.pipeline, pipe, [('dfs', 'ss'), ('results', 'ss')])
        if n_seed_log(pipe, 'stage2', a.prefix) >= 10:
            print('[C2_setara] DCRL iterasi 1 sudah ada, dilewati')
        else:
            wrapper('c2_setara_iter1', pipe, crop, a.prefix, T, ['--stage2_N', 10], sampai_iter1=True)
        run('c2_setara_eval', 'evaluasi_pipeline.py', ['--folder', pipe, '--prefix', a.prefix, '--meta', meta,
                                                       '--out', os.path.join(C, 'hasil')])
        bandingkan('c2_setara_eval', os.path.join(C, 'hasil'), hasil_usulan, os.path.join(C, 'vs_C1C2'))

    # ======================================================================== 3. KELOMPOK C
    if 'kelompok_C' in jalan:
        print('\n' + '#' * 90 + '\n### 3. KELOMPOK C (CNN supervised, DRA asli; 30 normal + 30 OA berlabel per seed)\n' + '#' * 90)
        K = os.path.join(W, 'kelompok_C')
        for m in ('cnn', 'dra_asli'):
            run('kelompok_C_' + m, 'kelompok_C.py', ['--model', m, '--data', a.data, '--meta', meta, '--out', K,
                                                    '--device', a.device])
            bandingkan('kelompok_C_' + m, os.path.join(K, m, 'hasil'), hasil_usulan, os.path.join(K, m, 'vs_usulan'))

    # ======================================================================== 4. RINGKASAN
    if 'ringkasan' in jalan:
        def baris(folder, stage):
            f = os.path.join(folder, 'ringkasan.csv')
            if not os.path.exists(f):
                return None
            r = pd.read_csv(f)
            r = r[(r.stage == stage) & (r.split == 'test')]
            return r.iloc[0] if len(r) else None

        def p_beda(folder, stage):
            f = os.path.join(folder, 'perbandingan.csv')
            if not os.path.exists(f):
                return ''
            c = pd.read_csv(f)
            c = c[c.stage == stage].set_index('metrik')
            if 'AUC_KL' not in c.index:
                return ''
            return 'p_t {:.3f} / p_b {:.3f}'.format(c.loc['AUC_KL', 'p_uji_t'], c.loc['AUC_KL', 'p_bootstrap'])

        def fmt(nama, r, cat=''):
            if r is None:
                return '  {:<40} {:>18} {:>18} {:>10}   {}'.format(nama, 'belum ada', '', '', cat)
            return '  {:<40} {:>18} {:>18} {:>10.4f}   {}'.format(
                nama, '{:.4f} | {:.4f}'.format(r['mean_auc_mid'], r['ens_auc_mid']),
                '{:.4f} | {:.4f}'.format(r['mean_spearman'], r['ens_spearman']), r['ens_auc_sev'], cat)

        B, C, K = os.path.join(W, 'belton_label'), os.path.join(W, 'C2_setara'), os.path.join(W, 'kelompok_C')
        hd = '  {:<40} {:>18} {:>18} {:>10}   {}'.format('metode', 'AUC_KL mean|ens', 'SRC mean|ens', 'AUC>3 ens',
                                                         'beda AUC_KL vs usulan')
        L = ['=' * 120, 'RINGKASAN PEMBANDING - TEST', '=' * 120,
             '\nA. HASIL AKHIR (tabel utama paper)', hd,
             fmt('Belton asli (0 OA berlabel)', baris(os.path.join(B, 'eval_baseline'), 'FINAL'),
                 p_beda(os.path.join(B, 'usulan_vs_baseline'), 'FINAL')),
             fmt('Belton + label (30 OA berlabel)', baris(os.path.join(B, 'hasil'), 'FINAL'), p_beda(os.path.join(B, 'vs_usulan'), 'FINAL')),
             fmt('CNN supervised (30 OA berlabel)', baris(os.path.join(K, 'cnn', 'hasil'), 'FINAL'),
                 p_beda(os.path.join(K, 'cnn', 'vs_usulan'), 'FINAL')),
             fmt('DRA asli (30 OA berlabel)', baris(os.path.join(K, 'dra_asli', 'hasil'), 'FINAL'),
                 p_beda(os.path.join(K, 'dra_asli', 'vs_usulan'), 'FINAL')),
             fmt('Usulan Stage 1 saja', baris(hasil_usulan, 'Stage 1')),
             fmt('Usulan C1 + C2 FINAL', baris(hasil_usulan, 'FINAL')),
             '\nB. DCRL ITERASI 1 (ablation jumlah vs jenis contoh OA)', hd,
             fmt('Belton asli (30 pseudo)', baris(os.path.join(B, 'eval_baseline'), 'Stage 3 DCRL iterasi 1')),
             fmt('Belton + label (30 pseudo + 30 berlabel)', baris(os.path.join(B, 'hasil'), 'Stage 3 DCRL iterasi 1')),
             fmt('C1 saja (30 pseudo)', baris(os.path.join(a.ablasi, 'perbandingan', 'hasil_C1_saja'), 'Stage 3 DCRL iterasi 1')),
             fmt('C2 saja (90 contoh, gambar utuh)', baris(os.path.join(a.ablasi, 'perbandingan', 'hasil_C2_saja'),
                                                            'Stage 3 DCRL iterasi 1')),
             fmt('C2 setara (30 contoh campur, potongan)', baris(os.path.join(C, 'hasil'), 'Stage 3 DCRL iterasi 1'),
                 p_beda(os.path.join(C, 'vs_C1C2'), 'Stage 3 DCRL iterasi 1')),
             fmt('C1 + C2 (90 contoh, potongan)', baris(hasil_usulan, 'Stage 3 DCRL iterasi 1')),
             '\nCara baca:',
             '  * "beda AUC_KL vs usulan": p_t = uji t berpasangan per seed (uji utama), p_b = bootstrap berpasangan ensemble.',
             '  * Belton + label vs Belton asli  -> efek label saja (lihat belton_label\\vs_baseline\\perbandingan.txt).',
             '  * Usulan vs Belton + label       -> efek desain usulan dengan anggaran label yang SAMA (klaim utama).',
             '  * C2 setara vs C1 + C2           -> p >= 0,05: jenis/kualitas contoh yang berperan, bukan jumlah 90;',
             '                                     p < 0,05 dan C2 setara lebih rendah: jumlah contoh OA ikut berperan.',
             '  * Belton + label memakai Stage 1 SS-FewSOME (tidak bisa memakai label); prediktor parahnya = baseline.']
        txt = '\n'.join(L)
        print('\n' + txt)
        with open(os.path.join(W, 'ringkasan_pembanding.txt'), 'w', encoding='utf-8') as fh:
            fh.write(txt + '\n')
        print('\nTersimpan: {}'.format(os.path.join(W, 'ringkasan_pembanding.txt')))


if __name__ == '__main__':
    main()