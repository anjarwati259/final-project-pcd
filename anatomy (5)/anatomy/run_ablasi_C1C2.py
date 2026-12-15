"""
run_ablasi_C1C2.py - Ablation DCRL iterasi 1: C1 + C2 (sudah ada) vs C1 saja vs C2 saja, lalu perbandingan otomatis.

  C1 saja : gambar potongan pita sendi (data_crop dari hasil_C1C2), contoh OA = 30 pseudo-label saja
  C2 saja : gambar ASLI, contoh OA = 30 pseudo-label + 30 OA berlabel + 30 OA sintetis (versi gambar asli,
            dibuat dengan seed, grade, dan normal sumber yang sama dengan C1 + C2)
  Semua: Stage 1 dan aturan Stage 2 sama; DCRL iterasi 1 saja (berhenti otomatis).

Folder (masing-masing terpisah):
  hasil_ablasi_C1C2\\C1_saja\\pipeline\\         run C1 saja
  hasil_ablasi_C1C2\\C2_saja\\pipeline\\         run C2 saja
  hasil_ablasi_C1C2\\C2_saja\\sintetis_asli\\    OA sintetis versi gambar asli
  hasil_ablasi_C1C2\\C2_saja\\tambahan_oa\\      daftar contoh OA tambahan (gambar asli)
  hasil_ablasi_C1C2\\perbandingan\\              evaluasi ketiga variasi + uji statistik + rekomendasi.txt
  (C1 + C2 tetap di hasil_C1C2\\, hanya dibaca)

Aturan memilih (ditetapkan sebelum melihat hasil):
  1. variasi terbaik = AUC_KL ensemble DCRL iterasi 1 tertinggi
  2. variasi lain dianggap SETARA bila selisihnya terhadap yang terbaik tidak bermakna untuk AUC_KL dan SRC
     (bootstrap berpasangan p >= 0,05)
  3. dari yang terbaik + yang setara, dipilih yang PALING SEDERHANA: C1 saja < C2 saja < C1 + C2

  python run_ablasi_C1C2.py                      # C1 saja -> C2 saja -> perbandingan (sekitar 2 hari)
  python run_ablasi_C1C2.py --sampai siapkan     # hanya siapkan data C2 saja (cek dulu)
"""

import argparse
import inspect
import os
import shutil
import subprocess
import sys

import cv2
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..'))
SEEDS = [1001, 138647, 193, 34, 44, 71530, 875688, 8765, 985772, 244959]
STEPS = ['siapkan', 'C1_saja', 'C2_saja', 'bandingkan']
SEDERHANA = ['C1_saja', 'C2_saja', 'C1C2']            # urutan kesederhanaan
NAMA = {'C1C2': 'C1 + C2', 'C1_saja': 'C1 saja', 'C2_saja': 'C2 saja'}
STAGE = 'Stage 3 DCRL iterasi 1'


def main():
    ap = argparse.ArgumentParser(description='Ablation C1/C2 di DCRL iterasi 1')
    old = os.path.join(ROOT, 'hasil_stage1', 'pipeline_old')
    ap.add_argument('--pipeline', default=old if os.path.isdir(old) else os.path.join(ROOT, 'hasil_stage1', 'pipeline'))
    ap.add_argument('--stage1', default=os.path.join(ROOT, 'hasil_stage1'))
    ap.add_argument('--data', default=os.path.join(ROOT, 'ss_fewsome', 'data'))
    ap.add_argument('--belton_main', default=os.path.join(ROOT, 'ss_fewsome', 'main.py'))
    ap.add_argument('--c1c2', default=os.path.join(ROOT, 'hasil_C1C2'), help='hasil C1 + C2 (data_crop, sintetis, pipeline)')
    ap.add_argument('--work', default=os.path.join(ROOT, 'hasil_ablasi_C1C2'))
    ap.add_argument('--prefix', default='usulan_')
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--n_per_grade', type=int, default=10)
    ap.add_argument('--grades', default='2,3,4')
    ap.add_argument('--n_boot', type=int, default=2000)
    ap.add_argument('--mulai_dari', default=STEPS[0], choices=STEPS)
    ap.add_argument('--sampai', default=STEPS[-1], choices=STEPS)
    a = ap.parse_args()

    W = os.path.abspath(a.work)
    os.makedirs(os.path.join(W, 'log'), exist_ok=True)
    i0, i1 = STEPS.index(a.mulai_dari), STEPS.index(a.sampai)
    meta = os.path.join(a.stage1, 'meta')
    meta_s = meta.replace('\\', '/').rstrip('/') + '/'
    crop = os.path.join(a.c1c2, 'data_crop')
    C2 = os.path.join(W, 'C2_saja')
    active = lambda s: i0 <= STEPS.index(s) <= i1

    def run(nama, script, args, cwd=HERE):
        cmd = [sys.executable, '-u', script if os.path.isabs(script) else os.path.join(HERE, script)] + [str(x) for x in args]
        print('\n$ ' + ' '.join(cmd) + ('   (di {})'.format(cwd) if cwd != HERE else ''), flush=True)
        with open(os.path.join(W, 'log', nama + '.log'), 'a', encoding='utf-8') as log:
            p = subprocess.Popen(cmd, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
            for line in p.stdout:
                sys.stdout.write(line)
                log.write(line)
            p.wait()
        if p.returncode != 0:
            raise SystemExit('\n[GAGAL] langkah "{}". Lihat {}'.format(nama, os.path.join(W, 'log', nama + '.log')))

    def iter1_selesai(pipe):
        ld = os.path.join(pipe, 'outputs', 'logs', 'stage2')
        seeds = {f.split('_seed_')[1].split('_')[0] for f in (os.listdir(ld) if os.path.isdir(ld) else [])
                 if '_seed_' in f and 'on_test_set' not in f and a.prefix in f}
        return len(seeds) >= 10

    def siapkan_pipe(pipe):
        for sub in (('dfs', 'ss'), ('results', 'ss')):
            src, dst = os.path.join(a.pipeline, 'outputs', *sub), os.path.join(pipe, 'outputs', *sub)
            if os.path.isdir(src) and not os.path.exists(dst):
                shutil.copytree(src, dst)

    def jalankan(nama, data_path, tambahan):
        pipe = os.path.join(W, nama, 'pipeline')
        if iter1_selesai(pipe):
            print('[{}] DCRL iterasi 1 sudah ada, dilewati'.format(nama))
            return
        siapkan_pipe(pipe)
        args = ['--belton_main', os.path.abspath(a.belton_main), '--pseudo', 'belton', '--iter2', 'belton', '--parah', 'belton',
                '--sampai_iter1', 1]
        if tambahan:
            args += ['--tambahan_oa', tambahan]
        args += ['--', '--train_ss', 0, '--model_name', a.prefix, '--data_path', data_path.replace('\\', '/').rstrip('/') + '/',
                 '--train_ids_path', meta_s, '--device', a.device]
        run(nama, 'main_stage2baru.py', args, cwd=pipe)
        if not iter1_selesai(pipe):
            raise SystemExit('[GAGAL] {}: DCRL iterasi 1 tidak lengkap'.format(nama))

    for f in (crop, os.path.join(a.c1c2, 'tambahan_oa'), a.data, a.belton_main, a.pipeline):
        if not os.path.exists(f):
            raise SystemExit('Tidak ditemukan: {!r}. Jalankan run_C1C2.py dulu / atur path.'.format(f))

    # ------------------------------------------------------------------ 1. data C2 saja (gambar asli)
    if active('siapkan'):
        print('\n### 1. SIAPKAN data C2 saja (OA berlabel + sintetis versi gambar asli)')
        if os.path.exists(os.path.join(C2, 'tambahan_oa', 'seed_{}.csv'.format(SEEDS[-1]))):
            print('[siapkan] sudah ada, dilewati')
        else:
            sys.path.insert(0, HERE)
            import siapkan_C1C2 as SC
            import make_synthetic_oa as SG
            rot_params, warp, _ = SC.fungsi_penyejajaran()
            lm = pd.read_csv(os.path.join(a.stage1, 'anatomy_out', 'train', 'landmarks.csv'), keep_default_na=False)
            lm['key'] = lm['id'].map(SC.nid)
            lm = lm.set_index('key')
            sig = inspect.signature(SG.OAGenerator.__init__).parameters
            kw = {k: v for k, v in dict(meta_path=meta, sumber='bank', komponen=['taji', 'jsn'], taji_ids=None).items() if k in sig}
            gen = SG.OAGenerator(os.path.join(a.stage1, 'k2_out', 'bank_bersih'), a.data,
                                 os.path.join(a.stage1, 'anatomy_out', 'train', 'landmarks.csv'), **kw)
            y0, y1 = 133 - 56, 133 + 56
            os.makedirs(os.path.join(C2, 'tambahan_oa'), exist_ok=True)
            beda = []
            for s in SEEDS:
                normals = SC.ids_csv(os.path.join(meta, 'train_seed_{}.csv'.format(s)))
                oas = SC.ids_csv(os.path.join(meta, 'oa_seed_{}.csv'.format(s)))
                target = [i for i in normals if gen.valid_target(i)]
                rng = np.random.default_rng(s)                       # sama dengan siapkan_C1C2.py
                sdir = os.path.join(C2, 'sintetis_asli', 'seed_{}'.format(s))
                os.makedirs(sdir, exist_ok=True)
                rows = [dict(path=os.path.join(a.data, 'train', *i.split('/')).replace('\\', '/'), jenis='OA berlabel',
                             grade=int(i.split('/')[0])) for i in oas]
                k = 0
                for g in [int(x) for x in a.grades.split(',')]:
                    for n in range(a.n_per_grade):
                        j = target[k % len(target)]
                        k += 1
                        r = gen.synthesize(gen.read(j), j, g, rng)
                        im = np.clip(np.asarray(r['img'], dtype=np.float64), 0, 255).astype(np.uint8)
                        fn = 'g{}_{:02d}_{}'.format(g, n, j.split('/')[-1])
                        p = os.path.join(sdir, fn)
                        cv2.imwrite(p, im)
                        rows.append(dict(path=p.replace('\\', '/'), jenis='sintetis', grade=g))
                        ref = cv2.imread(os.path.join(a.c1c2, 'sintetis', 'seed_{}'.format(s), fn), cv2.IMREAD_GRAYSCALE)
                        if ref is not None:
                            al = warp(im, rot_params(lm.loc[j], im.shape[1]), 133, 112, 224)
                            cr = cv2.resize(al[y0:y1], (ref.shape[1], ref.shape[0]), interpolation=cv2.INTER_AREA)
                            beda.append(float(np.abs(cr.astype(float) - ref.astype(float)).mean()))
                pd.DataFrame(rows).to_csv(os.path.join(C2, 'tambahan_oa', 'seed_{}.csv'.format(s)), index=False)
                print('  seed {:<7}: {} OA berlabel + {} sintetis (gambar asli)'.format(s, len(oas), len(rows) - len(oas)))
            if beda:
                m = float(np.mean(beda))
                print('Cek: sintetis versi asli, bila dipotong, vs sintetis C1 + C2: selisih piksel rata-rata {:.2f} {}'.format(
                    m, '(identik, OK)' if m < 1 else '[!] tidak identik: generator memakai keacakan lain; perbandingan '
                    'C2 saja vs C1 + C2 tetap sah, tetapi gambar sintetisnya tidak sama persis'))

    # ------------------------------------------------------------------ 2-3. run iterasi 1
    if active('C1_saja'):
        print('\n### 2. C1 SAJA (potongan sendi, tanpa contoh OA tambahan)')
        jalankan('C1_saja', crop, None)
    if active('C2_saja'):
        print('\n### 3. C2 SAJA (gambar asli + OA berlabel + sintetis)')
        jalankan('C2_saja', a.data, os.path.join(C2, 'tambahan_oa'))

    # ------------------------------------------------------------------ 4. perbandingan + rekomendasi
    if active('bandingkan'):
        print('\n### 4. BANDINGKAN (DCRL iterasi 1, test)')
        P = os.path.join(W, 'perbandingan')
        pipes = {'C1C2': os.path.join(a.c1c2, 'pipeline'), 'C1_saja': os.path.join(W, 'C1_saja', 'pipeline'),
                 'C2_saja': os.path.join(W, 'C2_saja', 'pipeline')}
        ens = {}
        for nama, pipe in pipes.items():
            if not iter1_selesai(pipe):
                raise SystemExit('[GAGAL] {} belum punya DCRL iterasi 1 lengkap: {}'.format(nama, pipe))
            h = os.path.join(P, 'hasil_' + nama)
            run('bandingkan', 'evaluasi_pipeline.py', ['--folder', pipe, '--prefix', a.prefix, '--meta', meta, '--out', h,
                                                       '--n_boot', 1000])
            r = pd.read_csv(os.path.join(h, 'ringkasan.csv'))
            r = r[(r.stage == STAGE) & (r.split == 'test')].iloc[0]
            ens[nama] = r
        terbaik = max(ens, key=lambda k: ens[k]['ens_auc_mid'])
        setara, baris = [terbaik], []
        for nama in pipes:
            if nama == terbaik:
                continue
            out = os.path.join(P, '{}_vs_{}'.format(nama, terbaik))
            run('bandingkan', 'bandingkan_hasil.py', ['--baseline', os.path.join(P, 'hasil_' + nama),
                                                      '--usulan', os.path.join(P, 'hasil_' + terbaik), '--out', out,
                                                      '--n_boot', a.n_boot])
            c = pd.read_csv(os.path.join(out, 'perbandingan.csv'))
            c = c[c.stage == STAGE].set_index('metrik')
            p_auc, p_src = c.loc['AUC_KL', 'p_bootstrap'], c.loc['SRC', 'p_bootstrap']
            sama = (p_auc >= 0.05) and (p_src >= 0.05)
            if sama:
                setara.append(nama)
            baris.append((nama, c.loc['AUC_KL', 'selisih_ens'], p_auc, c.loc['SRC', 'selisih_ens'], p_src, sama))
        pilih = min(setara, key=SEDERHANA.index)
        lines = ['=' * 92, 'ABLATION C1 / C2 - DCRL iterasi 1 [test], ensemble 10 seed', '=' * 92,
                 '  {:<10} {:>8} {:>8} {:>10}'.format('variasi', 'AUC_KL', 'SRC', 'AUC_KL>3')]
        for nama in ('C1C2', 'C1_saja', 'C2_saja'):
            r = ens[nama]
            lines.append('  {:<10} {:>8.4f} {:>8.4f} {:>10.4f}'.format(NAMA[nama], r['ens_auc_mid'], r['ens_spearman'], r['ens_auc_sev']))
        lines += ['', 'Pembanding: usulan lama 0,745 / 0,458 ; baseline Belton 0,788 / 0,535 (AUC_KL / SRC)', '',
                  'Terbaik (AUC_KL): {}'.format(NAMA[terbaik]),
                  '  {:<10} {:>14} {:>8} {:>12} {:>8}   {}'.format('vs terbaik', 'selisih AUC_KL', 'p', 'selisih SRC', 'p', 'setara?')]
        for nama, da, pa, ds, ps, sama in baris:
            lines.append('  {:<10} {:>+14.4f} {:>8.4f} {:>+12.4f} {:>8.4f}   {}'.format(
                NAMA[nama], -da, pa, -ds, ps, 'ya' if sama else 'tidak'))
        lines += ['  (selisih = variasi - terbaik; setara = p >= 0,05 untuk AUC_KL dan SRC)', '',
                  'REKOMENDASI (aturan: paling sederhana di antara terbaik + yang setara; C1 saja < C2 saja < C1 + C2):',
                  '  -> {} dilanjutkan ke iterasi 2 + prediktor parah + FINAL'.format(NAMA[pilih])]
        if pilih == 'C1C2':
            lines.append('     perintah: python run_C1C2.py --tahap lanjut')
        else:
            dp = (crop if pilih == 'C1_saja' else a.data).replace('\\', '/').rstrip('/') + '/'
            lines += ['     perintah (dari folder {}):'.format(pipes[pilih]),
                      '     python {} --belton_main {} --pseudo belton --iter2 belton --parah belton -- --train_ss 0 '
                      '--stage2 0 --model_name {} --data_path {} --train_ids_path {} --device {}'.format(
                          os.path.join(HERE, 'main_stage2baru.py'), os.path.abspath(a.belton_main), a.prefix, dp, meta_s, a.device)]
        lines.append('\nDetail: perbandingan\\hasil_<variasi>\\ringkasan_stage1_3.txt dan perbandingan\\<variasi>_vs_<terbaik>\\')
        txt = '\n'.join(lines)
        print('\n' + txt)
        with open(os.path.join(P, 'rekomendasi.txt'), 'w', encoding='utf-8') as fh:
            fh.write(txt + '\n')


if __name__ == '__main__':
    main()
