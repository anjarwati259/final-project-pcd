"""
run_stage23_baru.py - SATU PERINTAH: Stage 2 baru -> Stage 3 Belton -> hasil, memakai skor Stage 1 usulan yang sudah ada.

Stage 1 TIDAK diulang (dibaca dari hasil_stage1). Kode Belton tidak diubah.

LANGKAH (untuk --mulai_dari / --sampai):
  1 simulasi   simulasi_stage2_baru.py  -> 30 pseudo-label (aturan baru) + sebaran grade-nya
               (3 pseudo-label parah: aturan asli Belton, kecuali --parah baru)
  2 siapkan    folder kerja baru, salin skor Stage 1 (outputs/dfs/ss, outputs/results/ss)
  3 stage23    main_stage2baru.py -> main.py Belton (--train_ss 0) dengan pseudo-label baru (DCRL, parah, FINAL)
  4 evaluasi   evaluasi_pipeline.py -> ringkasan Stage 1-3
  5 laporan    perbaikan_stage23.py (aturan FINAL baru) + bandingkan_hasil.py (vs baseline, bila ada)

Dijalankan dari folder anatomy (semua path bawaan relatif ke folder ini):
  python run_stage23_baru.py                      # semua langkah (Stage 3 penuh, sekitar seminggu)
  python run_stage23_baru.py --sampai simulasi    # hanya lihat sebaran pseudo-label dulu (detik)
Kalau terhenti, jalankan perintah yang sama lagi: langkah yang sudah selesai dilewati. Kalau DCRL iterasi 1 sudah
lengkap (10 seed), Stage 3 otomatis dilanjutkan dari iterasi 2 tanpa melatih ulang iterasi 1.
"""

import argparse
import os
import shutil
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..'))
STEPS = ['simulasi', 'siapkan', 'stage23', 'evaluasi', 'laporan']


def main():
    ap = argparse.ArgumentParser(description='Stage 2 baru + Stage 3 Belton + hasil, satu perintah')
    ap.add_argument('--stage1', default=os.path.join(ROOT, 'hasil_stage1'), help='folder hasil run usulan (berisi pipeline/, meta/)')
    ap.add_argument('--pipeline', default=None,
                    help='folder pipeline run usulan (berisi outputs/dfs/ss); bawaan <stage1>/pipeline')
    ap.add_argument('--data', default=os.path.join(ROOT, 'ss_fewsome', 'data'), help='dataset (train/ val/ test/)')
    ap.add_argument('--belton_main', default=os.path.join(ROOT, 'ss_fewsome', 'main.py'))
    ap.add_argument('--work', default=os.path.join(ROOT, 'hasil_stage2baru'), help='folder semua hasil run ini')
    ap.add_argument('--baseline', default=os.path.join(HERE, 'hasil_baseline'), help='hasil evaluasi baseline (opsional)')
    ap.add_argument('--prefix', default='usulan_')
    ap.add_argument('--parah', default='belton', choices=['belton', 'baru'],
                    help='3 pseudo-label parah: belton = aturan asli (bawaan), baru = aturan Stage 2 baru')
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--n_boot', type=int, default=1000)
    ap.add_argument('--mulai_dari', default=STEPS[0], choices=STEPS)
    ap.add_argument('--sampai', default=STEPS[-1], choices=STEPS)
    ap.add_argument('--ulang', default='', help='langkah yang dipaksa diulang, dipisah koma')
    a = ap.parse_args()

    W = os.path.abspath(a.work)
    META = os.path.join(a.stage1, 'meta')
    SRC = a.pipeline or os.path.join(a.stage1, 'pipeline')
    SIM = os.path.join(W, 'simulasi_stage2')
    PIPE = os.path.join(W, 'pipeline')
    HASIL = os.path.join(W, 'hasil')
    LOG = os.path.join(W, 'log')
    os.makedirs(LOG, exist_ok=True)
    ulang = {s.strip() for s in a.ulang.split(',') if s.strip()}
    i0, i1 = STEPS.index(a.mulai_dari), STEPS.index(a.sampai)
    data = a.data.replace('\\', '/').rstrip('/') + '/'
    meta = META.replace('\\', '/').rstrip('/') + '/'
    t0 = time.time()

    def active(step):
        return i0 <= STEPS.index(step) <= i1

    def done(step, path):
        if step in ulang or not os.path.exists(path):
            return False
        print('[{}] sudah ada, dilewati'.format(step))
        return True

    def header(step):
        print('\n' + '#' * 78 + '\n# {}. {}\n'.format(STEPS.index(step) + 1, step.upper()) + '#' * 78, flush=True)

    def run(step, script, args, cwd=HERE):
        path = script if os.path.isabs(script) else os.path.join(HERE, script)
        cmd = [sys.executable, '-u', path] + [str(x) for x in args]
        print('$ ' + ' '.join(cmd) + ('   (di {})'.format(cwd) if cwd != HERE else ''), flush=True)
        with open(os.path.join(LOG, step + '.log'), 'a', encoding='utf-8') as log:
            log.write('\n$ ' + ' '.join(cmd) + '\n')
            p = subprocess.Popen(cmd, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
            for line in p.stdout:
                sys.stdout.write(line)
                log.write(line)
            p.wait()
        if p.returncode != 0:
            raise SystemExit('\n[GAGAL] langkah "{}". Lihat {}'.format(step, os.path.join(LOG, step + '.log')))

    for f in (META, SRC, a.data, a.belton_main):
        if not os.path.exists(f):
            par = os.path.dirname(os.path.abspath(f))
            isi = sorted(repr(x) for x in os.listdir(par)) if os.path.isdir(par) else ['(folder induk juga tidak ada)']
            raise SystemExit('Tidak ditemukan: {!r}\nIsi folder {}:\n  {}\n(atur dengan --stage1 / --data / --belton_main)'
                             .format(f, par, '\n  '.join(isi)))

    # 1 ------------------------------------------------------------------ Stage 2 baru (simulasi)
    if active('simulasi'):
        header('simulasi')
        if not done('simulasi', os.path.join(SIM, 'pseudo_label_baru.csv')):
            run('simulasi', 'simulasi_stage2_baru.py', ['--pipeline', SRC, '--meta', META, '--prefix', a.prefix, '--out', SIM])
        else:
            print(open(os.path.join(SIM, 'simulasi.txt'), encoding='utf-8').read())

    # 2 ------------------------------------------------------------------ folder kerja + skor Stage 1
    if active('siapkan'):
        header('siapkan')
        for sub in (('dfs', 'ss'), ('results', 'ss')):
            src, dst = os.path.join(SRC, 'outputs', *sub), os.path.join(PIPE, 'outputs', *sub)
            if os.path.isdir(src) and not done('siapkan ' + '/'.join(sub), dst):
                shutil.copytree(src, dst)
                print('  disalin: {} -> {}'.format(src, dst))

    # 3 ------------------------------------------------------------------ Stage 3 (main.py Belton)
    if active('stage23'):
        header('stage23')
        sel = os.path.join(PIPE, 'SELESAI')
        if not done('stage23', sel):
            # DCRL iterasi 1 sudah lengkap (10 seed) dari run sebelumnya? -> lanjut dari iterasi 2 (--stage2 0)
            ld = os.path.join(PIPE, 'outputs', 'logs', 'stage2')
            seeds_it1 = {f.split('_seed_')[1].split('_')[0] for f in (os.listdir(ld) if os.path.isdir(ld) else [])
                         if '_seed_' in f and 'on_test_set' not in f and a.prefix in f}
            lanjut = ['--stage2', 0] if len(seeds_it1) >= 10 else []
            if lanjut:
                print('[stage23] DCRL iterasi 1 sudah ada untuk 10 seed -> dilanjutkan dari iterasi 2 (--stage2 0)')
            run('stage23', 'main_stage2baru.py',
                ['--belton_main', os.path.abspath(a.belton_main),
                 '--pseudo', os.path.join(SIM, 'pseudo_label_baru.csv'),
                 '--parah', os.path.join(SIM, 'pseudo_parah_baru.csv') if a.parah == 'baru' else 'belton',
                 '--', '--train_ss', 0, '--model_name', a.prefix, '--data_path', data, '--train_ids_path', meta,
                 '--device', a.device] + lanjut, cwd=PIPE)
            kurang = [sub for sub in ('stage3', 'stage_severe_pred')
                      if not any(a.prefix in f or sub == 'stage_severe_pred'
                                 for f in os.listdir(os.path.join(PIPE, 'outputs', 'dfs', sub)))]
            if kurang:
                raise SystemExit('[GAGAL] main.py selesai tanpa hasil {}. Lihat {}'.format(
                    ', '.join(kurang), os.path.join(LOG, 'stage23.log')))
            open(sel, 'w').write(time.strftime('%Y-%m-%d %H:%M'))

    # 4 ------------------------------------------------------------------ hasil Stage 1-3
    if active('evaluasi'):
        header('evaluasi')
        if not os.path.exists(os.path.join(PIPE, 'SELESAI')):
            print('[evaluasi] Stage 3 belum selesai, dilewati')
        elif not done('evaluasi', os.path.join(HASIL, 'ringkasan_stage1_3.txt')):
            run('evaluasi', 'evaluasi_pipeline.py', ['--folder', PIPE, '--prefix', a.prefix, '--meta', META,
                                                     '--out', HASIL, '--n_boot', a.n_boot])

    # 5 ------------------------------------------------------------------ aturan FINAL baru + vs baseline
    if active('laporan'):
        header('laporan')
        if not os.path.exists(os.path.join(HASIL, 'ringkasan_stage1_3.txt')):
            print('[laporan] hasil evaluasi belum ada, dilewati')
        else:
            run('laporan', 'perbaikan_stage23.py', ['--hasil', HASIL, '--out', os.path.join(W, 'perbaikan'),
                                                    '--n_boot', a.n_boot])
            if os.path.exists(os.path.join(a.baseline, 'per_seed.csv')):
                run('laporan', 'bandingkan_hasil.py', ['--baseline', a.baseline, '--usulan', HASIL,
                                                       '--out', os.path.join(W, 'perbandingan')])
            else:
                print('[laporan] {} tidak ada: perbandingan dengan baseline dilewati'.format(a.baseline))
            parts = [('STAGE 2 BARU - sebaran pseudo-label', os.path.join(SIM, 'simulasi.txt')),
                     ('HASIL STAGE 1 - 3 (Stage 2 baru)', os.path.join(HASIL, 'ringkasan_stage1_3.txt')),
                     ('ATURAN FINAL BARU', os.path.join(W, 'perbaikan', 'perbaikan.txt')),
                     ('VS BASELINE BELTON', os.path.join(W, 'perbandingan', 'perbandingan.txt'))]
            txt = ['LAPORAN STAGE 2 BARU -> STAGE 3', 'dibuat: ' + time.strftime('%Y-%m-%d %H:%M')]
            for title, f in parts:
                if os.path.exists(f):
                    txt += ['', '=' * 78, title, '=' * 78, open(f, encoding='utf-8').read().rstrip()]
            with open(os.path.join(W, 'LAPORAN.txt'), 'w', encoding='utf-8') as fh:
                fh.write('\n'.join(txt) + '\n')
            print('\nLaporan gabungan: ' + os.path.join(W, 'LAPORAN.txt'))
    print('\nSelesai dalam {:.1f} menit.'.format((time.time() - t0) / 60))


if __name__ == '__main__':
    main()
