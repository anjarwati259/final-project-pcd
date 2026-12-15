"""
run_ideA.py - SATU PERINTAH untuk ide A: 263 pseudo-label DCRL iterasi 2 dari GABUNGAN skor Stage 1 + DCRL iterasi 1.

Memakai ulang Stage 1 dan DCRL iterasi 1 dari run usulan yang sudah ada (tidak dilatih ulang). Yang dilatih hanya
DCRL iterasi 2 (5 seed) dan prediktor parah (5 seed). Kode Belton tidak diubah.

LANGKAH (untuk --mulai_dari / --sampai):
  1 cek       ideA.py -> grade asli 263 pseudo-label: iterasi 1 saja vs Stage 1 saja vs gabungan (tanpa training)
  2 siapkan   folder kerja baru; salin Stage 1 + DCRL iterasi 1 dari run lama
  3 stage3    main.py Belton --train_ss 0 --stage2 0, pseudo-label iterasi 2 = gabungan (iterasi 2, parah, FINAL)
  4 evaluasi  evaluasi_pipeline.py
  5 laporan   perbaikan_stage23.py + bandingkan_hasil.py (vs baseline dan vs usulan lama, bila ada)

Dari folder anatomy:
  python run_ideA.py --sampai cek      # lihat dulu kualitas pseudo-label (detik)
  python run_ideA.py                   # lanjut semua (sekitar 2-3 hari)
"""

import argparse
import os
import shutil
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..'))
STEPS = ['cek', 'siapkan', 'stage3', 'evaluasi', 'laporan']
SALIN = [('dfs', 'ss'), ('results', 'ss'), ('dfs', 'stage2'), ('logs', 'stage2'), ('results', 'stage2'),
         ('label_details', 'stage2')]


def main():
    ap = argparse.ArgumentParser(description='Ide A: pseudo-label iterasi 2 dari gabungan Stage 1 + DCRL iterasi 1')
    old = os.path.join(ROOT, 'hasil_stage1', 'pipeline_old')
    ap.add_argument('--pipeline', default=old if os.path.isdir(old) else os.path.join(ROOT, 'hasil_stage1', 'pipeline'),
                    help='run usulan lama (berisi outputs/dfs/ss dan DCRL iterasi 1: dfs/stage2, logs/stage2)')
    ap.add_argument('--meta', default=os.path.join(ROOT, 'hasil_stage1', 'meta'))
    ap.add_argument('--data', default=os.path.join(ROOT, 'ss_fewsome', 'data'))
    ap.add_argument('--belton_main', default=os.path.join(ROOT, 'ss_fewsome', 'main.py'))
    ap.add_argument('--work', default=os.path.join(ROOT, 'hasil_ideA'))
    ap.add_argument('--baseline', default=os.path.join(HERE, 'hasil_baseline'), help='hasil evaluasi baseline (opsional)')
    ap.add_argument('--usulan_lama', default=os.path.join(HERE, 'hasil_usulan'), help='hasil evaluasi usulan lama (opsional)')
    ap.add_argument('--prefix', default='usulan_')
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--n_boot', type=int, default=1000)
    ap.add_argument('--mulai_dari', default=STEPS[0], choices=STEPS)
    ap.add_argument('--sampai', default=STEPS[-1], choices=STEPS)
    ap.add_argument('--ulang', default='', help='langkah yang dipaksa diulang, dipisah koma')
    a = ap.parse_args()

    W = os.path.abspath(a.work)
    PIPE, HASIL, LOG, CEK = (os.path.join(W, x) for x in ('pipeline', 'hasil', 'log', 'cek_ideA'))
    os.makedirs(LOG, exist_ok=True)
    ulang = {s.strip() for s in a.ulang.split(',') if s.strip()}
    i0, i1 = STEPS.index(a.mulai_dari), STEPS.index(a.sampai)
    data = a.data.replace('\\', '/').rstrip('/') + '/'
    meta = a.meta.replace('\\', '/').rstrip('/') + '/'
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

    for f in (a.pipeline, a.meta, a.data, a.belton_main, os.path.join(a.pipeline, 'outputs', 'logs', 'stage2')):
        if not os.path.exists(f):
            raise SystemExit('Tidak ditemukan: {!r}  (atur dengan --pipeline / --meta / --data / --belton_main)'.format(f))

    # 1 ------------------------------------------------------------------ cek tanpa training
    if active('cek'):
        header('cek')
        if not done('cek', os.path.join(CEK, 'cek_ideA.txt')):
            run('cek', 'ideA.py', ['--pipeline', a.pipeline, '--meta', a.meta, '--prefix', a.prefix, '--out', CEK])
        else:
            print(open(os.path.join(CEK, 'cek_ideA.txt'), encoding='utf-8').read())

    # 2 ------------------------------------------------------------------ folder kerja: Stage 1 + DCRL iterasi 1
    if active('siapkan'):
        header('siapkan')
        for sub in SALIN:
            src, dst = os.path.join(a.pipeline, 'outputs', *sub), os.path.join(PIPE, 'outputs', *sub)
            if os.path.isdir(src) and not done('siapkan ' + '/'.join(sub), dst):
                shutil.copytree(src, dst)
                print('  disalin: {} -> {}'.format(src, dst))

    # 3 ------------------------------------------------------------------ DCRL iterasi 2 + prediktor parah + FINAL
    if active('stage3'):
        header('stage3')
        sel = os.path.join(PIPE, 'SELESAI')
        if not done('stage3', sel):
            run('stage3', 'main_stage2baru.py',
                ['--belton_main', os.path.abspath(a.belton_main), '--pseudo', 'belton', '--iter2', 'gabungan',
                 '--parah', 'belton', '--', '--train_ss', 0, '--stage2', 0, '--model_name', a.prefix,
                 '--data_path', data, '--train_ids_path', meta, '--device', a.device], cwd=PIPE)
            kurang = [s for s in ('stage3', 'stage_severe_pred') if not os.listdir(os.path.join(PIPE, 'outputs', 'dfs', s))]
            if kurang:
                raise SystemExit('[GAGAL] main.py selesai tanpa hasil {}. Lihat {}'.format(
                    ', '.join(kurang), os.path.join(LOG, 'stage3.log')))
            open(sel, 'w').write(time.strftime('%Y-%m-%d %H:%M'))

    # 4 ------------------------------------------------------------------ hasil
    if active('evaluasi'):
        header('evaluasi')
        if not os.path.exists(os.path.join(PIPE, 'SELESAI')):
            print('[evaluasi] Stage 3 belum selesai, dilewati')
        elif not done('evaluasi', os.path.join(HASIL, 'ringkasan_stage1_3.txt')):
            run('evaluasi', 'evaluasi_pipeline.py', ['--folder', PIPE, '--prefix', a.prefix, '--meta', a.meta,
                                                     '--out', HASIL, '--n_boot', a.n_boot])

    # 5 ------------------------------------------------------------------ laporan
    if active('laporan'):
        header('laporan')
        if not os.path.exists(os.path.join(HASIL, 'ringkasan_stage1_3.txt')):
            print('[laporan] hasil evaluasi belum ada, dilewati')
        else:
            run('laporan', 'perbaikan_stage23.py', ['--hasil', HASIL, '--out', os.path.join(W, 'perbaikan'), '--n_boot', a.n_boot])
            for nama, ref in (('vs_baseline', a.baseline), ('vs_usulan_lama', a.usulan_lama)):
                if os.path.exists(os.path.join(ref, 'per_seed.csv')):
                    run('laporan', 'bandingkan_hasil.py', ['--baseline', ref, '--usulan', HASIL, '--out', os.path.join(W, nama)])
                else:
                    print('[laporan] {} tidak ada: {} dilewati'.format(ref, nama))
            parts = [('IDE A - cek pseudo-label iterasi 2', os.path.join(CEK, 'cek_ideA.txt')),
                     ('HASIL STAGE 1 - 3 (ide A)', os.path.join(HASIL, 'ringkasan_stage1_3.txt')),
                     ('ATURAN FINAL BARU', os.path.join(W, 'perbaikan', 'perbaikan.txt')),
                     ('VS BASELINE BELTON', os.path.join(W, 'vs_baseline', 'perbandingan.txt')),
                     ('VS USULAN LAMA (pembanding = usulan lama)', os.path.join(W, 'vs_usulan_lama', 'perbandingan.txt'))]
            txt = ['LAPORAN IDE A', 'dibuat: ' + time.strftime('%Y-%m-%d %H:%M')]
            for title, f in parts:
                if os.path.exists(f):
                    txt += ['', '=' * 78, title, '=' * 78, open(f, encoding='utf-8').read().rstrip()]
            with open(os.path.join(W, 'LAPORAN.txt'), 'w', encoding='utf-8') as fh:
                fh.write('\n'.join(txt) + '\n')
            print('\nLaporan gabungan: ' + os.path.join(W, 'LAPORAN.txt'))
    print('\nSelesai dalam {:.1f} menit.'.format((time.time() - t0) / 60))


if __name__ == '__main__':
    main()
