"""
run_kurva_label.py - Langkah 2 kurva jumlah label: jalankan Stage 1 usulan, CNN, dan DRA asli untuk setiap jumlah label.

Syarat: buat_meta_label.py sudah dijalankan (ada <root>/n<K>/meta/).

Yang dipakai ulang dari run utama (--base, tidak disalin, tidak diubah):
  anatomy_out/ (landmark), aligned/ (gambar tersejajar), k2_out/bank_bersih/ (bank taji).
Ketiganya sama untuk semua jumlah label, jadi tidak perlu dihitung ulang.

Yang dijalankan untuk setiap K, hasil di <root>/n<K>/:
  1. memory bank k1c          -> k1_out/seeds/          (run_seeds.py, sama seperti Run_all.py)
  2. DRA-OA preset utama      -> k2_out/dra/utama/      (train_dra_oa.py, --taji_dari seed)
  3. CNN supervised           -> kelompok_C/cnn/        (kelompok_C.py)
  4. DRA asli                 -> kelompok_C/dra_asli/   (kelompok_C.py)
Langkah yang hasilnya sudah ada dilewati, jadi script aman dijalankan ulang setelah berhenti di tengah.

PENTING: bank taji per titik hanya berisi taji dari OA berlabel milik titik itu (--taji_dari seed).
Karena itu titik 30 di sini BERBEDA dari hasil utama paper (yang memakai bank taji pool 150).

Contoh (dari folder anatomy):
    python run_kurva_label.py --data ..\\ss_fewsome\\data --base ..\\hasil_stage1 --root ..\\hasil_label
    python run_kurva_label.py --data ..\\ss_fewsome\\data --base ..\\hasil_stage1 --root ..\\hasil_label --jumlah 10,30,90
    python run_kurva_label.py ... --metode usulan            (hanya metode usulan)
    python run_kurva_label.py ... --cetak_saja 1             (hanya menampilkan perintah, tidak menjalankan)
"""
import argparse
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
SEEDS = [1001, 138647, 193, 34, 44, 71530, 875688, 8765, 985772, 244959]
SPLITS = ('val', 'test')
K1_VARIAN, DRA_PRESET = 'k1c', 'utama'          # komponen metode usulan (sama dengan Run_all.py)


class Runner:
    def __init__(self, logdir, cetak_saja=False):
        self.logdir, self.cetak_saja = logdir, cetak_saja
        os.makedirs(logdir, exist_ok=True)

    def __call__(self, step, script, args):
        cmd = [sys.executable, '-u', os.path.join(HERE, script)] + [str(x) for x in args]
        print('\n$ ' + ' '.join(cmd), flush=True)
        if self.cetak_saja:
            return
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


def ada(*paths):
    return all(os.path.exists(p) for p in paths)


def main():
    ap = argparse.ArgumentParser(description='Kurva jumlah label: Stage 1 usulan, CNN, DRA asli')
    ap.add_argument('--data', required=True, help='dataset asli (train/ val/ test/), sama dengan run utama')
    ap.add_argument('--base', required=True, help='folder run utama, mis. ..\\hasil_stage1')
    ap.add_argument('--root', required=True, help='folder induk hasil kurva label (sama dengan buat_meta_label.py)')
    ap.add_argument('--jumlah', default='10,20,30,60,90')
    ap.add_argument('--metode', default='usulan,cnn,dra_asli', help='pilihan: usulan, cnn, dra_asli')
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--pretrained', type=int, default=1)
    ap.add_argument('--iters', type=int, default=1000, help='iterasi DRA-OA per seed (sama dengan run utama)')
    ap.add_argument('--n_boot', type=int, default=1000)
    ap.add_argument('--cepat', type=int, default=0, help='1 = uji cepat (DRA-OA 30 iterasi); hasil tidak untuk dilaporkan')
    ap.add_argument('--cetak_saja', type=int, default=0, help='1 = hanya tampilkan perintah')
    a = ap.parse_args()
    if a.cepat:
        a.iters, a.n_boot = min(a.iters, 30), min(a.n_boot, 50)

    D, B, R = os.path.abspath(a.data), os.path.abspath(a.base), os.path.abspath(a.root)
    AO, AL = os.path.join(B, 'anatomy_out'), os.path.join(B, 'aligned')
    K2_BASE = os.path.join(B, 'k2_out')
    LM_TRAIN = os.path.join(AO, 'train', 'landmarks.csv')
    for p, saran in ((os.path.join(AL, 'train', 'aligned_landmarks.csv'), 'langkah penyejajaran Run_all.py'),
                     (LM_TRAIN, 'langkah lokalisasi Run_all.py'),
                     (os.path.join(K2_BASE, 'bank_bersih', 'osteophyte_bank.csv'), 'langkah bank_taji Run_all.py')):
        if not os.path.exists(p):
            raise SystemExit('Tidak ada {} (dari run utama: {})'.format(p, saran))

    jumlah = sorted({int(x) for x in a.jumlah.split(',') if x.strip()})
    metode = [m.strip() for m in a.metode.split(',') if m.strip()]
    for m in metode:
        if m not in ('usulan', 'cnn', 'dra_asli'):
            raise SystemExit('Metode tidak dikenal: ' + m)
    common = ['--device', a.device, '--pretrained', a.pretrained]
    t0 = time.time()

    for K in jumlah:
        W = os.path.join(R, 'n{}'.format(K))
        M = os.path.join(W, 'meta')
        if not ada(*[os.path.join(M, 'oa_seed_{}.csv'.format(s)) for s in SEEDS]):
            raise SystemExit('Folder meta {} belum lengkap. Jalankan buat_meta_label.py dulu.'.format(M))
        run = Runner(os.path.join(W, 'log'), a.cetak_saja)
        print('\n' + '#' * 78 + '\n# JUMLAH LABEL: {} OA berlabel per seed  ->  {}\n'.format(K, W) + '#' * 78, flush=True)
        with open(os.path.join(W, 'config_kurva_label.json'), 'w', encoding='utf-8') as f:
            json.dump(dict(vars(a), K=K, k1_varian=K1_VARIAN, dra_preset=DRA_PRESET, taji_dari='seed'), f, indent=1)

        if 'usulan' in metode:
            # 1) memory bank k1c (hanya val & test; skor train tidak dibutuhkan untuk kurva)
            K1 = os.path.join(W, 'k1_out', 'seeds')
            kj = os.path.join(K1, 'keputusan_k1.json')
            have = set(json.load(open(kj, encoding='utf-8'))['varian']) if os.path.exists(kj) else set()
            if K1_VARIAN in have:
                print('[n{} memory bank] sudah ada, dilewati'.format(K))
            else:
                run('memory_bank', 'run_seeds.py', ['--seeds', 'all', '--variants', K1_VARIAN, '--out', K1,
                                                    '--meta_path', M, '--data', D, '--aligned', AL, '--anatomy_out', AO,
                                                    '--n_boot', a.n_boot, '--hanya_val', 1] + common)
            # 2) DRA-OA utama dengan bank taji per titik
            DRA = os.path.join(W, 'k2_out', 'dra')
            need = [os.path.join(DRA, DRA_PRESET, 'keputusan.json')] + [
                os.path.join(DRA, DRA_PRESET, 'scores_{}_seed_{}.csv'.format(sp, s)) for sp in SPLITS for s in SEEDS]
            if ada(*need):
                print('[n{} DRA-OA] sudah ada, dilewati'.format(K))
            else:
                run('dra_oa', 'train_dra_oa.py', ['--preset', DRA_PRESET, '--bank_root', K2_BASE, '--out_root', DRA,
                                                  '--img_root', D, '--meta_path', M, '--landmarks', LM_TRAIN,
                                                  '--seeds', 'all', '--iters', a.iters, '--n_boot', a.n_boot,
                                                  '--score_train', 0, '--hanya_val', 1, '--taji_dari', 'seed'] + common)

        for m in ('cnn', 'dra_asli'):
            if m not in metode:
                continue
            out = os.path.join(W, 'kelompok_C')
            if ada(os.path.join(out, m, 'hasil', 'ringkasan.csv')):
                print('[n{} {}] sudah ada, dilewati'.format(K, m))
                continue
            run(m, 'kelompok_C.py', ['--model', m, '--data', D, '--meta', M, '--out', out, '--n_boot', a.n_boot,
                                     '--device', 'cuda:0' if a.device == 'cuda' else a.device])

    print('\nSelesai dalam {:.1f} menit. Lanjut: python rangkum_kurva_label.py --root {}'.format(
        (time.time() - t0) / 60, a.root))


if __name__ == '__main__':
    main()
