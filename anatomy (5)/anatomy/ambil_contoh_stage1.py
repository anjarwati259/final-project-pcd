"""
Ambil skor per komponen Stage 1 (s_MB, head S/P/R, s_DRA, s1) dan landmark untuk beberapa gambar contoh.

Taruh file ini di folder anatomy/ (satu folder dengan export_belton.py), lalu jalankan:
  python ambil_contoh_stage1.py --work ../hasil_stage1

Hasil ada di <work>/contoh_stage1/:
  contoh_skor.csv       skor per gambar (rata-rata 10 seed) + skor per seed
  contoh_landmark.csv   landmark gambar asli dan hasil penyejajaran
  gambar/               foto asli, overlay landmark, dan gambar tersejajar untuk setiap contoh
Kirim folder contoh_stage1 (di-zip) untuk dimasukkan ke slide.
"""
import argparse
import json
import os
import shutil

import numpy as np
import pandas as pd

import export_belton as EB

CONTOH = ['0/9956295L.png', '1/9649602R.png', '2/9451546L.png', '3/9484333L.png', '4/9669124R.png']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--work', default='../hasil_stage1', help='folder hasil Run_all.py')
    ap.add_argument('--data', default=None, help='folder data asli (berisi train/ val/ test/); default dibaca dari Run_all')
    ap.add_argument('--split', default='test')
    ap.add_argument('--ids', default=','.join(CONTOH), help='daftar id dipisah koma, format grade/nama.png')
    ap.add_argument('--winner', default=None,
                    help='spesifikasi Stage 1; default dibaca dari hasil_akhir/ekspor.json, kalau tidak ada fusi_utama+k1c')
    ap.add_argument('--band', type=float, default=32)
    ap.add_argument('--pad', type=float, default=8)
    a = ap.parse_args()
    ids = [i.strip() for i in a.ids.split(',') if i.strip()]
    out = os.path.join(a.work, 'contoh_stage1')
    os.makedirs(os.path.join(out, 'gambar'), exist_ok=True)

    # ------------------------------------------------------------------ skor per komponen
    k1 = json.load(open(os.path.join(a.work, 'k1_out', 'seeds', 'keputusan_k1.json'), encoding='utf-8'))
    # sama dengan Run_all.py: export_belton.py --winner fusi_<DRA_PRESET>+<K1_VARIAN>
    f_eks = os.path.join(a.work, 'hasil_akhir', 'stage1', 'ekspor.json')
    if a.winner:
        win = a.winner
    elif os.path.exists(f_eks):
        win = json.load(open(f_eks, encoding='utf-8'))['pemenang']
    else:
        win = 'fusi_utama+k1c'
    print('Spesifikasi Stage 1:', win)
    comps = {kind: EB.Component(kind, name, a.work, k1, a.band, a.pad) for kind, name in EB.parse_winner(win, k1)}
    if set(comps) != {'k1', 'dra'}:
        raise SystemExit('Spesifikasi {} tidak berisi memory bank + DRA-OA. Jalankan dengan --winner fusi_utama+k1c'.format(win))
    dra = comps['dra']
    heads = dra.kep.get('kepala', ['S', 'P', 'R'])
    print('Komponen:', ' + '.join(c.label() for c in comps.values()))

    rows = []
    for s in k1['seeds']:
        mb_raw, lab = comps['k1'].raw(a.split, s)
        mb_z, _ = comps['k1'].z(a.split, s)
        dra_z, _ = dra.z(a.split, s)
        dra_raw, _ = dra.raw(a.split, s)
        f = os.path.join(a.work, 'k2_out', 'dra', dra.name, 'scores_{}_seed_{}.csv'.format(a.split, s))
        hd = pd.read_csv(f)
        hd['id'] = hd['id'].map(EB.ES.norm_id)
        hd = hd.drop_duplicates('id').set_index('id')
        for i in ids:
            if i not in mb_raw.index:
                print('  [!] {} tidak ada di split {}'.format(i, a.split))
                continue
            r = dict(seed=s, id=i, kl=int(lab[i]), s_MB=float(mb_raw[i]), z_MB=float(mb_z[i]),
                     s_DRA=float(dra_raw[i]), z_DRA=float(dra_z[i]))
            for h in heads:
                r['head_' + h] = float(hd.loc[i, h])
            r['s1'] = (r['z_MB'] + r['z_DRA']) / 2
            rows.append(r)
    per_seed = pd.DataFrame(rows)
    rata = per_seed.drop(columns='seed').groupby(['id', 'kl'], as_index=False).mean()
    ens_f = os.path.join(a.work, 'hasil_akhir', 'stage1', 'ensemble_{}.csv'.format(a.split))
    if os.path.exists(ens_f):    # persentil s1 terhadap semua gambar split ini
        ens = pd.read_csv(ens_f)
        rata['persen_lebih_tinggi'] = [round(100 * float((ens['score'] < v).mean()), 1) for v in rata['s1']]
    rata = rata.sort_values('kl')
    rata.round(4).to_csv(os.path.join(out, 'contoh_skor.csv'), index=False)
    per_seed.round(4).to_csv(os.path.join(out, 'contoh_skor_per_seed.csv'), index=False)
    print(rata.round(3).to_string(index=False))

    # ------------------------------------------------------------------ landmark + gambar
    AO = os.path.join(a.work, 'anatomy_out', a.split)
    AL = os.path.join(a.work, 'aligned', a.split)
    lm = pd.read_csv(os.path.join(AO, 'landmarks.csv'))
    lm['id'] = lm['id'].map(EB.ES.norm_id)
    al = pd.read_csv(os.path.join(AL, 'aligned_landmarks.csv'))
    al['id'] = al['id'].map(EB.ES.norm_id)
    keep_lm = ['id', 'knee', 'medial_on', 'angle_deg', 'x_left', 'x_right', 'x_center', 'y_joint_left', 'y_joint_right',
               'y_joint_center', 'jsw_medial_min', 'jsw_lateral_min', 'flags']
    keep_al = ['id', 'flipped', 'angle_deg', 'res_joint_y_medial', 'res_joint_y_lateral']
    L = lm[lm['id'].isin(ids)][[c for c in keep_lm if c in lm]].merge(
        al[al['id'].isin(ids)][[c for c in keep_al if c in al]].rename(columns={'angle_deg': 'sudut_putar'}),
        on='id', how='left')
    L.to_csv(os.path.join(out, 'contoh_landmark.csv'), index=False)
    print(L.to_string(index=False))

    data = a.data
    for i in ids:
        g, name = i.split('/')
        stem = os.path.splitext(name)[0]
        tag = 'KL{}_{}'.format(g, stem)
        for src, dst in ((os.path.join(AO, 'overlay', 'KL' + g, stem + '.png'), tag + '_landmark.png'),
                         (os.path.join(AL, g, name), tag + '_tersejajar.png')):
            if os.path.exists(src):
                shutil.copy(src, os.path.join(out, 'gambar', dst))
            else:
                print('  [!] tidak ada', src)
        if data and os.path.exists(os.path.join(data, a.split, g, name)):
            shutil.copy(os.path.join(data, a.split, g, name), os.path.join(out, 'gambar', tag + '_asli.png'))
    print('\nSelesai ->', out)


if __name__ == '__main__':
    main()