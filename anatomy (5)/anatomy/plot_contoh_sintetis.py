"""
Gambar contoh OA sintetis untuk paper (Bagian 3.5), format memanjang (satu lebar halaman).

Isi gambar:
    kiri  : satu lutut normal -> sintetis grade 1..4 (baris atas: area sendi + bagian yang diubah generator,
            baris bawah: perbesaran kotak kuning)
    kanan : contoh potongan taji 32 x 32 dari bank taji (diambil dari OA asli)

Memakai generator yang sama dengan make_synthetic_oa.py (OAGenerator, bank_bersih, taji + JSN).
TIDAK PERLU RUNNING ULANG pipeline; yang dibutuhkan hanya hasil Run_all.py yang sudah ada:
    hasil_stage1/k2_out/bank_bersih/osteophyte_bank.csv
    hasil_stage1/anatomy_out/train/landmarks.csv (+ folder curves/)
    hasil_stage1/meta/train_seed_*.csv
dan folder data/ (train/0..4).

Cara pakai (taruh di folder anatomy/, sejajar make_synthetic_oa.py):
    python plot_contoh_sintetis.py --data ../data
    python plot_contoh_sintetis.py --data ../data --seed 3            # coba lutut / taji lain
    python plot_contoh_sintetis.py --data ../data --id 0/9001695L.png
    python plot_contoh_sintetis.py --data ../data --grades 2,3,4      # tanpa grade 1 (lebih ringkas)
Hasil: <root>/gambar_paper/contoh_oa_sintetis.png (300 dpi), .pdf, dan _info.csv
Tip: jalankan beberapa --seed lalu pilih yang tajinya paling jelas.
"""

import argparse
import os
import sys

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
from matplotlib.patches import Patch, Rectangle

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..'))
sys.path.insert(0, HERE)
from make_synthetic_oa import OAGenerator, norm_id, pool_normals  # noqa: E402

NAMA_ROI = {'medial_fem': 'medial femur', 'medial_tib': 'medial tibia',
            'lateral_fem': 'lateral femur', 'lateral_tib': 'lateral tibia'}
MERAH = '#D62828'


def y_sendi(gen, i, h):
    try:
        r = gen.lm.loc[norm_id(i)]
        ys = [float(r['y_joint_left']), float(r['y_joint_right'])]
        ys = [y for y in ys if np.isfinite(y)]
        if ys:
            return int(round(np.mean(ys)))
    except (KeyError, ValueError, TypeError):
        pass
    return h // 2


def kotak_zoom(taji, mask, yc, shape, lebar, tinggi, sisi=None):
    """Kotak perbesaran berukuran tetap, berpusat di TAJI (bukan di penyempitan celah).
    taji: daftar dict dengan cx, cy dari info generator. sisi: 'kiri'/'kanan' supaya semua panel
    diperbesar di sisi lutut yang sama. Mengembalikan (x0, y0, lebar, tinggi, sisi)."""
    H, W = shape
    pts = [(t['cx'], t['cy']) for t in taji if 'cx' in t and np.isfinite(t['cx'])]
    if pts:
        if sisi is None:                                   # sisi dengan taji terbanyak
            kiri = sum(x < W / 2 for x, _ in pts)
            sisi = 'kiri' if kiri >= len(pts) - kiri else 'kanan'
        pilih = [(x, y) for x, y in pts if (x < W / 2) == (sisi == 'kiri')] or pts
        cx, cy = np.mean([x for x, _ in pilih]), np.mean([y for _, y in pilih])
    else:                                                  # tidak ada taji: pakai bagian yang diubah
        ys, xs = np.nonzero(mask > 0.2)
        cx = np.median(xs) if len(xs) else W / 2
        cy = np.median(ys) if len(ys) else yc
        sisi = sisi or ('kiri' if cx < W / 2 else 'kanan')
    x0 = int(np.clip(round(cx - lebar / 2), 0, W - lebar))
    y0 = int(np.clip(round(cy - tinggi / 2), 0, H - tinggi))
    return x0, y0, lebar, tinggi, sisi


def tampil(ax, im, mask=None):
    ax.imshow(im, cmap='gray', vmin=0, vmax=255, interpolation='lanczos')
    if mask is not None and mask.max() > 0.2:
        m = (mask > 0.2).astype(float)
        ax.imshow(np.ma.masked_where(m == 0, m), cmap=plt.matplotlib.colors.ListedColormap([MERAH]),
                  alpha=0.35, interpolation='nearest')
        ax.contour(m, levels=[0.5], colors=[MERAH], linewidths=0.8)
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


def pilih_target(gen, a, rng, grades):
    """Pilih lutut normal yang hasil grade tertingginya punya cukup taji dan penyempitan celah."""
    if a.id:
        return norm_id(a.id)
    cand = [i for i in pool_normals(a.meta + '/') if gen.valid_target(i)]
    rng.shuffle(cand)
    g = max(grades)
    for i in cand[:60]:
        r = gen.synthesize(gen.read(i), i, g, np.random.default_rng(a.seed * 1000 + g), return_info=True)
        if r['n_taji'] >= min(3, g - 1) and r['jsn_frac'] > 0:
            return i
    return cand[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default=os.path.join(ROOT, 'data'))
    ap.add_argument('--stage1', default=os.path.join(ROOT, 'hasil_stage1'))
    ap.add_argument('--id', default='', help='id lutut normal, mis. 0/9001695L.png (kosong = dipilih otomatis)')
    ap.add_argument('--grades', default='1,2,3,4')
    ap.add_argument('--n_taji', type=int, default=4, help='jumlah contoh potongan taji di sisi kanan')
    ap.add_argument('--half', type=int, default=60, help='setengah tinggi area sendi yang ditampilkan (piksel)')
    ap.add_argument('--zoom', default='64x48', help='ukuran kotak perbesaran LEBARxTINGGI (piksel); kecil = lebih dekat')
    ap.add_argument('--zoom_sama', type=int, default=0,
                    help='1 = kotak perbesaran sama untuk semua panel; 0 = tiap grade mengikuti tajinya sendiri (disarankan)')
    ap.add_argument('--lebar', type=float, default=7.2, help='lebar gambar (inci); 7.2 = satu lebar halaman')
    ap.add_argument('--garis_zoom', type=int, default=0, help='1 = tampilkan juga garis merah di baris perbesaran')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--out', default=os.path.join(ROOT, 'gambar_paper'))
    a = ap.parse_args()

    S = os.path.abspath(a.stage1)
    a.meta = os.path.join(S, 'meta')
    lm = os.path.join(S, 'anatomy_out', 'train', 'landmarks.csv')
    bank = os.path.join(S, 'k2_out', 'bank_bersih')
    for p in (a.meta, lm, bank):
        if not os.path.exists(p):
            sys.exit('Tidak ditemukan: {}\nCek argumen --stage1.'.format(p))
    grades = [int(g) for g in a.grades.split(',')]
    zw, zh = [int(v) for v in a.zoom.lower().split('x')]

    gen = OAGenerator(bank, img_root=a.data, landmarks=lm, meta_path=a.meta + '/')
    rng = np.random.default_rng(a.seed)
    i = pilih_target(gen, a, rng, grades)
    img = gen.read(i)
    H, W = img.shape
    yc = y_sendi(gen, i, H)
    print('Lutut normal:', i)

    # --- sintesis (rng sama per grade supaya bisa diulang)
    panel = [dict(judul='Normal', sub='', img=img, mask=np.zeros(img.shape, np.float32), taji=[])]
    info = []
    for g in grades:
        r = gen.synthesize(img, i, g, np.random.default_rng(a.seed * 1000 + g), return_info=True)
        sub = '{} taji, celah −{:.0f}%'.format(r['n_taji'], 100 * r['jsn_frac'])
        panel.append(dict(judul='Grade {}'.format(g), sub=sub, img=r['img'], mask=r['mask'], taji=r['info']['taji']))
        info.append(dict(id=i, grade=g, n_taji=r['n_taji'], jsn_frac=r['jsn_frac'],
                         taji=';'.join('{}<-{}'.format(t['roi'], t['src']) for t in r['info']['taji'])))
        print('  grade {}: {}'.format(g, sub))

    y0 = int(np.clip(yc - a.half, 0, H - 2 * a.half))
    y1 = y0 + 2 * a.half
    # kotak perbesaran: sisi lutut ditentukan dari grade tertinggi, lalu dipakai untuk semua panel
    *kotak_ref, sisi = kotak_zoom(panel[-1]['taji'], panel[-1]['mask'], yc, (H, W), zw, zh)
    for p in panel:
        if a.zoom_sama or not p['taji']:
            p['kotak'] = tuple(kotak_ref)
        else:
            p['kotak'] = tuple(kotak_zoom(p['taji'], p['mask'], yc, (H, W), zw, zh, sisi)[:4])
    panel[0]['kotak'] = tuple(kotak_ref)

    # --- contoh taji dari bank (variasi ROI)
    b = gen.bank.sample(frac=1, random_state=a.seed)
    contoh = []
    for roi in NAMA_ROI:                                  # satu per ROI dulu, lalu sisanya acak
        s = b[b.roi == roi]
        if len(s):
            contoh.append(s.iloc[0])
    contoh += [r for _, r in b.iterrows() if not any(r.name == c.name for c in contoh)][:max(0, a.n_taji - len(contoh))]
    contoh = contoh[:a.n_taji]
    P = gen.patch // 2

    # --- tata letak: [lutut normal + grade] | [bank taji]
    nk = len(panel)
    nb_col = 2
    nb_row = int(np.ceil(len(contoh) / nb_col))
    tinggi_atas = (y1 - y0) / W
    tinggi_bawah = zh / zw
    fig_w = a.lebar
    kolom_w = fig_w * 0.78 / nk
    fig_h = kolom_w * (tinggi_atas + tinggi_bawah) + 0.85
    fig = plt.figure(figsize=(fig_w, fig_h))
    gs = GridSpec(1, 2, width_ratios=[0.78, 0.22], wspace=0.08, left=0.01, right=0.99, top=0.82, bottom=0.12)
    gl = GridSpecFromSubplotSpec(2, nk, subplot_spec=gs[0], height_ratios=[tinggi_atas, tinggi_bawah],
                                 hspace=0.05, wspace=0.03)
    for c, p in enumerate(panel):
        ax = fig.add_subplot(gl[0, c])
        tampil(ax, p['img'][y0:y1], p['mask'][y0:y1])
        zx, zy, zw_, zh_ = p['kotak']
        ax.add_patch(Rectangle((zx - 0.5, zy - y0 - 0.5), zw_, zh_, fill=False, ec='#F2C200', lw=0.9, ls='--'))
        ax.set_title(p['judul'] + ('\n' + p['sub'] if p['sub'] else '\n '), fontsize=7.5, pad=3)
        axz = fig.add_subplot(gl[1, c])
        tampil(axz, p['img'][zy:zy + zh_, zx:zx + zw_], p['mask'][zy:zy + zh_, zx:zx + zw_] if a.garis_zoom else None)
        for s in axz.spines.values():
            s.set_visible(True)
            s.set(color='#F2C200', lw=0.9, ls='--')
    gr = GridSpecFromSubplotSpec(nb_row + 1, nb_col, subplot_spec=gs[1], hspace=0.35, wspace=0.12,
                                 height_ratios=[0.35] + [1] * nb_row)
    for k, r in enumerate(contoh):
        src = gen.read(r['id'])
        pad = cv2.copyMakeBorder(src, P, P, P, P, cv2.BORDER_REFLECT)
        x, y = int(round(r['cx'])) + P, int(round(r['cy'])) + P
        ax = fig.add_subplot(gr[k // nb_col + 1, k % nb_col])
        tampil(ax, pad[y - P:y + P, x - P:x + P])
        ax.set_title('{}, KL{}'.format(NAMA_ROI.get(r['roi'], r['roi']), int(r['kl'])), fontsize=5.5, pad=2)
    # judul blok kanan
    pos = gs[1].get_position(fig)
    fig.text((pos.x0 + pos.x1) / 2, 0.93, 'Contoh bank taji\n(32 \u00d7 32 piksel)',
             ha='center', va='top', fontsize=7.5)
    fig.legend(handles=[Patch(facecolor=MERAH, alpha=0.35, edgecolor=MERAH, label='bagian yang diubah generator'),
                        Patch(facecolor='none', edgecolor='#F2C200', ls='--', label='area perbesaran')],
               loc='lower center', ncol=2, fontsize=7, frameon=False, bbox_to_anchor=(0.4, 0.0))

    os.makedirs(a.out, exist_ok=True)
    base = os.path.join(a.out, 'contoh_oa_sintetis')
    fig.savefig(base + '.png', dpi=300)
    fig.savefig(base + '.pdf')
    pd.DataFrame(info).to_csv(base + '_info.csv', index=False)
    print('Tersimpan: {}.png, .pdf, _info.csv'.format(base))


if __name__ == '__main__':
    main()