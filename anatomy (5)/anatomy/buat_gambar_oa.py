"""
buat_gambar_metode.py - Gambar langkah demi langkah untuk bagian Metode paper.

Menghasilkan (masing-masing PNG 350 dpi + PDF):
  fig2_penyejajaran : 3 lutut asli + landmark (atas) dan hasil penyejajarannya (bawah)
  fig3_stage1       : satu lutut normal dan satu lutut OA melewati Stage 1
                      (gambar tersejajar | peta grade memory bank | peta head S, P, R DRA-OA | skor s1)
  fig4_oa_sintetis  : satu lutut normal -> OA sintetis grade 2, 3, 4, ditambah contoh isi bank taji

Semua gambar memakai HASIL RUN YANG SUDAH ADA (tidak melatih ulang apa pun):
  - landmark & penyejajaran : localize_joint.py + align_joint.py (dihitung ulang untuk 3 gambar saja)
  - peta memory bank        : <work>/k1_out/seeds/<folder k1c>/seed_<seed>_test/maps_test.npz
  - peta head DRA-OA        : <work>/k2_out/dra/utama/seed_<seed>/heads.pt
  - skor s1                 : <work>/hasil_akhir/stage1/ensemble_test.csv
  - OA sintetis & bank taji : make_synthetic_oa.py + <work>/k2_out/bank_bersih

Letakkan file ini di folder yang sama dengan localize_joint.py, lalu jalankan, misalnya:
    python buat_gambar_metode.py --data ../data
    python buat_gambar_metode.py --data ../data --gambar 3 --contoh_normal 0/9001104L.png --contoh_oa 3/9005075R.png
    python buat_gambar_metode.py --data ../data --lang en --out ../gambar_paper_en

Kalau contoh gambar tidak diisi, skrip memilih sendiri:
  - Fig. 2: lutut paling miring, lutut yang paling bergeser ke atas/bawah, dan satu lutut kanan
  - Fig. 3: lutut KL0 dan KL3 dengan skor s1 di tengah-tengah (median) grade-nya, jadi bukan contoh pilihan terbaik
  - Fig. 4: lutut normal acak dari daftar normal Belton (bisa diulang dengan --seed)
"""

import argparse
import json
import os
import sys

import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Polygon, Rectangle
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import align_joint as AJ      # noqa: E402
import localize_joint as LJ   # noqa: E402

# Warna sama dengan make_figures.py (Okabe-Ito, aman buta warna)
C = dict(joint='#009E73', femur='#56B4E9', tibia='#E69F00', center='#FFFFFF', edge='#CC79A7',
         guide_h='#E69F00', guide_v='#56B4E9', band='#F0E442', medial='#D55E00', lateral='#0072B2')

TXT = {
    'id': dict(
        miring='Lutut miring', geser='Lutut bergeser', kanan='Lutut dicerminkan\n(medial di kanan)',
        asli='Sebelum', sejajar='Sesudah disejajarkan', sesudah='Sesudah',
        joint='Garis sendi', femur='Kontur femur', tibia='Kontur tibia', center='Pembagi medial/lateral',
        edge='Tepi tulang', roi_m='ROI tepi sendi medial', roi_l='ROI tepi sendi lateral', guide='Posisi kanonik (baris 133, kolom 112)',
        medial='Medial', lateral='Lateral',
        col_al='Gambar tersejajar', col_mb='Memory bank', col_s='Head S', col_p='Head P', col_r='Head R',
        col_s1='Skor Stage 1',
        row_normal='Lutut normal (KL{})', row_oa='Lutut OA (KL{})',
        smb='s_MB = {:.2f}', s1='s₁ = {:.2f}', pct='lebih tinggi dari\n{:.0f}% gambar uji',
        band='pita sendi', cb_mb='perkiraan grade', cb_dra='skor head (relatif)',
        normal='Normal', grade='Grade {}', info='{} taji{s}, celah −{:.0f}%', jamak='',
        zoom='diperbesar', mask='daerah yang diubah generator',
        bank='Contoh isi bank taji (potongan 32 × 32 piksel dari gambar OA asli)',
        roi=dict(medial_fem='medial-femur', medial_tib='medial-tibia',
                 lateral_fem='lateral-femur', lateral_tib='lateral-tibia')),
    'en': dict(
        miring='Tilted knee', geser='Shifted knee', kanan='Mirrored knee\n(medial on the right)',
        asli='Before', sejajar='After alignment', sesudah='After',
        joint='Joint line', femur='Femoral contour', tibia='Tibial contour', center='Medial/lateral split',
        edge='Bone edge', roi_m='Medial joint-margin ROI', roi_l='Lateral joint-margin ROI', guide='Canonical position (row 133, column 112)',
        medial='Medial', lateral='Lateral',
        col_al='Aligned image', col_mb='Memory bank', col_s='Head S', col_p='Head P', col_r='Head R',
        col_s1='Stage 1 score',
        row_normal='Normal knee (KL{})', row_oa='OA knee (KL{})',
        smb='s_MB = {:.2f}', s1='s₁ = {:.2f}', pct='higher than\n{:.0f}% of test images',
        band='joint band', cb_mb='estimated grade', cb_dra='head score (relative)',
        normal='Normal', grade='Grade {}', info='{} osteophyte{s}, gap −{:.0f}%', jamak='s',
        zoom='zoomed', mask='region changed by the generator',
        bank='Examples from the osteophyte bank (32 × 32 pixel crops from real OA images)',
        roi=dict(medial_fem='medial femur', medial_tib='medial tibia',
                 lateral_fem='lateral femur', lateral_tib='lateral tibia')),
}

plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8, 'axes.titlesize': 8,
                     'savefig.dpi': 350, 'pdf.fonttype': 42})


# ----------------------------------------------------------------------------- utilitas
def norm_id(x):
    return '/'.join(str(x).replace('\\', '/').split('/')[-2:])


def baca(path):
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise SystemExit('Gagal membaca gambar: ' + path)
    return img


def wajib(path, saran=''):
    if not os.path.exists(path):
        raise SystemExit('Tidak ditemukan: {}{}'.format(path, ('\n  -> ' + saran) if saran else ''))
    return path


def cari_root_data(data, split, contoh_id, maks_dalam=4):
    """Cari folder dataset yang benar-benar berisi <split>/<kelas>/<file>.
    Berguna bila --data menunjuk ke folder induk (mis. ../data padahal gambar ada di ../data/kneeKL224)."""
    rel = os.path.join(split, *contoh_id.split('/'))
    if os.path.exists(os.path.join(data, rel)):
        return data
    base = os.path.abspath(data)
    if not os.path.isdir(base):
        raise SystemExit('Folder --data tidak ada: ' + base)
    d0 = base.rstrip(os.sep).count(os.sep)
    for root, dirs, _ in os.walk(base):
        if root.count(os.sep) - d0 >= maks_dalam:
            dirs[:] = []
            continue
        if os.path.exists(os.path.join(root, rel)):
            print('  [i] gambar ditemukan di {} -> folder ini dipakai sebagai --data'.format(root))
            return root
    # tidak ketemu: bantu pengguna melihat isi foldernya
    isi = sorted(os.listdir(base))[:15]
    raise SystemExit(
        'Gambar {} tidak ditemukan di dalam {}\n'
        '  Isi folder itu: {}\n'
        '  -> Pakai --data yang SAMA dengan saat menjalankan Run_all.py '
        '(folder yang berisi train/, val/, test/ dan subfolder 0..4).'.format(rel, base, isi))


def save(fig, out, name):
    os.makedirs(out, exist_ok=True)
    for ext in ('png', 'pdf'):
        fig.savefig(os.path.join(out, name + '.' + ext), bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print('  ->', os.path.join(out, name + '.png / .pdf'))


def bersih(ax):
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


def folder(a):
    W = a.work
    return dict(M=os.path.join(W, 'meta'), AO=os.path.join(W, 'anatomy_out'), AL=os.path.join(W, 'aligned'),
                K1=os.path.join(W, 'k1_out', 'seeds'), K2=os.path.join(W, 'k2_out'),
                DRA=os.path.join(W, 'k2_out', 'dra', a.dra_preset), HASIL=os.path.join(W, 'hasil_akhir'))


def overlay(base, m, vmin, vmax, size):
    """Peta 28x28 -> ukuran gambar, dihaluskan seperti save_map() di patchcore_k1.py."""
    h = cv2.resize(np.asarray(m, np.float32), (size, size), interpolation=cv2.INTER_LINEAR)
    h = cv2.GaussianBlur(h, (0, 0), 4)
    return np.clip((h - vmin) / (vmax - vmin + 1e-8), 0, 1)


def roi_boxes(res):
    """Empat ROI tepi sendi dari localize() -> [(nama, x, y, w, h)], nama diawali medial_/lateral_/left_/right_."""
    out = []
    for k in res:
        if k.endswith('_x') and k.split('_')[0] in ('medial', 'lateral', 'left', 'right'):
            b = k[:-2]
            if b + '_w' in res:
                out.append((b, res[b + '_x'], res[b + '_y'], res[b + '_w'], res[b + '_h']))
    return out


def clahe(img):
    return cv2.createCLAHE(clipLimit=LJ.P['clahe_clip'], tileGridSize=(LJ.P['clahe_tile'],) * 2).apply(img)


# ----------------------------------------------------------------------------- Fig. 2 penyejajaran
def pilih_penyejajaran(lm):
    """Tiga contoh berbeda: paling miring, paling bergeser vertikal, dan satu lutut kanan yang lurus."""
    ok = lm[(lm['flags'].fillna('') == '') & lm['medial_on'].isin(['left', 'right'])].copy()
    if len(ok) < 3:
        ok = lm.copy()
    ok['abs_ang'] = ok['angle_deg'].astype(float).abs()
    ok['geser'] = (ok['y_joint_center'].astype(float) - ok['y_joint_center'].astype(float).median()).abs()
    pilih = []
    a = ok.sort_values('abs_ang', ascending=False).iloc[0]['id']
    pilih.append((a, 'miring'))
    rest = ok[ok['id'] != a]
    b = rest[rest['abs_ang'] < 3].sort_values('geser', ascending=False)
    b = (b if len(b) else rest.sort_values('geser', ascending=False)).iloc[0]['id']
    pilih.append((b, 'geser'))
    rest = rest[rest['id'] != b]
    c = rest[(rest['medial_on'] == 'right') & (rest['abs_ang'] < 3)]
    c = c.sort_values('geser') if len(c) else rest[rest['medial_on'] == 'right']
    c = (c if len(c) else rest).iloc[0]['id']
    pilih.append((c, 'kanan'))
    return pilih


# Tebal garis Fig. 2 (dalam point). Ubah di sini kalau mau lebih tebal/tipis.
LW2 = dict(joint=0.9, contour=0.7, edge=1.2, split=0.6, guide=0.6, roi=0.75)


def fig_penyejajaran(a, P, t):
    """Fig. 2 menyamping: tiga pasang (sebelum | sesudah) dalam SATU baris, legenda di bawah.
    Lebar 7,2 inci = lebar halaman dua kolom; disimpan 350 dpi."""
    split = a.split_penyejajaran
    if a.contoh_penyejajaran:
        ids = [x.strip() for x in a.contoh_penyejajaran.split(',') if x.strip()]
        lab = ['miring', 'geser', 'kanan'][:len(ids)] + [''] * max(0, len(ids) - 3)
        pilih = list(zip(ids, lab))
    else:
        lm = pd.read_csv(wajib(os.path.join(P['AO'], split, 'landmarks.csv'),
                               'jalankan langkah lokalisasi di Run_all.py dulu'), keep_default_na=False)
        lm['id'] = lm['id'].map(norm_id)
        pilih = pilih_penyejajaran(lm)
    print('  Fig. 2 contoh:', ', '.join(i for i, _ in pilih))

    n = len(pilih)
    # kolom: [sebelum, sesudah, jarak, sebelum, sesudah, jarak, ...]
    ratios = []
    for k in range(n):
        ratios += [1, 1] + ([0.14] if k < n - 1 else [])
    fig_w = a.fig_lebar
    fig_h = fig_w * 0.235
    fig = plt.figure(figsize=(fig_w, fig_h))
    gs = GridSpec(1, len(ratios), width_ratios=ratios, left=0.005, right=0.995,
                  top=0.84, bottom=0.20, wspace=0.04, figure=fig)
    fs_title, fs_group, fs_label = 6.5, 7, 5.5

    pasangan = []
    for k, (i, lab) in enumerate(pilih):
        c0 = 3 * k
        path = os.path.join(a.data, split, *i.split('/'))
        img = baca(path)
        _, side, _ = LJ.parse_name(path)
        res, cv = LJ.localize(img, side)
        H, W = img.shape

        tampil = clahe(img) if a.clahe else img
        ax = fig.add_subplot(gs[0, c0])
        ax.imshow(tampil, cmap='gray', vmin=0, vmax=255)
        rois = roi_boxes(res) if a.roi else []
        for nama, x, y, w, h in rois:
            ax.add_patch(Rectangle((x, y), w, h, fill=False, lw=LW2['roi'],
                                   ec=C['medial'] if nama.startswith('medial') else C['lateral']))
        ax.plot(cv['xs'], cv['femur'], color=C['femur'], lw=LW2['contour'])
        ax.plot(cv['xs'], cv['tibia'], color=C['tibia'], lw=LW2['contour'])
        ax.plot(cv['xs'], cv['joint'], color=C['joint'], lw=LW2['joint'])
        yj = res['y_joint_center']
        ax.plot([res['x_center']] * 2, [yj - 28, yj + 28], color=C['center'], lw=LW2['split'], ls='--')
        for key, (y0, y1) in {'fem_x_left': (yj - 28, yj), 'fem_x_right': (yj - 28, yj),
                              'tib_x_left': (yj, yj + 28), 'tib_x_right': (yj, yj + 28)}.items():
            ax.plot([res[key]] * 2, [y0, y1], color=C['edge'], lw=LW2['edge'])
        ax.set_xlim(0, W - 1); ax.set_ylim(H - 1, 0)
        ax.set_title(t['asli'], fontsize=fs_title, pad=2)
        bersih(ax)
        ax_before = ax

        prm = AJ._rot_params(res, W)
        al = AJ.warp_image(tampil, prm, a.joint_y, a.center_x, a.size)
        xo, yo = AJ.forward_points(cv['xs'], cv['joint'], prm, W, a.joint_y, a.center_x)
        ax = fig.add_subplot(gs[0, c0 + 1])
        ax.imshow(al, cmap='gray', vmin=0, vmax=255)
        ax.axhline(a.joint_y, color=C['guide_h'], lw=LW2['guide'], ls='--')
        ax.axvline(a.center_x, color=C['center'], lw=LW2['split'], ls='--')
        ax.plot(xo, yo, color=C['joint'], lw=LW2['joint'])
        for nama, x, y, w, h in rois:      # sudut kotak ikut ditransformasi (bisa sedikit miring)
            px, py = AJ.forward_points([x, x + w, x + w, x], [y, y, y + h, y + h], prm, W, a.joint_y, a.center_x)
            ax.add_patch(Polygon(np.c_[px, py], closed=True, fill=False, lw=LW2['roi'],
                                 ec=C['medial'] if nama.startswith('medial') else C['lateral']))
        for x, s in ((a.center_x / 2, t['medial']), ((a.center_x + a.size) / 2, t['lateral'])):
            ax.text(x, 16, s, color='white', ha='center', va='center', fontsize=fs_label,
                    bbox=dict(boxstyle='round,pad=0.15', fc='black', ec='none', alpha=0.55))
        ax.set_xlim(0, a.size - 1); ax.set_ylim(a.size - 1, 0)
        ax.set_title(t['sesudah'], fontsize=fs_title, pad=2)
        bersih(ax)
        pasangan.append((ax_before, ax, lab, i))

    # judul kelompok di atas setiap pasangan
    for ax0, ax1, lab, i in pasangan:
        p0, p1 = ax0.get_position(), ax1.get_position()
        xm = (p0.x0 + p1.x1) / 2
        judul = t.get(lab, i).replace('\n', ' ') if lab else i
        fig.text(xm, p0.y1 + 0.085, judul, ha='center', va='bottom', fontsize=fs_group, fontweight='bold')

    h = [Line2D([], [], color=C['joint'], lw=LW2['joint'], label=t['joint']),
         Line2D([], [], color=C['femur'], lw=LW2['contour'], label=t['femur']),
         Line2D([], [], color=C['tibia'], lw=LW2['contour'], label=t['tibia']),
         Line2D([], [], color=C['edge'], lw=LW2['edge'], label=t['edge']),
         Line2D([], [], color='0.4', lw=LW2['split'], ls='--', label=t['center']),
         Line2D([], [], color=C['guide_h'], lw=LW2['guide'], ls='--', label=t['guide'])]
    if a.roi:
        h += [Patch(fill=False, ec=C['medial'], lw=LW2['roi'], label=t['roi_m']),
              Patch(fill=False, ec=C['lateral'], lw=LW2['roi'], label=t['roi_l'])]
    fig.legend(handles=h, loc='lower center', ncol=4, frameon=False, bbox_to_anchor=(0.5, 0.0),
               fontsize=5.8, handlelength=2.2, columnspacing=1.4, handletextpad=0.5)
    save(fig, a.out, 'fig2_penyejajaran')


# ----------------------------------------------------------------------------- Fig. 3 Stage 1 pada satu lutut
def skor_s1(P):
    f = os.path.join(P['HASIL'], 'stage1', 'ensemble_test.csv')
    if not os.path.exists(f):
        print('  [!] {} tidak ada -> skor s1 tidak ditampilkan'.format(f))
        return None
    df = pd.read_csv(f)
    df['id'] = df['id'].map(norm_id)
    return df


def pilih_median(df, grade):
    d = df[df['label'] == grade].sort_values('score').reset_index(drop=True)
    if d.empty:
        raise SystemExit('Tidak ada gambar KL{} di ensemble_test.csv'.format(grade))
    return d.iloc[len(d) // 2]['id']


def peta_k1c(P, seed):
    kj = wajib(os.path.join(P['K1'], 'keputusan_k1.json'), 'jalankan langkah memory_bank di Run_all.py dulu')
    v = json.load(open(kj, encoding='utf-8'))['varian']['k1c']
    npz = wajib(os.path.join(P['K1'], v['folder'], 'seed_{}_test'.format(seed), 'maps_test.npz'))
    z = np.load(npz, allow_pickle=True)
    ids = [norm_id(i) for i in z['ids']]
    return {i: k for k, i in enumerate(ids)}, z['maps']


def peta_dra(a, P, seed, paths):
    import torch
    import patchcore_k1 as PC
    import train_dra_oa as TD
    dev = a.device if (a.device == 'cpu' or torch.cuda.is_available()) else 'cpu'
    sd = os.path.join(P['DRA'], 'seed_{}'.format(seed))
    wajib(os.path.join(sd, 'heads.pt'), 'jalankan langkah dra_oa di Run_all.py dulu')
    model = PC.FeatureExtractor(pretrained=bool(a.pretrained)).to(dev)
    M = TD.load_seed(sd, dev)
    out = []
    with torch.no_grad():
        f = model(PC.load_batch(paths)[0].to(dev))
        for b in range(len(paths)):
            d = {}
            for h, head in M['heads'].items():
                x = f[b:b + 1]
                if h == 'R':
                    x, _ = TD.nn_residual(x, M['bank'], M['bank_pat'], [-1])
                d[h] = head(x)[0, 0].cpu().numpy()
            out.append(d)
    return out


def fig_stage1(a, P, t):
    df = skor_s1(P)
    if a.contoh_normal and a.contoh_oa:
        ids = [norm_id(a.contoh_normal), norm_id(a.contoh_oa)]
    elif df is not None:
        ids = [pilih_median(df, a.grade_normal), pilih_median(df, a.grade_oa)]
    else:
        raise SystemExit('Isi --contoh_normal dan --contoh_oa (ensemble_test.csv tidak ditemukan)')
    print('  Fig. 3 contoh:', ', '.join(ids))
    grades = [int(i.split('/')[0]) for i in ids]

    # memory bank: peta asli hasil run (gambar tersejajar)
    idx, maps = peta_k1c(P, a.seed_model)
    mb = []
    for i in ids:
        if i not in idx:
            raise SystemExit('{} tidak ada di maps_test.npz (pastikan gambar dari split test)'.format(i))
        mb.append(maps[idx[i]].astype(np.float32))

    # pita sendi di peta 28x28: sel yang pusatnya <= band piksel dari garis sendi kanonik
    cell = a.size / mb[0].shape[0]
    yc = np.arange(mb[0].shape[0]) * cell + cell / 2
    band = np.abs(yc - a.joint_y) <= a.band
    s_mb = [float(m[band].mean()) for m in mb]

    # DRA-OA: peta tiap head dari bobot yang sudah dilatih (gambar asli)
    dra = peta_dra(a, P, a.seed_model, [os.path.join(a.data, 'test', *i.split('/')) for i in ids])
    heads = [h for h in ('S', 'P', 'R') if h in dra[0]]
    rng = {h: (np.percentile(np.concatenate([d[h].ravel() for d in dra]), 1),
               np.percentile(np.concatenate([d[h].ravel() for d in dra]), 99)) for h in heads}

    ncol = 3 + len(heads)
    fig = plt.figure(figsize=(1.45 * ncol + 0.3, 3.9))
    gs = GridSpec(3, ncol, height_ratios=[1, 1, 0.07], hspace=0.28, wspace=0.06, figure=fig)
    for r, (i, g) in enumerate(zip(ids, grades)):
        al = baca(os.path.join(P['AL'], 'test', *i.split('/')))
        asli = baca(os.path.join(a.data, 'test', *i.split('/')))
        al = cv2.resize(al, (a.size, a.size))
        asli = cv2.resize(asli, (a.size, a.size))

        ax = fig.add_subplot(gs[r, 0])
        ax.imshow(al, cmap='gray', vmin=0, vmax=255)
        for y in (a.joint_y - a.band, a.joint_y + a.band):
            ax.axhline(y, color=C['band'], lw=0.9, ls='--')
        ax.set_ylabel((t['row_normal'] if r == 0 else t['row_oa']).format(g), fontsize=8)
        if r == 0:
            ax.set_title(t['col_al'])
        bersih(ax)

        ax = fig.add_subplot(gs[r, 1])
        ax.imshow(al, cmap='gray', vmin=0, vmax=255)
        ax.imshow(overlay(al, mb[r], 0, 3, a.size), cmap='magma', vmin=0, vmax=1, alpha=0.55)
        ax.text(a.size / 2, a.size - 10, t['smb'].format(s_mb[r]).replace('.', ',' if a.lang == 'id' else '.'),
                color='white', ha='center', va='center', fontsize=7,
                bbox=dict(boxstyle='round,pad=0.2', fc='black', ec='none', alpha=0.6))
        if r == 0:
            ax.set_title(t['col_mb'])
        bersih(ax)

        for c, h in enumerate(heads):
            ax = fig.add_subplot(gs[r, 2 + c])
            ax.imshow(asli, cmap='gray', vmin=0, vmax=255)
            ax.imshow(overlay(asli, dra[r][h], *rng[h], a.size), cmap='magma', vmin=0, vmax=1, alpha=0.55)
            if r == 0:
                ax.set_title(t['col_' + h.lower()])
            bersih(ax)

        ax = fig.add_subplot(gs[r, ncol - 1])
        ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_box_aspect(1)
        if df is not None and i in set(df['id']):
            s = float(df.loc[df['id'] == i, 'score'].iloc[0])
            pct = 100 * float((df['score'] < s).mean())
            sep = ',' if a.lang == 'id' else '.'
            ax.text(0.5, 0.62, t['s1'].format(s).replace('.', sep), ha='center', va='center', fontsize=10,
                    fontweight='bold')
            ax.text(0.5, 0.36, t['pct'].format(pct), ha='center', va='center', fontsize=7, color='0.3')
        if r == 0:
            ax.set_title(t['col_s1'])
        bersih(ax)

    cax = fig.add_subplot(gs[2, 1])
    cb = fig.colorbar(plt.cm.ScalarMappable(cmap='magma'), cax=cax, orientation='horizontal', ticks=[0, 1 / 3, 2 / 3, 1])
    cb.ax.set_xticklabels(['0', '1', '2', '3'], fontsize=6)
    cb.set_label(t['cb_mb'], fontsize=6, labelpad=1)
    if heads:
        cax = fig.add_subplot(gs[2, 2:2 + len(heads)])
        cb = fig.colorbar(plt.cm.ScalarMappable(cmap='magma'), cax=cax, orientation='horizontal', ticks=[])
        cb.set_label(t['cb_dra'], fontsize=6, labelpad=1)
    save(fig, a.out, 'fig3_stage1')


# ----------------------------------------------------------------------------- Fig. 4 OA sintetis
def crop_taji(gen, r, P=32):
    src = gen.read(r['id'])
    h = P // 2
    pad = cv2.copyMakeBorder(src, h, h, h, h, cv2.BORDER_REFLECT)
    x, y = int(round(r['cx'])) + h, int(round(r['cy'])) + h
    return pad[y - h:y + h, x - h:x + h]


def pilih_bank(gen, n, cara, rng):
    """Contoh potongan bank taji, merata dari keempat ROI. cara='skor' -> skor taji tertinggi (paling jelas)."""
    rois = [r for r in gen.by_roi if len(gen.by_roi[r])]
    urut = {}
    for r in rois:
        d = gen.by_roi[r]
        if cara == 'skor' and 'score' in d.columns:
            d = d.sort_values('score', ascending=False)
        else:
            d = d.iloc[rng.permutation(len(d))]
        urut[r] = d.drop_duplicates('id')
    rows, k, dipakai = [], 0, set()
    while len(rows) < n and rois:
        r = rois[k % len(rois)]
        d = urut[r][~urut[r]['id'].isin(dipakai)]
        if len(d):
            rows.append(d.iloc[0]); dipakai.add(d.iloc[0]['id'])
        k += 1
        if k > 10 * n:
            break
    return rows


def merah(ax, mask, alpha=0.45):
    """Tandai daerah yang diubah generator dengan merah transparan + garis tepi."""
    m = np.clip(np.asarray(mask, np.float32), 0, 1)
    rgba = np.zeros(m.shape + (4,), np.float32)
    rgba[..., 0] = 0.85; rgba[..., 1] = 0.1; rgba[..., 2] = 0.1
    rgba[..., 3] = alpha * m
    ax.imshow(rgba)
    if (m > 0.5).any():
        ax.contour(m > 0.5, levels=[0.5], colors=['#D62728'], linewidths=0.6)


def fig_oa_sintetis(a, P, t):
    import make_synthetic_oa as SG
    lm_train = wajib(os.path.join(P['AO'], 'train', 'landmarks.csv'))
    bank_dir = wajib(os.path.join(P['K2'], a.bank), 'jalankan langkah bank_taji di Run_all.py dulu')
    gen = SG.OAGenerator(bank_dir, a.data, lm_train, meta_path=P['M'])
    if a.contoh_sintetis:
        target = norm_id(a.contoh_sintetis)
        if not gen.valid_target(target):
            raise SystemExit('{} tidak punya landmark yang valid di {}'.format(target, lm_train))
    else:
        cand = [i for i in SG.pool_normals(P['M']) if gen.valid_target(i)]
        np.random.default_rng(a.seed).shuffle(cand)
        target = cand[0]
    print('  Fig. 4 contoh:', target, '| bank taji:', len(gen.bank), 'potongan')

    img = gen.read(target)
    H, W = img.shape
    grades = [int(g) for g in a.grades_sintetis.split(',')]
    hasil = [gen.synthesize(img, target, g, np.random.default_rng(a.seed * 100 + g), return_info=True)
             for g in grades]

    # daerah zoom: pita di sekitar garis sendi, selebar gambar (taji & penyempitan celah ada di sini)
    yj = float(gen.lm.loc[target, 'y_joint_center'])
    hz = int(round(a.zoom * H / 224))
    y0, y1 = int(max(0, yj - hz)), int(min(H, yj + hz))
    # zoom ke separuh gambar (kiri/kanan) yang paling banyak diubah generator -> benar-benar diperbesar ~2x
    uni = np.max([r['mask'] for r in hasil], axis=0)
    kiri = uni[:, :W // 2].sum() >= uni[:, W // 2:].sum()
    x0, x1 = (0, W // 2 + W // 8) if kiri else (W // 2 - W // 8, W)

    ncol = 1 + len(grades)
    nb = a.n_bank
    sub = 12                                   # grid halus agar baris bank bisa punya jumlah kolom berbeda
    zoom_ratio = (y1 - y0) / (x1 - x0)
    fig = plt.figure(figsize=(1.75 * ncol, 1.75 * (1 + zoom_ratio) + 1.8))
    gs = GridSpec(4, ncol * sub, bottom=0.06, height_ratios=[1, zoom_ratio, 0.22, 0.42], hspace=0.14, wspace=0.1, figure=fig)
    jud = lambda k: (t['normal'] + '\n ') if k == 0 else '{}\n{}'.format(
        t['grade'].format(grades[k - 1]),
        t['info'].format(hasil[k - 1]['n_taji'], 100 * hasil[k - 1]['jsn_frac'],
                         s='' if hasil[k - 1]['n_taji'] == 1 else t['jamak']))
    for k in range(ncol):
        im = img if k == 0 else hasil[k - 1]['img']
        ax = fig.add_subplot(gs[0, k * sub:(k + 1) * sub])
        ax.imshow(im, cmap='gray', vmin=0, vmax=255)
        if k > 0 and a.tampilkan_mask:
            merah(ax, hasil[k - 1]['mask'])
        ax.plot([x0, x1 - 1, x1 - 1, x0, x0], [y0, y0, y1, y1, y0], color='#F0E442', lw=0.9, ls='--')
        ax.set_xlim(0, W - 1); ax.set_ylim(H - 1, 0)
        ax.set_title(jud(k), fontsize=7)
        bersih(ax)
        # baris zoom TANPA tanda merah -> pembaca melihat perubahan aslinya
        ax = fig.add_subplot(gs[1, k * sub:(k + 1) * sub])
        ax.imshow(im[y0:y1, x0:x1], cmap='gray', vmin=0, vmax=255, interpolation='bilinear')
        if k == 0:
            ax.set_ylabel(t['zoom'], fontsize=6.5)
        bersih(ax)

    rows = pilih_bank(gen, nb, a.pilih_taji, np.random.default_rng(a.seed))
    span = (ncol * sub) // max(1, len(rows))
    ax_t = fig.add_subplot(gs[2, :]); ax_t.axis('off')
    ax_t.text(0.5, 0.95, t['bank'], ha='center', va='center', fontsize=7, color='0.25', transform=ax_t.transAxes)
    for k, r in enumerate(rows):
        ax = fig.add_subplot(gs[3, k * span:(k + 1) * span])
        ax.imshow(crop_taji(gen, r), cmap='gray', vmin=0, vmax=255, interpolation='bilinear')
        ax.set_title('{} (KL{})'.format(t['roi'].get(r['roi'], r['roi']), int(r['kl'])), fontsize=6)
        bersih(ax)
    if a.tampilkan_mask:
        fig.legend(handles=[Patch(fc=(0.85, 0.1, 0.1, 0.45), ec='#D62728', label=t['mask'])],
                   loc='lower center', bbox_to_anchor=(0.5, 0.0), frameon=False, fontsize=6.5)
    save(fig, a.out, 'fig4_oa_sintetis')


# ----------------------------------------------------------------------------- utama
def main():
    ap = argparse.ArgumentParser(description='Gambar langkah demi langkah untuk bagian Metode')
    ap.add_argument('--data', required=True, help='folder dataset asli (berisi train/ val/ test/)')
    ap.add_argument('--work', default=os.path.join(HERE, '..', 'hasil_stage1'),
                    help='folder hasil Run_all.py (sama dengan --work saat menjalankan Run_all.py)')
    ap.add_argument('--out', default=os.path.join(HERE, '..', 'gambar_paper'))
    ap.add_argument('--gambar', default='2,3,4', help='gambar yang dibuat: 2, 3, 4 (dipisah koma)')
    ap.add_argument('--lang', default='id', choices=['id', 'en'])
    # Fig. 2
    ap.add_argument('--split_penyejajaran', default='test')
    ap.add_argument('--roi', type=int, default=1, help='1 = gambar kotak ROI tepi sendi (medial/lateral)')
    ap.add_argument('--clahe', type=int, default=1, help='1 = latar CLAHE seperti make_figures.py (hanya tampilan)')
    ap.add_argument('--fig_lebar', type=float, default=7.2, help='lebar Fig. 2 (inci); 7,2 = selebar dua kolom, 3,5 = satu kolom')
    ap.add_argument('--contoh_penyejajaran', default='', help='3 id dipisah koma, mis. 2/9001L.png,0/9002R.png,...')
    # Fig. 3
    ap.add_argument('--seed_model', type=int, default=1001, help='seed model yang petanya ditampilkan')
    ap.add_argument('--contoh_normal', default='', help='id gambar test, mis. 0/9001104L.png')
    ap.add_argument('--contoh_oa', default='', help='id gambar test, mis. 3/9005075R.png')
    ap.add_argument('--grade_normal', type=int, default=0)
    ap.add_argument('--grade_oa', type=int, default=3)
    ap.add_argument('--dra_preset', default='utama')
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--pretrained', type=int, default=1, help='1 = bobot ImageNet (harus sama dengan saat training)')
    # Fig. 4
    ap.add_argument('--bank', default='bank_bersih', help='nama folder bank taji di <work>/k2_out')
    ap.add_argument('--contoh_sintetis', default='', help='id lutut normal di train, mis. 0/9001104L.png')
    ap.add_argument('--grades_sintetis', default='2,3,4')
    ap.add_argument('--tampilkan_mask', type=int, default=1, help='1 = tandai merah daerah yang diubah generator')
    ap.add_argument('--zoom', type=int, default=40, help='setengah tinggi daerah zoom di sekitar garis sendi (piksel, gambar 224)')
    ap.add_argument('--n_bank', type=int, default=6, help='jumlah contoh potongan bank taji')
    ap.add_argument('--pilih_taji', default='skor', choices=['skor', 'acak'], help='skor = potongan dengan skor taji tertinggi')
    # umum (sama dengan pengaturan penelitian)
    ap.add_argument('--joint_y', type=float, default=133)
    ap.add_argument('--center_x', type=float, default=112)
    ap.add_argument('--size', type=int, default=224)
    ap.add_argument('--band', type=float, default=32)
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()

    t = TXT[a.lang]
    P = folder(a)
    # pastikan --data menunjuk ke folder dataset yang benar (dicek dengan satu id dari landmarks.csv)
    for sp in (a.split_penyejajaran, 'test', 'train'):
        f = os.path.join(P['AO'], sp, 'landmarks.csv')
        if os.path.exists(f):
            contoh = norm_id(pd.read_csv(f, usecols=['id'])['id'].iloc[0])
            a.data = cari_root_data(a.data, sp, contoh)
            break
    want = {int(x) for x in a.gambar.split(',') if x.strip()}
    print('Membuat gambar {} -> {}'.format(sorted(want), a.out))
    if 2 in want:
        fig_penyejajaran(a, P, t)
    if 3 in want:
        fig_stage1(a, P, t)
    if 4 in want:
        fig_oa_sintetis(a, P, t)
    print('Selesai.')


if __name__ == '__main__':
    main()