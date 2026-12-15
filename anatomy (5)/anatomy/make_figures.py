"""
make_figures.py - Gambar siap paper / presentasi untuk tahap lokalisasi anatomi.

Menghasilkan (masing-masing PNG 300 dpi + PDF vektor):
  fig1_pipeline   : tahapan metode pada satu gambar (a-f)
  fig2_examples   : contoh hasil lokalisasi per grade KL (0-4)
  fig3_jsw        : sebaran lebar celah sendi (JSW) medial & lateral per grade KL

Cara pakai (letakkan di folder yang sama dengan localize_joint.py):
    python make_figures.py --input ../data/train --out figures
    python make_figures.py --input ../data/train --out figures --lang en      # label bahasa Inggris
    python make_figures.py --input ../data/train --out figures --example 2/9076489L.png --per_grade 3
    python make_figures.py --input ../data/train --out figures_trainset --train_only 1   # hanya set training

--input  : folder gambar dengan subfolder grade (0..4 atau KL0..KL4)
--example: gambar untuk fig1 (path relatif terhadap --input). Default: dipilih otomatis dari KL2.
--jsw_csv: pakai landmarks.csv hasil localize_joint.py untuk fig3 (lebih cepat untuk dataset penuh).
           Kalau tidak diisi, JSW dihitung dari gambar di --input.
"""

import argparse
import glob
import os
import random

import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
import numpy as np
import pandas as pd

import localize_joint as LJ

# Warna aman buta warna (Okabe-Ito); pasangan medial/lateral sudah divalidasi
C = dict(joint='#009E73', femur='#56B4E9', tibia='#E69F00', center='#FFFFFF',
         medial='#D55E00', lateral='#0072B2', edge='#CC79A7')

TXT = {
    'id': dict(
        a='(a) Citra asli', b='(b) CLAHE', c='(c) Respons filter lembah',
        d='(d) Garis sendi (DP) & tepi tulang', e='(e) Kontur femur/tibia & pembagi',
        f='(f) ROI area tepi sendi',
        joint='Garis sendi', femur='Kontur femur', tibia='Kontur tibia', center='Pembagi medial/lateral',
        edge='Tepi tulang', roi_m='ROI medial', roi_l='ROI lateral',
        medial='Medial', lateral='Lateral', jsw='JSW (piksel)', grade='Grade KL',
        jsw_title='Lebar celah sendi per grade KL', n='n'),
    'en': dict(
        a='(a) Original', b='(b) CLAHE', c='(c) Valley-filter response',
        d='(d) Joint line (DP) & bone edges', e='(e) Femoral/tibial contours & split',
        f='(f) Joint-margin ROIs',
        joint='Joint line', femur='Femoral contour', tibia='Tibial contour', center='Medial/lateral split',
        edge='Bone edge', roi_m='Medial ROI', roi_l='Lateral ROI',
        medial='Medial', lateral='Lateral', jsw='JSW (pixels)', grade='KL grade',
        jsw_title='Joint space width by KL grade', n='n'),
}

plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9, 'axes.titlesize': 9,
                     'savefig.dpi': 300, 'pdf.fonttype': 42})


def list_by_grade(root):
    out = {}
    for f in sorted(glob.glob(os.path.join(root, '**', '*.png'), recursive=True)):
        _, side, kl = LJ.parse_name(f)
        if kl is not None:
            out.setdefault(kl, []).append(f)
    return out


def clahe(img):
    return cv2.createCLAHE(clipLimit=LJ.P['clahe_clip'], tileGridSize=(LJ.P['clahe_tile'],) * 2).apply(img)


def draw_result(ax, img, res, cv, show_roi=True, show_edges=False, show_contours=True, lw=1.2):
    ax.imshow(img, cmap='gray', vmin=0, vmax=255)
    xs = cv['xs']
    if show_contours:
        ax.plot(xs, cv['femur'], color=C['femur'], lw=lw)
        ax.plot(xs, cv['tibia'], color=C['tibia'], lw=lw)
    ax.plot(xs, cv['joint'], color=C['joint'], lw=lw)
    ax.axvline(res['x_center'], color=C['center'], lw=0.9, ls='--')
    if show_edges:
        yj = res['y_joint_center']
        for k, (a, b) in {'fem_x_left': (yj - 30, yj), 'fem_x_right': (yj - 30, yj),
                          'tib_x_left': (yj, yj + 30), 'tib_x_right': (yj, yj + 30)}.items():
            ax.plot([res[k], res[k]], [a, b], color=C['edge'], lw=2)
    if show_roi:
        for anat in ('medial', 'lateral'):
            for bone in ('fem', 'tib'):
                k = '{}_{}'.format(anat, bone)
                if k + '_x' in res:
                    ax.add_patch(Rectangle((res[k + '_x'], res[k + '_y']), res[k + '_w'], res[k + '_h'],
                                           fill=False, ec=C[anat], lw=1.2))
    ax.set_xlim(0, img.shape[1] - 1); ax.set_ylim(img.shape[0] - 1, 0)
    ax.set_xticks([]); ax.set_yticks([])


def legend_handles(t, roi=True, edges=False):
    h = [Line2D([], [], color=C['joint'], lw=1.5, label=t['joint']),
         Line2D([], [], color=C['femur'], lw=1.5, label=t['femur']),
         Line2D([], [], color=C['tibia'], lw=1.5, label=t['tibia']),
         Line2D([], [], color='0.4', lw=1, ls='--', label=t['center'])]
    if edges:
        h.append(Line2D([], [], color=C['edge'], lw=2, label=t['edge']))
    if roi:
        h += [Patch(fill=False, ec=C['medial'], lw=1.2, label=t['roi_m']),
              Patch(fill=False, ec=C['lateral'], lw=1.2, label=t['roi_l'])]
    return h


def save(fig, out, name):
    for ext in ('png', 'pdf'):
        fig.savefig(os.path.join(out, name + '.' + ext), bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print('  ->', os.path.join(out, name + '.png/.pdf'))


def fig_pipeline(path, out, t):
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    _, side, _ = LJ.parse_name(path)
    res, cv = LJ.localize(img, side)
    H, W = img.shape
    scale = H / LJ.REF_SIZE
    I = LJ.preprocess(img)
    y0, y1 = int(LJ.P['band'][0] * H), int(LJ.P['band'][1] * H)
    R = LJ.normalize_band(LJ.valley_response(I, scale), y0, y1)
    eq = clahe(img)

    fig, axs = plt.subplots(2, 3, figsize=(7.2, 5.6))
    axs = axs.ravel()
    axs[0].imshow(img, cmap='gray', vmin=0, vmax=255); axs[0].set_title(t['a'])
    axs[1].imshow(eq, cmap='gray', vmin=0, vmax=255); axs[1].set_title(t['b'])
    axs[2].imshow(np.clip(R, 0, 1), cmap='magma', vmin=0, vmax=1); axs[2].set_title(t['c'])
    axs[2].axhline(y0, color='w', lw=0.6, ls=':'); axs[2].axhline(y1, color='w', lw=0.6, ls=':')
    for a in axs[:3]:
        a.set_xticks([]); a.set_yticks([])
    draw_result(axs[3], eq, res, cv, show_roi=False, show_edges=True, show_contours=False)
    axs[3].set_title(t['d'])
    draw_result(axs[4], eq, res, cv, show_roi=False)
    axs[4].set_title(t['e'])
    # label kompartemen
    yl = max(12, res['y_joint_center'] - 60)
    mid_l, mid_r = (res['x_left'] + res['x_center']) / 2, (res['x_center'] + res['x_right']) / 2
    lab_l = t['medial'] if res['medial_on'] == 'left' else t['lateral']
    lab_r = t['lateral'] if res['medial_on'] == 'left' else t['medial']
    for x, lab in ((mid_l, lab_l), (mid_r, lab_r)):
        axs[4].text(x, yl, lab, color='white', ha='center', va='center', fontsize=8,
                    bbox=dict(boxstyle='round,pad=0.2', fc='black', ec='none', alpha=0.55))
    draw_result(axs[5], eq, res, cv)
    axs[5].set_title(t['f'])
    fig.legend(handles=legend_handles(t, edges=True), loc='lower center', ncol=4, frameon=False,
               bbox_to_anchor=(0.5, -0.04), fontsize=8)
    fig.tight_layout(rect=(0, 0.06, 1, 1), h_pad=1.6)
    save(fig, out, 'fig1_pipeline')


def fig_examples(by_grade, out, t, per_grade, seed, bg):
    rng = random.Random(seed)
    grades = sorted(by_grade)
    fig, axs = plt.subplots(per_grade, len(grades), figsize=(1.6 * len(grades), 1.6 * per_grade + 0.5),
                            squeeze=False)
    for j, kl in enumerate(grades):
        picks = rng.sample(by_grade[kl], min(per_grade, len(by_grade[kl])))
        for i in range(per_grade):
            ax = axs[i, j]
            if i >= len(picks):
                ax.axis('off'); continue
            img = cv2.imread(picks[i], cv2.IMREAD_GRAYSCALE)
            _, side, _ = LJ.parse_name(picks[i])
            res, cv = LJ.localize(img, side)
            draw_result(ax, clahe(img) if bg == 'clahe' else img, res, cv, lw=0.9)
            if i == 0:
                ax.set_title('KL {}'.format(kl), fontsize=10, fontweight='bold')
    fig.legend(handles=legend_handles(t), loc='lower center', ncol=4, frameon=False,
               bbox_to_anchor=(0.5, -0.02), fontsize=7.5)
    fig.tight_layout(rect=(0, 0.07, 1, 1), w_pad=0.3, h_pad=0.3)
    save(fig, out, 'fig2_examples')


def fig_jsw(df, out, t):
    df = df.dropna(subset=['kl'])
    grades = sorted(df['kl'].astype(int).unique())
    fig, ax = plt.subplots(figsize=(5.2, 3.0))
    off = 0.18
    for k, (col, lab, c) in enumerate((('jsw_medial_min', t['medial'], C['medial']),
                                       ('jsw_lateral_min', t['lateral'], C['lateral']))):
        data = [df.loc[df['kl'].astype(int) == g, col].dropna().values for g in grades]
        pos = np.array(grades) + (-off if k == 0 else off)
        bp = ax.boxplot(data, positions=pos, widths=0.3, patch_artist=True, showfliers=False,
                        medianprops=dict(color='black', lw=1.2), whiskerprops=dict(color='0.35'),
                        capprops=dict(color='0.35'), boxprops=dict(lw=0.8, ec='0.35'))
        for b in bp['boxes']:
            b.set_facecolor(c); b.set_alpha(0.35)
        rng = np.random.default_rng(0)
        for p, d in zip(pos, data):
            ax.scatter(p + rng.uniform(-0.07, 0.07, len(d)), d, s=9, color=c, lw=0, alpha=0.8, zorder=3)
        ax.plot([], [], 's', color=c, alpha=0.6, label=lab)
    counts = df['kl'].astype(int).value_counts()
    ax.set_xticks(grades)
    ax.set_xticklabels(['{}\n{}={}'.format(g, t['n'], counts.get(g, 0)) for g in grades])
    ax.set_xlabel(t['grade']); ax.set_ylabel(t['jsw'])
    ax.set_title(t['jsw_title'])
    ax.grid(axis='y', color='0.9', lw=0.6); ax.set_axisbelow(True)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    ax.legend(frameon=False, loc='upper left', bbox_to_anchor=(1.0, 1.0), fontsize=8)
    fig.tight_layout()
    save(fig, out, 'fig3_jsw')


def main():
    ap = argparse.ArgumentParser(description='Gambar paper/presentasi untuk lokalisasi anatomi')
    ap.add_argument('--input', required=True)
    ap.add_argument('--out', default='figures')
    ap.add_argument('--lang', default='id', choices=['id', 'en'])
    ap.add_argument('--example', default=None, help='gambar untuk fig1, relatif terhadap --input')
    ap.add_argument('--per_grade', type=int, default=2, help='jumlah contoh per grade di fig2')
    ap.add_argument('--bg', default='clahe', choices=['clahe', 'raw'], help='latar fig2')
    ap.add_argument('--jsw_csv', default=None, help='landmarks.csv untuk fig3 (opsional)')
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--train_only', type=int, default=0,
                    help='1 = hanya gambar set training (30 normal + 30 OA); 0 = semua gambar di --input')
    ap.add_argument('--meta_path', default='../meta/')
    ap.add_argument('--train_seed', default='1001')
    ap.add_argument('--n_oa', type=int, default=30)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    t = TXT[args.lang]

    if args.train_only:
        files, _ = LJ.select_training_files(args.input, args.meta_path, args.train_seed, args.n_oa)
        by_grade = {}
        for f in files:
            by_grade.setdefault(LJ.parse_name(f)[2], []).append(f)
    else:
        by_grade = list_by_grade(args.input)
    if not by_grade:
        raise SystemExit('Tidak ada gambar dengan folder grade (0-4 / KL0-KL4) di ' + args.input)

    ex = os.path.join(args.input, args.example) if args.example else sorted(by_grade.get(2, by_grade[min(by_grade)]))[0]
    print('fig1 memakai:', ex)
    fig_pipeline(ex, args.out, t)
    fig_examples(by_grade, args.out, t, args.per_grade, args.seed, args.bg)

    if args.jsw_csv:
        df = pd.read_csv(args.jsw_csv)
    else:
        rows = []
        for kl, fs in by_grade.items():
            for f in fs:
                _, side, _ = LJ.parse_name(f)
                res, _ = LJ.localize(cv2.imread(f, cv2.IMREAD_GRAYSCALE), side)
                rows.append(dict(kl=kl, jsw_medial_min=res.get('jsw_medial_min'),
                                 jsw_lateral_min=res.get('jsw_lateral_min')))
        df = pd.DataFrame(rows)
    fig_jsw(df, args.out, t)


if __name__ == '__main__':
    main()