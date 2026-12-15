"""
evaluasi_pipeline.py - Catat hasil SETIAP stage dari satu run main.py Belton (tanpa membandingkan apa pun).
Versi MANDIRI: tidak butuh eval_scores.py / export_belton.py, jadi bisa ditaruh langsung di folder Belton asli.

Membaca <folder>/outputs (folder tempat main.py dijalankan) dan menghitung metrik persis seperti main.py/utils.py Belton:
  Stage 1    dfs/ss/*_epoch_400                     skor 'centre_mean' per seed + ensemble
  Stage 2    label_details/stage2/*iter1*.csv        pseudo-label dari Stage 1 (jumlah, % KL>=2, % KL0, distribusi)
             label_details/stage_severe_pred/*.csv   pseudo-label "parah" dari Stage 1
             label_details/stage3/*iter2*.csv        pseudo-label untuk DCRL iterasi 2
  Stage 3    dfs/stage2/  DCRL iterasi 1 (10 seed)   epoch = get_best_epoch(logs/stage2, 400)
             dfs/stage3/  DCRL iterasi 2 (5 seed)    epoch = get_best_epoch(logs/stage3, epoch iterasi 1)
             FINAL = combine_results Belton (iterasi 2 + prediktor parah epoch 990, ambang persentil 95)
Metrik di TEST: AUC_KL (KL>=2), SRC, AUC_KL>3 (KL4), AUC KL>0. Stage 1 dan Stage 3 iterasi 1 juga di data train
(= "unlabelled" Belton).

Contoh (dijalankan dari folder ss_fewsome yang berisi outputs/):
  python evaluasi_pipeline.py --folder . --prefix "" --out hasil_baseline
"""

import argparse
import os
import re

import numpy as np
import pandas as pd
from scipy import stats
from scipy.ndimage import uniform_filter1d
from sklearn.metrics import roc_auc_score

SS_EPOCH, SEVERE_EPOCH = 400, 990
METRICS = [('auc_mid', 'AUC_KL'), ('spearman', 'SRC'), ('auc_sev', 'AUC_KL>3'), ('auc', 'AUC KL>0')]


# ----------------------------------------------------------------------------- fungsi bantu (dulu di file lain)
def norm_id(x):
    """'.../train/2/9011420L.png' -> '2/9011420L.png' (folder grade / nama file)."""
    return '/'.join(str(x).replace('\\', '/').split('/')[-2:])


def belton_metrics(score, label):
    """Sama dengan utils.get_metrics Belton: SRC, AUC KL>0, KL>=2 (AUC_KL), KL>=3, KL=4 (AUC_KL>3)."""
    score, label = np.asarray(score, float), np.asarray(label)
    out = dict(spearman=float(stats.spearmanr(score, label)[0]))
    for name, pos in (('auc', label > 0), ('auc_mid', label > 1), ('auc_mid2', label > 2), ('auc_sev', label == 4)):
        out[name] = float(roc_auc_score(pos.astype(int), score)) if 0 < pos.sum() < len(pos) else float('nan')
    return out


def bootstrap(score, label, n_boot=1000, seed=0):
    """CI 95% (persentil) AUC_KL dan SRC dengan mengambil ulang gambar test."""
    score, label = np.asarray(score, float), np.asarray(label)
    rng = np.random.RandomState(seed)
    auc, src = [], []
    for _ in range(n_boot):
        i = rng.randint(0, len(score), len(score))
        pos = label[i] > 1
        if 0 < pos.sum() < len(i):
            auc.append(roc_auc_score(pos.astype(int), score[i]))
            src.append(stats.spearmanr(score[i], label[i])[0])
    return dict(AUC_KL_lo=np.percentile(auc, 2.5), AUC_KL_hi=np.percentile(auc, 97.5),
                SRC_lo=np.nanpercentile(src, 2.5), SRC_hi=np.nanpercentile(src, 97.5))


# ----------------------------------------------------------------------------- tiruan fungsi Belton
def get_best_epoch(logdir, last_epoch, metric, prefix):
    """Sama dengan utils.get_best_epoch Belton."""
    best = {}
    if not os.path.isdir(logdir):
        return best
    for f in os.listdir(logdir):
        if 'on_test_set' in f or prefix not in f:
            continue
        logs = pd.read_csv(os.path.join(logdir, f))[metric]
        if len(logs) > 20:
            seed = f.split('_seed_')[1].split('_')[0]
            dz = np.abs(0 - np.gradient(uniform_filter1d(logs, size=20)))
            i = int(np.where(dz == np.min(dz))[0][0])
            best[seed] = (40 if i < 40 else i) * 10 + (last_epoch[seed] if isinstance(last_epoch, dict) else last_epoch)
    return best


def stage_files(dfs_dir, epochs, prefix, test=True):
    """{seed: file} untuk epoch per seed (dict) atau satu epoch (int)."""
    out = {}
    if not os.path.isdir(dfs_dir):
        return out
    for f in os.listdir(dfs_dir):
        if ('on_test_set' in f) != test or prefix not in f:
            continue
        m = re.search(r'_seed_(\d+)_', f)
        if not m:
            continue
        s = m.group(1)
        e = epochs.get(s) if isinstance(epochs, dict) else epochs
        if e is not None and f.endswith('_epoch_{}'.format(e)):
            out[s] = os.path.join(dfs_dir, f)
    return out


def read_scores(path, metric):
    d = pd.read_csv(path)
    d['key'] = d['id'].map(norm_id)
    return d.drop_duplicates('key').set_index('key')[['label', metric]]


def ensemble(frames, metric):
    ids = sorted(set.intersection(*[set(d.index) for d in frames]))
    sc = np.mean([d.loc[ids, metric].values for d in frames], axis=0)        # = create_scores_dataframe Belton
    return pd.DataFrame(dict(score=sc, label=frames[0].loc[ids, 'label'].values), index=ids)


class Evaluasi:
    def __init__(self, folder, prefix):
        self.o = os.path.join(folder, 'outputs')
        if not os.path.isdir(self.o):
            raise SystemExit('Tidak ada folder ' + self.o)
        self.prefix = prefix
        self.rows, self.ens, self.pseudo, self.epochs = [], {}, {}, {}
        self.stage('Stage 1', 'ss', SS_EPOCH, 'centre_mean', splits=('test', 'train'))
        e2 = get_best_epoch(os.path.join(self.o, 'logs', 'stage2'), SS_EPOCH, 'ref_centre', prefix)
        e3 = get_best_epoch(os.path.join(self.o, 'logs', 'stage3'), e2, 'ref_centre', prefix) if e2 else {}
        self.epochs = dict(dcrl_iterasi1=e2, dcrl_iterasi2=e3, prediktor_parah=SEVERE_EPOCH)
        self.stage('Stage 3 DCRL iterasi 1', 'stage2', e2, 'w_centre', splits=('test', 'train'))
        self.stage('Stage 3 DCRL iterasi 2', 'stage3', e3, 'w_centre')
        self.stage('Prediktor parah', 'stage_severe_pred', SEVERE_EPOCH, 'w_centre')
        self.final(e3)
        self.read_pseudo()

    def add(self, stage, split, seed, sc, lab):
        self.rows.append(dict(stage=stage, split=split, seed=seed, **belton_metrics(sc, lab)))

    def stage(self, name, sub, epochs, metric, splits=('test',)):
        for sp in splits:
            files = stage_files(os.path.join(self.o, 'dfs', sub), epochs, self.prefix if sub != 'stage_severe_pred' else '',
                                test=(sp == 'test'))
            if not files:
                continue
            frames = {s: read_scores(f, metric) for s, f in files.items()}
            for s, d in frames.items():
                self.add(name, sp, s, d[metric].values, d['label'].values)
            self.ens[(name, sp)] = ensemble(list(frames.values()), metric)

    def final(self, e3):
        """combine_results Belton: (w_centre+2)/4 iterasi 2; skor prediktor parah > persentil 95 -> 1 + skor parah."""
        sev = stage_files(os.path.join(self.o, 'dfs', 'stage_severe_pred'), SEVERE_EPOCH, '')
        oa = stage_files(os.path.join(self.o, 'dfs', 'stage3'), e3, self.prefix)
        if not sev or not oa:
            return
        se = ensemble([read_scores(f, 'w_centre') for f in sev.values()], 'w_centre')
        sev_c = (se['score'] + 2) / 4
        thr = np.percentile(sev_c, 95)

        def comb(frames):
            e = ensemble(frames, 'w_centre')
            j = [i for i in e.index if i in sev_c.index]
            c = (e.loc[j, 'score'].values + 2) / 4
            s = sev_c.loc[j].values
            return pd.DataFrame(dict(score=np.where(s > thr, 1 + s, c), label=e.loc[j, 'label'].values), index=j)
        frames = {s: read_scores(f, 'w_centre') for s, f in oa.items()}
        for s, d in frames.items():
            c = comb([d])
            self.add('FINAL', 'test', s, c['score'].values, c['label'].values)
        self.ens[('FINAL', 'test')] = comb(list(frames.values()))

    def read_pseudo(self):
        ld = os.path.join(self.o, 'label_details')
        for key, sub, tag in (('iterasi 1 (dari Stage 1)', 'stage2', 'iter1_pseudo_anom_labels'),
                              ('parah (dari Stage 1)', 'stage_severe_pred', 'sev_pseudo_anom_labels'),
                              ('iterasi 2 (dari DCRL iterasi 1)', 'stage3', 'iter2_pseudo_anom_labels')):
            d = os.path.join(ld, sub)
            fs = [f for f in os.listdir(d) if tag in f and self.prefix in f] if os.path.isdir(d) else []
            if fs:
                self.pseudo[key] = pd.read_csv(os.path.join(d, sorted(fs)[-1])).iloc[:, -1].astype(str).map(norm_id).tolist()


def pseudo_stats(ids, labeled):
    kl = [int(i.split('/')[0]) for i in ids]
    n = len(kl)
    return dict(n=n, pct_kl2plus=100.0 * sum(k >= 2 for k in kl) / n, pct_kl0=100.0 * sum(k == 0 for k in kl) / n,
                pct_kl4=100.0 * sum(k == 4 for k in kl) / n, dari_label_oa=sum(i in labeled for i in ids),
                **{'KL{}'.format(g): kl.count(g) for g in range(5)})


def main():
    ap = argparse.ArgumentParser(description='Catat hasil Stage 1, 2 dan 3 dari satu run main.py Belton')
    ap.add_argument('--folder', required=True, help='folder tempat main.py dijalankan (berisi outputs/)')
    ap.add_argument('--prefix', required=True, help='--model_name yang dipakai main.py, mis. usulan_ ("" bila kosong)')
    ap.add_argument('--meta', default=None, help='(opsional) folder meta berisi oa_seed_*.csv, untuk kolom "dari label OA"')
    ap.add_argument('--out', required=True)
    ap.add_argument('--n_boot', type=int, default=1000)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    E = Evaluasi(a.folder, a.prefix)
    labeled = set()
    if a.meta and os.path.isdir(a.meta):
        for f in os.listdir(a.meta):
            if f.startswith('oa_seed_') and f.endswith('.csv'):
                labeled |= set(pd.read_csv(os.path.join(a.meta, f))['id'].map(norm_id))

    per_seed = pd.DataFrame(E.rows)
    if not len(per_seed):
        raise SystemExit('Tidak ada file skor yang cocok di {}/dfs. Cek --prefix (lihat nama file di outputs/dfs/ss).'
                         .format(E.o))
    per_seed.to_csv(os.path.join(a.out, 'per_seed.csv'), index=False)
    lines = []
    log = lambda t='': (print(t), lines.append(t))
    log('=' * 100)
    log('HASIL STAGE 1 - 3   (model: {} | folder: {})'.format(a.prefix or '(tanpa prefix)', os.path.abspath(a.folder)))
    log('mean +- SD antar seed | ensemble [CI 95% bootstrap]')
    log('=' * 100)
    order = ['Stage 1', 'Stage 3 DCRL iterasi 1', 'Stage 3 DCRL iterasi 2', 'Prediktor parah', 'FINAL']
    ens_rows = []
    for st in order:
        for sp in ('test', 'train'):
            d = per_seed[(per_seed.stage == st) & (per_seed.split == sp)]
            if not len(d):
                continue
            e = E.ens[(st, sp)]
            em = belton_metrics(e['score'].values, e['label'].values)
            b = bootstrap(e['score'].values, e['label'].values, n_boot=a.n_boot) if a.n_boot else {}
            ens_rows.append(dict(stage=st, split=sp, n_seed=len(d), **{'ens_' + k: v for k, v in em.items()},
                                 **{'mean_' + k: d[k].mean() for k, _ in METRICS}, **{'sd_' + k: d[k].std() for k, _ in METRICS},
                                 **b))
            log('\n{} [{}{}]  {} seed'.format(st, sp, ' = unlabelled Belton' if sp == 'train' else '', len(d)))
            for k, lab in METRICS:
                ci = ''
                if b and k == 'auc_mid':
                    ci = '  [{:.3f}-{:.3f}]'.format(b['AUC_KL_lo'], b['AUC_KL_hi'])
                if b and k == 'spearman':
                    ci = '  [{:.3f}-{:.3f}]'.format(b['SRC_lo'], b['SRC_hi'])
                log('  {:<10} {:.4f} +- {:.4f} | {:.4f}{}'.format(lab, d[k].mean(), d[k].std(), em[k], ci))
            e.to_csv(os.path.join(a.out, 'ensemble_{}_{}.csv'.format(st.replace(' ', '_').lower(), sp)), index_label='id')
    pd.DataFrame(ens_rows).to_csv(os.path.join(a.out, 'ringkasan.csv'), index=False)

    log('\nSTAGE 2 - PSEUDO-LABEL (grade KL asli dari gambar yang terpilih)')
    ps = []
    log('  {:<32} {:>5} {:>9} {:>7} {:>7} {:>14}   {}'.format('jenis', 'n', '% KL>=2', '% KL0', '% KL4', 'dari label OA',
                                                               'KL0 KL1 KL2 KL3 KL4'))
    for k, ids in E.pseudo.items():
        st = pseudo_stats(ids, labeled)
        ps.append(dict(jenis=k, **st))
        log('  {:<32} {:>5} {:>9.1f} {:>7.1f} {:>7.1f} {:>14}   {:>3} {:>3} {:>3} {:>3} {:>3}'.format(
            k, st['n'], st['pct_kl2plus'], st['pct_kl0'], st['pct_kl4'], st['dari_label_oa'] if labeled else '-',
            st['KL0'], st['KL1'], st['KL2'], st['KL3'], st['KL4']))
    pd.DataFrame(ps).to_csv(os.path.join(a.out, 'pseudo_label.csv'), index=False)
    log('  ("dari label OA" = berapa pseudo-label yang termasuk 30 OA berlabel per seed; "-" bila --meta tidak diisi)')
    log('\nEpoch terpakai (get_best_epoch Belton): ' + ', '.join('{}={}'.format(k, v) for k, v in E.epochs.items()))
    log('File: per_seed.csv, ringkasan.csv, pseudo_label.csv, ensemble_<stage>_<split>.csv')
    with open(os.path.join(a.out, 'ringkasan_stage1_3.txt'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines) + '\n')


if __name__ == '__main__':
    main()
