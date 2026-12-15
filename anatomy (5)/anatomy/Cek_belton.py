"""
cek_belton.py - Cek bahwa file hasil export_belton.py terbaca oleh fungsi Stage 2 Belton (tanpa melatih DCRL).

Dijalankan DARI folder ss_fewsome Belton (run_all.py mengaturnya otomatis):
  cd <ss_fewsome> && python <folder anatomy>/cek_belton.py --model_name usulan_utuh_ --data_path ./data/ --meta_path ../meta/

  1. print_ensemble_results (Belton): metrik ensemble 10 seed di data train (unlabelled) dan test.
  2. get_pseudo_labels (Belton) pada beberapa margin tetap -> jumlah pseudo-label & grade KL aslinya.
"""

import argparse
import os
import sys


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model_name', required=True)
    ap.add_argument('--data_path', default='./data/')
    ap.add_argument('--meta_path', default='../meta/')
    ap.add_argument('--margins', type=float, nargs='+', default=[0.8, 1.0, 1.2])
    a = ap.parse_args()
    sys.path.insert(0, os.getcwd())
    try:
        import utils as belton
    except Exception as e:  # mis. scipy baru tidak punya scipy.ndimage.filters
        if 'filters' in str(e):
            import scipy.ndimage as nd
            sys.modules['scipy.ndimage.filters'] = nd
            import utils as belton
        else:
            raise
    os.makedirs('./outputs/label_details/stage2', exist_ok=True)
    print('== print_ensemble_results (Belton) ==', flush=True)
    belton.print_ensemble_results('./outputs/dfs/ss/', 400, 'ss', 'centre_mean', None, 0, model_name_prefix=a.model_name)
    print('\n== get_pseudo_labels (Belton) pada margin tetap ==', flush=True)
    for m in a.margins:
        ids, _ = belton.get_pseudo_labels(a.meta_path, './outputs/dfs/ss/', a.data_path, margin=m, metric='centre_mean',
                                          current_epoch=400, num_pseudo_labels=None, model_name_prefix=a.model_name,
                                          model_name='stage2/' + a.model_name)
        g = [int(p.split('/')[-2]) for p in ids]
        print('  margin {:.2f}: {:5d} pseudo-label  ({})'.format(m, len(ids), ', '.join(
            'KL{}={}'.format(k, g.count(k)) for k in range(5))), flush=True)
    print('\nOK: format kompatibel dengan Stage 2 Belton.')


if __name__ == '__main__':
    main()