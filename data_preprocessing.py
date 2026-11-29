"""
Data preprocessing for the fuel-blend prediction project.

Usage:   python data_preprocessing.py sheltrain.csv output_folder

Reads the RAW dataset and writes every intermediate dataset used by the model:
  01_cleaned_dataset.csv     raw data minus the 5 rows whose fractions do not sum to 1
  02_removed_rows.csv        the 5 removed rows, with their original row index and fraction sum
  03_features_FE1.csv        cleaned data + 40 engineered features (95 inputs + 10 targets)
  04_features_FE2.csv        FE1 + 65 more interaction features (160 inputs + 10 targets)
  05_feature_dictionary.csv  name, group and formula of every column
The raw file itself is never modified.
"""
import itertools, os, sys
import numpy as np, pandas as pd

FR = [f'Component{i}_fraction' for i in range(1, 6)]
T = [f'BlendProperty{i}' for i in range(1, 11)]


def make_features(d, fe2=False):
    """Same function as the training notebook."""
    F = d[FR].values
    out = {}
    for k in range(1, 11):
        P = np.stack([d[f'Component{i}_Property{k}'].values for i in range(1, 6)], 1)
        w = (F * P).sum(1)
        out[f'wavg{k}'] = w                                         # weighted average
        out[f'wvar{k}'] = (F * (P - w[:, None]) ** 2).sum(1)        # weighted variance
        mx = np.where(F > 0, P, -1e9).max(1); mx[mx < -1e8] = 0
        mn = np.where(F > 0, P, 1e9).min(1);  mn[mn > 1e8] = 0
        out[f'wmax{k}'] = mx; out[f'wmin{k}'] = mn                  # max / min among used components
    if fe2:
        for a, b in itertools.combinations(range(1, 6), 2):
            out[f'pair{a}{b}'] = d[f'Component{a}_fraction'].values * d[f'Component{b}_fraction'].values
        for i in range(1, 6):
            out[f'fsq{i}'] = d[f'Component{i}_fraction'].values ** 2
            for k in range(1, 11):
                out[f'prod{i}_{k}'] = d[f'Component{i}_fraction'].values * d[f'Component{i}_Property{k}'].values
    X = d.drop(columns=[c for c in T if c in d.columns]).copy()
    return pd.concat([X, pd.DataFrame(out, index=d.index)], axis=1)


def feature_dictionary(raw_cols):
    rows = []
    for c in raw_cols:
        if c in T:
            rows.append((c, 'target', 'Blend property to predict', 'target'))
        elif c.endswith('_fraction'):
            rows.append((c, 'original input', 'Volume share of the component in the blend', 'FE1, FE2'))
        else:
            rows.append((c, 'original input', 'Component property from its Certificate of Analysis', 'FE1, FE2'))
    for k in range(1, 11):
        rows += [(f'wavg{k}', 'FE1 engineered', f'sum over components i of fraction_i * Component_i_Property{k}', 'FE1, FE2'),
                 (f'wvar{k}', 'FE1 engineered', f'sum over i of fraction_i * (Property{k}_i - wavg{k})^2', 'FE1, FE2'),
                 (f'wmax{k}', 'FE1 engineered', f'max of Property{k} among components with fraction > 0', 'FE1, FE2'),
                 (f'wmin{k}', 'FE1 engineered', f'min of Property{k} among components with fraction > 0', 'FE1, FE2')]
    for a, b in itertools.combinations(range(1, 6), 2):
        rows.append((f'pair{a}{b}', 'FE2 engineered', f'Component{a}_fraction * Component{b}_fraction', 'FE2'))
    for i in range(1, 6):
        rows.append((f'fsq{i}', 'FE2 engineered', f'Component{i}_fraction squared', 'FE2'))
        for k in range(1, 11):
            rows.append((f'prod{i}_{k}', 'FE2 engineered', f'Component{i}_fraction * Component{i}_Property{k}', 'FE2'))
    return pd.DataFrame(rows, columns=['column', 'group', 'meaning_or_formula', 'present_in'])


def main(raw_path, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    df = pd.read_csv(raw_path)
    s = df[FR].sum(axis=1)
    odd = s < 0.99                                   # fractions should sum to 1
    removed = df[odd].copy()
    removed.insert(0, 'fraction_sum', s[odd].round(4))
    removed.insert(0, 'original_row_index', df.index[odd])   # 0-based; Excel row = index + 2
    clean = df[~odd].reset_index(drop=True)
    fe1 = make_features(clean, fe2=False)
    fe2 = make_features(clean, fe2=True)
    # put the 10 targets last
    fe1 = pd.concat([fe1, clean[T]], axis=1); fe2 = pd.concat([fe2, clean[T]], axis=1)

    clean.to_csv(os.path.join(out_dir, '01_cleaned_dataset.csv'), index=False)
    removed.to_csv(os.path.join(out_dir, '02_removed_rows.csv'), index=False)
    fe1.to_csv(os.path.join(out_dir, '03_features_FE1.csv'), index=False)
    fe2.to_csv(os.path.join(out_dir, '04_features_FE2.csv'), index=False)
    feature_dictionary(list(df.columns)).to_csv(os.path.join(out_dir, '05_feature_dictionary.csv'), index=False)

    print(f'raw: {df.shape} | missing {int(df.isna().sum().sum())} | duplicates {int(df.duplicated().sum())}')
    print(f'removed rows: {df.index[odd].tolist()} (fraction sums {s[odd].round(2).tolist()})')
    print(f'cleaned: {clean.shape} | FE1: {fe1.shape} | FE2: {fe2.shape}')


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
