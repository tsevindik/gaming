"""
Complete Reproducible Analysis Pipeline for Raw SPSS Survey Data (N = 626)
No fabrication or alteration of valid participant responses; only blank `0` codes and clear data-entry
errors are transparently recoded to NA and logged.

Produces:
  1. data_clean_2026.csv    (anonymized clean dataset)
  2. analysis_output.txt    (unedited full statistical output log)
"""

import os
import sys
import json
import struct
import math
import time
import numpy as np
import pandas as pd
import scipy
from scipy import stats, optimize
from scipy.special import ndtr
import statsmodels
import statsmodels.api as sm
from statsmodels.miscmodels.ordinal_model import OrderedModel

SEED = 2026
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
SAV_PATH = os.environ.get('RAW_SAV_PATH', '')
OUT_DIR = SCRIPT_DIR
CSV_OUT = os.path.join(OUT_DIR, 'data_clean_2026.csv')
LOG_OUT = os.path.join(OUT_DIR, 'analysis_output.txt')
JSON_OUT = os.environ.get('JSON_OUT', '')

SPEC_5F = {
    'F1_Emotional': ['S1', 'S2', 'S3', 'S4'],
    'F2_Physical': ['S5', 'S6', 'S7', 'S8'],
    'F3_Academic': ['S9', 'S10', 'S11', 'S12', 'S13'],
    'F4_Control': ['S14', 'S15', 'S16', 'S17', 'S18'],
    'F5_Social': ['S19', 'S20', 'S21'],
}

SPEC_5F_18 = {
    'F1_Emotional': ['S1', 'S2'],
    'F2_Physical': ['S5', 'S6', 'S7'],
    'F3_Academic': ['S9', 'S10', 'S11', 'S12', 'S13'],
    'F4_Control': ['S14', 'S15', 'S16', 'S17', 'S18'],
    'F5_Social': ['S19', 'S20', 'S21'],
}


def read_spss_sav(path):
    with open(path, 'rb') as f:
        hdr = f.read(176)
        layout, n_obs_var, comp, weight, ncases, bias = struct.unpack('<iiiiid', hdr[64:92])
        cdate = hdr[92:101].decode('latin1', errors='replace').strip()
        ctime = hdr[101:109].decode('latin1', errors='replace').strip()
        vars_info, long_names = [], {}
        while True:
            rec = struct.unpack('<i', f.read(4))[0]
            if rec == 2:
                vtype, has_lbl, n_miss, pfmt, wfmt = struct.unpack('<iiiii', f.read(20))
                name = f.read(8).decode('cp1254', errors='replace').strip()
                if has_lbl:
                    llen = struct.unpack('<i', f.read(4))[0]
                    f.read(llen + (4 - (llen % 4)) % 4)
                if n_miss != 0:
                    f.read(8 * abs(n_miss))
                vars_info.append(name)
            elif rec == 3:
                cnt = struct.unpack('<i', f.read(4))[0]
                for _ in range(cnt):
                    f.read(8)
                    llen = struct.unpack('<B', f.read(1))[0]
                    f.read(llen + (8 - ((llen + 1) % 8)) % 8)
                f.read(4)
                vcnt = struct.unpack('<i', f.read(4))[0]
                f.read(4 * vcnt)
            elif rec == 6:
                f.read(80 * struct.unpack('<i', f.read(4))[0])
            elif rec == 7:
                sub, sz, cnt = struct.unpack('<iii', f.read(12))
                data = f.read(sz * cnt)
                if sub == 13:
                    for pair in data.decode('cp1254', errors='replace').split('\t'):
                        if '=' in pair:
                            k, v = pair.split('=', 1)
                            long_names[k.strip()] = v.strip()
            elif rec == 999:
                f.read(4)
                break
        rows, cur = [], []
        while len(rows) < ncases:
            cmd_bytes = f.read(8)
            if not cmd_bytes:
                break
            for c in cmd_bytes:
                if c == 0:
                    continue
                elif c == 252:
                    break
                elif c == 253:
                    cur.append(struct.unpack('<d', f.read(8))[0])
                elif c in (254, 255):
                    cur.append(np.nan)
                else:
                    cur.append(float(c) - bias)
                if len(cur) == n_obs_var:
                    rows.append(cur)
                    cur = []
                    if len(rows) >= ncases:
                        break
    cols = [long_names.get(v, v) for v in vars_info]
    return pd.DataFrame(rows, columns=cols), f"{cdate} {ctime}"


def bh_fdr(pvals):
    """Benjamini-Hochberg FDR q-values for a sequence of p-values (preserving order and NaNs)."""
    arr = np.asarray(pvals, dtype=float)
    q = np.full_like(arr, np.nan)
    valid = np.where(~np.isnan(arr))[0]
    m = len(valid)
    if m == 0:
        return q
    order = valid[np.argsort(arr[valid])]
    ranks = np.arange(1, m + 1, dtype=float)
    raw_q = arr[order] * m / ranks
    adj_q = np.minimum.accumulate(raw_q[::-1])[::-1]
    q[order] = np.clip(adj_q, 0.0, 1.0)
    return q


def clean_and_export(raw_df, log, summary):
    sw_info = {
        'python': sys.version.split()[0],
        'numpy': np.__version__,
        'scipy': scipy.__version__,
        'pandas': pd.__version__,
        'statsmodels': statsmodels.__version__,
        'seed': SEED,
    }
    summary['software'] = sw_info
    log.append("=== 0. SOFTWARE VERSIONS & REPRODUCIBILITY ===")
    log.append(f"Python {sw_info['python']} | NumPy {sw_info['numpy']} | SciPy {sw_info['scipy']} | Pandas {sw_info['pandas']} | Statsmodels {sw_info['statsmodels']} | Seed = {SEED}")

    log.append(f"\n=== 1. DATA INGESTION & TRANSPARENT CLEANING ===")
    log.append(f"Source file: Raw anonymized SPSS survey dataset (N = {len(raw_df)}, raw vars = {raw_df.shape[1]})")

    df = pd.DataFrame({'participant_id': np.arange(1, len(raw_df) + 1)})
    cleaning_audit = []

    def recode_valid(series, valid_set, name, map_dict=None):
        s = series.copy()
        invalid_mask = ~s.isin(valid_set) & s.notna()
        inv_vals = s[invalid_mask].value_counts().to_dict()
        if inv_vals:
            clean_dict = {str(k): int(v) for k, v in inv_vals.items()}
            cleaning_audit.append({'variable': name, 'recoded_to_na': clean_dict})
            log.append(f"  Cleaned {name}: recoded blank/out-of-range {inv_vals} -> NA")
        out = s.where(s.isin(valid_set), np.nan)
        if map_dict:
            out = out.map(map_dict)
        return out

    sex_raw = recode_valid(raw_df['cinsiyet'], {1.0, 2.0}, 'cinsiyet')
    df['sex_male'] = sex_raw.map({1.0: 0, 2.0: 1})
    df['age_group'] = recode_valid(raw_df['yas'], {1.0, 2.0, 3.0, 4.0}, 'yas')
    df['faculty_raw'] = raw_df['fakulte']
    df['faculty_group'] = recode_valid(raw_df['fakulte'], {1.0, 3.0, 4.0, 5.0, 6.0}, 'fakulte (excluding 0, 2[n=1], 15)')
    df['grade_year'] = recode_valid(raw_df['sinif'], {1.0, 2.0, 3.0, 4.0, 5.0}, 'sinif')
    df['gpa_ord'] = recode_valid(raw_df['transkript'], {1.0, 2.0, 3.0, 4.0}, 'transkript')
    df['income_usd'] = recode_valid(raw_df['aile_geliri'], {1.0, 2.0, 3.0, 4.0, 5.0}, 'aile_geliri')
    df['computer_own'] = recode_valid(raw_df['bilg_var_mi'], {1.0, 2.0}, 'bilg_var_mi', {1.0: 1, 2.0: 0})
    df['home_internet'] = recode_valid(raw_df['int_bag_var_mi'], {1.0, 2.0}, 'int_bag_var_mi', {1.0: 1, 2.0: 0})

    df['loc_home_rank'] = recode_valid(raw_df['ev'], {1.0, 2.0, 3.0}, 'ev')
    df['loc_school_rank'] = recode_valid(raw_df['okul'], {1.0, 2.0, 3.0}, 'okul')
    df['loc_cafe_rank'] = recode_valid(raw_df['internetcafe'], {1.0, 2.0, 3.0}, 'internetcafe')
    df['cafe_any'] = df['loc_cafe_rank'].notna().astype(int)
    df['cafe_primary'] = (df['loc_cafe_rank'] == 1.0).astype(int)

    df['daily_internet_ord'] = recode_valid(raw_df['int_gunluk_bag_sikligi'], {1.0, 2.0, 3.0, 4.0}, 'int_gunluk_bag_sikligi')
    df['daily_gaming_ord'] = recode_valid(raw_df['gunluk_ort_oyun_saati'], {1.0, 2.0, 3.0, 4.0}, 'gunluk_ort_oyun_saati')
    df['daily_gaming_3cat'] = np.where(df['daily_gaming_ord'].isna(), np.nan, np.minimum(df['daily_gaming_ord'], 3.0))
    df['g_3_5h'] = np.where(df['daily_gaming_ord'].isna(), np.nan, (df['daily_gaming_ord'] == 2.0).astype(float))
    df['g_ge6h'] = np.where(df['daily_gaming_ord'].isna(), np.nan, (df['daily_gaming_ord'] >= 3.0).astype(float))
    df['high_gaming_3h'] = np.where(df['daily_gaming_ord'].isna(), np.nan, (df['daily_gaming_ord'] >= 2.0).astype(float))
    df['high_gaming_6h'] = np.where(df['daily_gaming_ord'].isna(), np.nan, (df['daily_gaming_ord'] >= 3.0).astype(float))

    genre_map = {
        'savas_oyunu': 'genre_war_shooting',
        'yarıs_oyunu': 'genre_racing',
        'futbol_oyunu': 'genre_sports',
        'strateji_oyunu': 'genre_strategy',
        'macera_oyunu': 'genre_adventure',
        'beceri_oyunu': 'genre_skill_puzzle',
        'diger': 'genre_other',
    }
    genre_cols = []
    for src_col, dst_col in genre_map.items():
        df[dst_col] = recode_valid(raw_df[src_col], {0.0, 1.0}, src_col)
        genre_cols.append(dst_col)

    mot_map = {
        'dilimi_gelistirmek_icin': 'mot_language_rank',
        'eglenmek_icin': 'mot_entertainment_rank',
        'ticari_amacli': 'mot_commercial_rank',
        'zihinsel_beceri_gelisimi_icin': 'mot_cognitive_rank',
        'yeni_insanlar_tanimak_icin': 'mot_social_rank',
        'kafami_dagıtmak_icin': 'mot_stress_relief_rank',
    }
    mot_cols = []
    for src_col, dst_col in mot_map.items():
        r_clean = recode_valid(raw_df[src_col], {1.0, 2.0, 3.0, 4.0, 5.0, 6.0}, src_col)
        df[dst_col] = r_clean
        mot_cols.append(dst_col)
        base = dst_col.replace('_rank', '')
        df[f'{base}_top1'] = (r_clean == 1.0).astype(int)
        df[f'{base}_top2'] = r_clean.isin([1.0, 2.0]).astype(int)

    # Identify active gamers vs probable non-gamers (behavioral engagement indicator)
    has_genre = (df[genre_cols].fillna(0).sum(axis=1) > 0)
    has_mot = df[mot_cols].notna().any(axis=1)
    ge3h = (df['daily_gaming_ord'] >= 2.0).fillna(False)
    df['active_gamer'] = (has_genre | has_mot | ge3h).astype(int)
    df['has_any_mot'] = has_mot.astype(int)

    # Reverse score S1..S21: 1=Yes->3, 2=Undecided->2, 3=No->1
    for i in range(1, 22):
        col = f's{i}'
        valid = recode_valid(raw_df[col], {1.0, 2.0, 3.0}, col)
        df[f'S{i}'] = 4.0 - valid

    s_cols = [f'S{i}' for i in range(1, 22)]
    df['scale_complete'] = df[s_cols].notna().all(axis=1).astype(int)
    df['scale_mean'] = df[s_cols].mean(axis=1)
    for fn, items in SPEC_5F.items():
        df[f'sub_{fn}'] = df[items].mean(axis=1)
    df['sub_F1_Emotional_18'] = df[SPEC_5F_18['F1_Emotional']].mean(axis=1)
    df['sub_F2_Physical_18'] = df[SPEC_5F_18['F2_Physical']].mean(axis=1)
    neg_items = [f'S{i}' for i in range(5, 22)]
    neg_notime_items = ['S5', 'S6', 'S7', 'S8', 'S9', 'S11', 'S13', 'S15', 'S16', 'S17', 'S19', 'S20', 'S21']
    df['neg_conseq_mean'] = df[neg_items].mean(axis=1)
    df['neg_conseq_notime'] = df[neg_notime_items].mean(axis=1)

    os.makedirs(OUT_DIR, exist_ok=True)
    df.to_csv(CSV_OUT, index=False, na_rep='NA')
    log.append(f"Saved anonymized clean CSV: {os.path.basename(CSV_OUT)} (rows={len(df)}, cols={df.shape[1]}, complete S1-S21={df['scale_complete'].sum()}, active_gamer={df['active_gamer'].sum()})")
    summary['cleaning_audit'] = cleaning_audit
    summary['n_total'] = int(len(df))
    summary['active_gamer_counts'] = {
        'has_genre': int(has_genre.sum()),
        'has_mot': int(has_mot.sum()),
        'ge3h': int(ge3h.sum()),
        'active_gamer': int(df['active_gamer'].sum()),
        'active_pct': float(100.0 * df['active_gamer'].mean()),
        'non_gamer_probable': int((df['active_gamer'] == 0).sum()),
    }
    return df


def describe_all(df, log, summary):
    log.append("\n=== 2. DESCRIPTIVE PROFILES (N = 626) ===")
    log.append(
        f"Active Gamer Subsample: n={summary['active_gamer_counts']['active_gamer']} "
        f"({summary['active_gamer_counts']['active_pct']:.1f}%) [endorsed >=1 genre: {summary['active_gamer_counts']['has_genre']}, "
        f"ranked >=1 motive: {summary['active_gamer_counts']['has_mot']}, gamed >=3h: {summary['active_gamer_counts']['ge3h']}; "
        f"probable non-gamers (no genre/motive & 0-2h/missing): n={summary['active_gamer_counts']['non_gamer_probable']}]"
    )
    desc_specs = [
        ('sex_male', {0.0: 'Female', 1.0: 'Male'}),
        ('age_group', {1.0: '<= 19', 2.0: '20-24', 3.0: '25-29', 4.0: '30+'}),
        ('faculty_group', {1.0: 'Code 1', 3.0: 'Code 3', 4.0: 'Code 4', 5.0: 'Code 5', 6.0: 'Code 6'}),
        ('grade_year', {1.0: 'Year 1', 2.0: 'Year 2', 3.0: 'Year 3', 4.0: 'Year 4', 5.0: 'Year 5'}),
        ('gpa_ord', {1.0: '0-0.99', 2.0: '1.00-1.99', 3.0: '2.00-2.99', 4.0: '3.00-4.00'}),
        ('income_usd', {1.0: '<= $600', 2.0: '$601-1,100', 3.0: '$1,101-1,600', 4.0: '$1,601-2,100', 5.0: '>= $2,101'}),
        ('computer_own', {1.0: 'Yes', 0.0: 'No'}),
        ('home_internet', {1.0: 'Yes', 0.0: 'No'}),
        ('daily_internet_ord', {1.0: '0-2 h', 2.0: '3-5 h', 3.0: '6-8 h', 4.0: '>8 h'}),
        ('daily_gaming_ord', {1.0: '0-2 h', 2.0: '3-5 h', 3.0: '6-8 h', 4.0: '>=8 h'}),
    ]
    summary['descriptives'] = {}
    for col, labels in desc_specs:
        s = df[col].dropna()
        vc = s.value_counts().sort_index()
        n_valid = len(s)
        parts = [f"{labels.get(k, str(k))}: {int(v)} ({100*v/n_valid:.1f}%)" for k, v in vc.items()]
        log.append(f"  {col:18s} (n={n_valid}): " + " | ".join(parts))
        summary['descriptives'][col] = {
            'n': int(n_valid),
            'counts': {labels.get(k, str(k)): {'n': int(v), 'pct': float(100 * v / n_valid)} for k, v in vc.items()},
        }

    # Active-gamer daily gaming distribution
    ag_gam = df.loc[df['active_gamer'] == 1, 'daily_gaming_ord'].dropna()
    summary['descriptives']['daily_gaming_active'] = {
        'n': int(len(ag_gam)),
        'ge3h_n': int((ag_gam >= 2.0).sum()),
        'ge3h_pct': float(100.0 * (ag_gam >= 2.0).mean()),
        'ge6h_n': int((ag_gam >= 3.0).sum()),
        'ge6h_pct': float(100.0 * (ag_gam >= 3.0).mean()),
    }
    log.append(f"  Active gamers valid daily_gaming_ord (n={len(ag_gam)}): >=3h = {int((ag_gam>=2).sum())} ({100*(ag_gam>=2).mean():.1f}%), >=6h = {int((ag_gam>=3).sum())} ({100*(ag_gam>=3).mean():.1f}%)")

    # 4x4 Internet x Gaming Cross-tabulation
    ct_ig = pd.crosstab(df['daily_internet_ord'], df['daily_gaming_ord'], margins=True)
    log.append("\n  4x4 Cross-Tabulation: Daily Internet Use (rows 1..4) x Daily Gaming Use (cols 1..4):")
    for rline in ct_ig.to_string().splitlines():
        log.append("    " + rline)
    inconsistent_cnt = int(((df['daily_gaming_ord'] > df['daily_internet_ord']) & df['daily_gaming_ord'].notna() & df['daily_internet_ord'].notna()).sum())
    log.append(f"  Cases reporting gaming bracket > internet bracket (potential questionnaire ambiguity/reporting noise): n = {inconsistent_cnt}")
    summary['internet_gaming_crosstab'] = {
        'table': {str(r): {str(c): int(ct_ig.loc[r, c]) for c in ct_ig.columns} for r in ct_ig.index},
        'inconsistent_gaming_gt_internet': inconsistent_cnt,
    }

    # Descriptive Profile of n = 12 High-Exposure (>= 6 h/day) Respondents
    g6 = df.loc[df['daily_gaming_ord'] >= 3.0].copy()
    g6_prof = {
        'n_total': int(len(g6)),
        'n_male': int((g6['sex_male'] == 1).sum()),
        'n_female': int((g6['sex_male'] == 0).sum()),
        'n_6_8h': int((g6['daily_gaming_ord'] == 3.0).sum()),
        'n_ge8h': int((g6['daily_gaming_ord'] == 4.0).sum()),
        'n_age_20_24': int((g6['age_group'] == 2.0).sum()),
        'n_complete_scale': int((g6['scale_complete'] == 1).sum()),
        'n_complete_logit6': int(g6[['sex_male', 'gpa_ord', 'income_usd', 'cafe_any', 'mot_entertainment_top2', 'mot_stress_relief_top2']].notna().all(axis=1).sum()),
        'n_internet_ge6h': int((g6['daily_internet_ord'] >= 3.0).sum()),
        'n_internet_0_2h': int((g6['daily_internet_ord'] == 1.0).sum()),
        'subscales': {fn: {'m': float(g6[f'sub_{fn}'].mean()), 'sd': float(g6[f'sub_{fn}'].std(ddof=1))} for fn in SPEC_5F},
        'scale_mean': {'m': float(g6['scale_mean'].mean()), 'sd': float(g6['scale_mean'].std(ddof=1))},
    }
    summary['high_6h_profile'] = g6_prof
    log.append(
        f"\n  Descriptive Profile of High-Exposure Subgroup (>=6 h/day, n={g6_prof['n_total']}): "
        f"{g6_prof['n_male']} male, {g6_prof['n_female']} female; {g6_prof['n_6_8h']} in 6-8h, {g6_prof['n_ge8h']} in >=8h; "
        f"{g6_prof['n_internet_ge6h']} internet >=6h, {g6_prof['n_internet_0_2h']} internet 0-2h; "
        f"Academic M={g6_prof['subscales']['F3_Academic']['m']:.2f}, Control M={g6_prof['subscales']['F4_Control']['m']:.2f}"
    )

    log.append("\n  Access Locations (Rank 1 / Any Rank 1-3, N=626):")
    summary['access_locations'] = {}
    for col, lbl in [('loc_home_rank', 'Home'), ('loc_school_rank', 'School'), ('loc_cafe_rank', 'Internet Cafe')]:
        r1 = int((df[col] == 1.0).sum())
        rany = int(df[col].notna().sum())
        log.append(f"    {lbl:15s}: Rank1 = {r1} ({100*r1/len(df):.1f}%), Ranked 1-3 = {rany} ({100*rany/len(df):.1f}%)")
        summary['access_locations'][lbl] = {'rank1_n': r1, 'rank1_pct': float(100 * r1 / len(df)), 'any_n': rany, 'any_pct': float(100 * rany / len(df))}

    log.append("  Game Genres (Endorsed = 1):")
    summary['genres'] = {}
    for col in ['genre_strategy', 'genre_skill_puzzle', 'genre_racing', 'genre_sports', 'genre_war_shooting', 'genre_adventure', 'genre_other']:
        s = df[col].dropna()
        n1 = int((s == 1.0).sum())
        log.append(f"    {col:20s}: {n1} / {len(s)} ({100*n1/len(s):.1f}%)")
        summary['genres'][col] = {'n': n1, 'total': int(len(s)), 'pct': float(100 * n1 / len(s))}

    log.append("  Gaming Motivations (Sorted by Mean Rank among ranked respondents):")
    summary['motivations'] = {}
    mot_rows = []
    for col in ['mot_entertainment_rank', 'mot_stress_relief_rank', 'mot_cognitive_rank', 'mot_language_rank', 'mot_social_rank', 'mot_commercial_rank']:
        s = df[col].dropna()
        t1 = int((s == 1.0).sum())
        t2 = int(s.isin([1.0, 2.0]).sum())
        mot_rows.append((float(s.mean()), col, int(len(s)), t1, t2))
    for mr, col, nr, t1, t2 in sorted(mot_rows):
        log.append(
            f"    {col:24s} (n={nr:3d}): Rank1={t1:3d} ({100*t1/len(df):4.1f}% total; {100*t1/nr:4.1f}% valid), "
            f"Top2={t2:3d} ({100*t2/len(df):4.1f}% total; {100*t2/nr:4.1f}% valid), MeanRank={mr:.2f}"
        )
        summary['motivations'][col] = {
            'n_ranked': nr,
            'rank1_n': t1, 'rank1_pct': float(100 * t1 / len(df)), 'rank1_pct_valid': float(100 * t1 / nr),
            'top2_n': t2, 'top2_pct': float(100 * t2 / len(df)), 'top2_pct_valid': float(100 * t2 / nr),
            'mean_rank': mr,
        }


def _mc_chi2_p(ct_arr, n_perm=5000, seed=SEED):
    arr = np.asarray(ct_arr, dtype=int)
    r, c = arr.shape
    row_totals = arr.sum(axis=1)
    col_totals = arr.sum(axis=0)
    tot = arr.sum()
    expected = np.outer(row_totals, col_totals) / float(tot)
    chi2_obs = float(np.sum(((arr - expected) ** 2) / np.maximum(expected, 1e-12)))

    rows_vec = np.repeat(np.arange(r, dtype=int), row_totals)
    cols_vec = np.repeat(np.arange(c, dtype=int), col_totals)
    rng = np.random.default_rng(seed)
    exp_flat = expected.ravel()
    valid_e = exp_flat > 0
    ge_cnt = 0
    for _ in range(n_perm):
        perm_cols = rng.permutation(cols_vec)
        counts_b = np.bincount(rows_vec * c + perm_cols, minlength=r * c)
        chi2_b = float(np.sum(((counts_b[valid_e] - exp_flat[valid_e]) ** 2) / exp_flat[valid_e]))
        if chi2_b >= chi2_obs - 1e-12:
            ge_cnt += 1
    return float((ge_cnt + 1.0) / (n_perm + 1.0))


def _run_group_suite(sub_df, label, log):
    res_out = {}
    # 1. Ordinal Gaming Intensity (1-4 / 3-cat)
    log.append(f"\n  --- [{label}] Outcome: Ordinal Daily Gaming Intensity ---")
    gc_g = {}
    sub = sub_df[['sex_male', 'daily_gaming_ord', 'daily_gaming_3cat']].dropna()
    m_vals = sub.loc[sub['sex_male'] == 1, 'daily_gaming_ord']
    f_vals = sub.loc[sub['sex_male'] == 0, 'daily_gaming_ord']
    u, p_u = stats.mannwhitneyu(m_vals, f_vals, alternative='two-sided')
    # Rank-biserial correlation: positive when male > female
    r_rb = (2.0 * u) / (len(m_vals) * len(f_vals)) - 1.0

    # 2x2 Fisher exact on >= 3h/day
    m_ge3 = int((m_vals >= 2).sum())
    f_ge3 = int((f_vals >= 2).sum())
    ct_2x2 = np.array([[len(f_vals) - f_ge3, f_ge3], [len(m_vals) - m_ge3, m_ge3]])
    or_fisher, p_fisher = stats.fisher_exact(ct_2x2)

    # 2x3 Monte Carlo exact chi-square (0-2h / 3-5h / >=6h)
    ct_2x3 = pd.crosstab(sub['sex_male'], sub['daily_gaming_3cat'])
    chi2_3, _, dof_3, _ = stats.chi2_contingency(ct_2x3)
    p_mc_3 = _mc_chi2_p(ct_2x3.values)
    v_3 = math.sqrt(chi2_3 / (len(sub) * (min(ct_2x3.shape) - 1)))

    # Keep 2x4 stats as well for backward transparency
    ct_2x4 = pd.crosstab(sub['sex_male'], sub['daily_gaming_ord'])
    chi2_4, p_c4, dof_4, _ = stats.chi2_contingency(ct_2x4)
    p_mc_4 = _mc_chi2_p(ct_2x4.values)

    log.append(
        f"  Sex: Male (n={len(m_vals)}, >=3h={m_ge3} [{100*m_ge3/len(m_vals):.1f}%], >=6h={int((m_vals>=3).sum())} [{100*(m_vals>=3).mean():.1f}%]) vs "
        f"Female (n={len(f_vals)}, >=3h={f_ge3} [{100*f_ge3/len(f_vals):.1f}%], >=6h={int((f_vals>=3).sum())} [{100*(f_vals>=3).mean():.1f}%])"
    )
    log.append(
        f"    Mann-Whitney U={u:.0f}, p={p_u:.4g}, rank-biserial r_rb={r_rb:.3f} | "
        f"Fisher 2x2 (>=3h): OR={or_fisher:.2f}, p={p_fisher:.4g} | "
        f"3-cat chi2({dof_3}, N={len(sub)})={chi2_3:.2f}, MC-p={p_mc_3:.4g}, V={v_3:.3f} | 4-cat MC-p={p_mc_4:.4g}"
    )
    gc_g['sex'] = {
        'male': {'n': int(len(m_vals)), 'ge3h_n': m_ge3, 'ge3h_pct': float(100*m_ge3/len(m_vals)), 'ge6h_n': int((m_vals>=3).sum()), 'ge6h_pct': float(100*(m_vals>=3).mean()), 'm': float(m_vals.mean()), 'sd': float(m_vals.std(ddof=1))},
        'female': {'n': int(len(f_vals)), 'ge3h_n': f_ge3, 'ge3h_pct': float(100*f_ge3/len(f_vals)), 'ge6h_n': int((f_vals>=3).sum()), 'ge6h_pct': float(100*(f_vals>=3).mean()), 'm': float(f_vals.mean()), 'sd': float(f_vals.std(ddof=1))},
        'u': float(u), 'p_u': float(p_u), 'r_rb': float(r_rb),
        'fisher_or': float(or_fisher), 'fisher_p': float(p_fisher),
        'chi2_3cat': float(chi2_3), 'df_3cat': int(dof_3), 'p_mc_3cat': float(p_mc_3), 'v_3cat': float(v_3),
        'p_mc_4cat': float(p_mc_4),
    }

    for grp_col, grp_name in [('faculty_group', 'Faculty'), ('gpa_ord', 'GPA Bracket'), ('income_usd', 'Family Income (USD)')]:
        subg = sub_df[[grp_col, 'daily_gaming_ord', 'daily_gaming_3cat']].dropna()
        levels = sorted(subg[grp_col].unique())
        arrays = [subg.loc[subg[grp_col] == lv, 'daily_gaming_ord'].values for lv in levels]
        h, p_kw = stats.kruskal(*arrays)
        eta2_h = max(0.0, (h - len(levels) + 1) / (len(subg) - len(levels)))
        eps2_sq = h / (len(subg) - 1)
        ct3 = pd.crosstab(subg[grp_col], subg['daily_gaming_3cat'])
        c2, _, d3, _ = stats.chi2_contingency(ct3)
        p_mc = _mc_chi2_p(ct3.values)
        sig_pairs = []
        if p_kw < 0.05:
            n_pairs = len(levels) * (len(levels) - 1) // 2
            for i in range(len(levels)):
                for j in range(i + 1, len(levels)):
                    _, pij = stats.mannwhitneyu(arrays[i], arrays[j], alternative='two-sided')
                    padj = min(1.0, pij * n_pairs)
                    if padj < 0.05:
                        sig_pairs.append(f"{int(levels[i])} vs {int(levels[j])} (p_bonf={padj:.4f})")
        lvl_stats = {str(int(lv)): {'n': int(len(a)), 'ge3h_n': int((a >= 2).sum()), 'ge3h_pct': float(100*(a >= 2).mean()), 'm': float(a.mean()), 'sd': float(a.std(ddof=1))} for lv, a in zip(levels, arrays)}
        log.append(f"  {grp_name} (N={len(subg)}): KW H={h:.2f}, p={p_kw:.4g}, eta2_H={eta2_h:.3f}, eps2={eps2_sq:.3f} | 3-cat MC-p={p_mc:.4g} | pairs={sig_pairs}")
        gc_g[grp_col] = {'n': int(len(subg)), 'kw_h': float(h), 'p_kw': float(p_kw), 'eta2_h': float(eta2_h), 'eps2': float(eps2_sq), 'p_mc_3cat': float(p_mc), 'levels': lvl_stats, 'sig_pairs': sig_pairs}

    res_out['daily_gaming_ord'] = gc_g

    # 2. Clean Bifactor Outcomes + All 5 Subscales + Scale Mean
    outcomes = [
        ('neg_conseq_mean', 'General Negative Consequences (S5-S21)'),
        ('sub_F1_Emotional_18', 'Benign Emotional Engagement (S1-S2)'),
        ('neg_conseq_notime', 'Time-Free Negative Consequences (13 items)'),
    ] + [(f'sub_{fn}', fn) for fn in SPEC_5F] + [('scale_mean', 'Total S1-S21 (Reference)')]
    for dv_col, dv_name in outcomes:
        log.append(f"\n  --- [{label}] Outcome: {dv_name} ---")
        gc_dv = {}
        sub = sub_df[['sex_male', dv_col]].dropna()
        f_vals = sub.loc[sub['sex_male'] == 0, dv_col]
        m_vals = sub.loc[sub['sex_male'] == 1, dv_col]
        u, p_u = stats.mannwhitneyu(m_vals, f_vals, alternative='two-sided')
        r_rb = (2.0 * u) / (len(m_vals) * len(f_vals)) - 1.0
        t_w, p_t = stats.ttest_ind(m_vals, f_vals, equal_var=False)
        pooled_sd = math.sqrt(((len(m_vals)-1)*m_vals.var(ddof=1) + (len(f_vals)-1)*f_vals.var(ddof=1)) / (len(m_vals)+len(f_vals)-2))
        d_cohen = (m_vals.mean() - f_vals.mean()) / pooled_sd
        log.append(f"  Sex: M={m_vals.mean():.2f} ({m_vals.std(ddof=1):.2f}) vs F={f_vals.mean():.2f} ({f_vals.std(ddof=1):.2f}) | U={u:.0f}, p={p_u:.4g}, r_rb={r_rb:.3f}, t={t_w:.2f}, d={d_cohen:.2f}")
        gc_dv['sex'] = {
            'male': {'n': int(len(m_vals)), 'm': float(m_vals.mean()), 'sd': float(m_vals.std(ddof=1))},
            'female': {'n': int(len(f_vals)), 'm': float(f_vals.mean()), 'sd': float(f_vals.std(ddof=1))},
            'u': float(u), 'p_u': float(p_u), 'r_rb': float(r_rb), 't_welch': float(t_w), 'p_t': float(p_t), 'd': float(d_cohen),
        }
        for grp_col, grp_name in [('faculty_group', 'Faculty'), ('gpa_ord', 'GPA Bracket'), ('income_usd', 'Family Income (USD)')]:
            subg = sub_df[[grp_col, dv_col]].dropna()
            levels = sorted(subg[grp_col].unique())
            arrays = [subg.loc[subg[grp_col] == lv, dv_col].values for lv in levels]
            h, p_kw = stats.kruskal(*arrays)
            eta2_h = max(0.0, (h - len(levels) + 1) / (len(subg) - len(levels)))
            eps2_sq = h / (len(subg) - 1)
            f_a, p_a = stats.f_oneway(*arrays)
            sig_pairs = []
            if p_kw < 0.05:
                n_pairs = len(levels) * (len(levels) - 1) // 2
                for i in range(len(levels)):
                    for j in range(i + 1, len(levels)):
                        _, pij = stats.mannwhitneyu(arrays[i], arrays[j], alternative='two-sided')
                        padj = min(1.0, pij * n_pairs)
                        if padj < 0.05:
                            sig_pairs.append(f"{int(levels[i])} vs {int(levels[j])} (p_bonf={padj:.4f})")
            lvl_stats = {str(int(lv)): {'n': int(len(a)), 'm': float(a.mean()), 'sd': float(a.std(ddof=1))} for lv, a in zip(levels, arrays)}
            log.append(f"  {grp_name:13s} (N={len(subg)}): H={h:.2f} (p={p_kw:.4g}, eta2_H={eta2_h:.3f}, eps2={eps2_sq:.3f}) | F={f_a:.2f} (p={p_a:.4g})")
            gc_dv[grp_col] = {'n': int(len(subg)), 'kw_h': float(h), 'p_kw': float(p_kw), 'eta2_h': float(eta2_h), 'eps2': float(eps2_sq), 'f': float(f_a), 'df1': int(len(levels)-1), 'df2': int(len(subg)-len(levels)), 'p_f': float(p_a), 'levels': lvl_stats, 'sig_pairs': sig_pairs}
        res_out[dv_col] = gc_dv
    return res_out


def group_comparisons(df, log, summary):
    log.append("\n=== 3. GROUP COMPARISONS (FULL SAMPLE & ACTIVE-GAMER SUBSAMPLE) ===")
    summary['group_comparisons'] = _run_group_suite(df, 'Full Sample N=626', log)
    summary['group_comparisons_active'] = _run_group_suite(df.loc[df['active_gamer'] == 1].copy(), f"Active Gamers n={(df['active_gamer']==1).sum()}", log)


# ---------------- BIVARIATE NORMAL, POLYCHORIC/TETRACHORIC & ANALYTICAL GAMMA ----------------

_GL_X, _GL_W = np.polynomial.legendre.leggauss(20)


def _bvn_cdf(h, k, rho):
    base = ndtr(h) * ndtr(k)
    r_arr = np.asarray(rho, dtype=float)
    half_r = 0.5 * r_arr
    nodes = half_r[..., None] * (_GL_X + 1.0)
    one_m_r2 = np.maximum(1.0 - nodes ** 2, 1e-12)
    h_arr = np.asarray(h, dtype=float)[..., None]
    k_arr = np.asarray(k, dtype=float)[..., None]
    exponent = -(h_arr ** 2 - 2.0 * nodes * h_arr * k_arr + k_arr ** 2) / (2.0 * one_m_r2)
    integrand = np.exp(exponent) / (2.0 * math.pi * np.sqrt(one_m_r2))
    integral = half_r * np.sum(_GL_W * integrand, axis=-1)
    return np.clip(base + integral, 1e-15, 1.0)


def _poly_cell_probs_gen(thresh_i, thresh_j, rho):
    """
    Exact bivariate normal quadrant probabilities for general C-category ordinal items.
    thresh_i, thresh_j have shape (..., C-1) or lists/1D arrays of length C-1.
    Returns array of shape (..., C*C) ordered row-major (a*C + b).
    """
    ti = [np.asarray(t, dtype=float) for t in thresh_i]
    tj = [np.asarray(t, dtype=float) for t in thresh_j]
    C = len(ti) + 1
    # Cumulative boundary grid F[a, b] for a=0..C, b=0..C (0 at a=0 or b=0; 1 at a=C,b=C)
    # Only interior (1..C-1) x (1..C-1) need _bvn_cdf
    F = [[None] * (C + 1) for _ in range(C + 1)]
    r_arr = np.asarray(rho, dtype=float)
    zeros = np.zeros_like(r_arr, dtype=float)
    for a in range(C + 1):
        F[a][0] = zeros
    for b in range(C + 1):
        F[0][b] = zeros
    for a in range(1, C):
        F[a][C] = np.broadcast_to(ndtr(ti[a - 1]), r_arr.shape)
    for b in range(1, C):
        F[C][b] = np.broadcast_to(ndtr(tj[b - 1]), r_arr.shape)
    F[C][C] = np.ones_like(r_arr, dtype=float)
    for a in range(1, C):
        for b in range(1, C):
            F[a][b] = _bvn_cdf(ti[a - 1], tj[b - 1], r_arr)

    cells = []
    for a in range(C):
        for b in range(C):
            p_ab = F[a + 1][b + 1] - F[a][b + 1] - F[a + 1][b] + F[a][b]
            cells.append(p_ab)
    return np.clip(np.stack(cells, axis=-1), 1e-15, 1.0)


def compute_polychoric_analytical_gamma(X, n_cats=3):
    """
    Vectorized two-step polychoric (or tetrachoric if n_cats=2) correlation matrix R_poly for
    categorical X encoded as integers 1..n_cats, PLUS exact Olsson (1979) / Muthen (1984)
    analytical influence-function asymptotic covariance matrix Gamma_hat = (1/n) * Psi^T @ Psi.
    """
    X_int = np.rint(X).astype(int)
    X_zero = X_int if X_int.min() == 0 else (X_int - 1)
    n, p = X_zero.shape
    C = n_cats
    pairs = [(i, j) for i in range(p) for j in range(i + 1, p)]
    q = len(pairs)
    i_idx = np.array([i for i, _ in pairs], dtype=int)
    j_idx = np.array([j for _, j in pairs], dtype=int)

    # Step 1: Univariate thresholds & per-observation influence IF_tau[m, i, c]
    taus = np.zeros((p, C - 1))
    IF_tau = np.zeros((n, p, C - 1))
    for i in range(p):
        cum_prev = 0.0
        for c in range(C - 1):
            cum_p = float(np.clip(np.mean(X_zero[:, i] <= c), max(cum_prev + 1e-5, 1e-5), 1.0 - (C - 1 - c) * 1e-5))
            cum_prev = cum_p
            tau = float(stats.norm.ppf(cum_p))
            taus[i, c] = tau
            phi_tau = max(float(stats.norm.pdf(tau)), 1e-12)
            IF_tau[:, i, c] = ((X_zero[:, i] <= c).astype(float) - cum_p) / phi_tau

    # Step 2: Vectorized pairwise counts + safeguarded Newton MLE across all q pairs
    codes = X_zero[:, i_idx] * C + X_zero[:, j_idx]  # (n, q)
    counts = np.zeros((q, C * C), dtype=float)
    for cat in range(C * C):
        counts[:, cat] = np.sum(codes == cat, axis=0)

    zero_cell_pairs = int(np.sum(np.any(counts == 0, axis=1)))
    low_cell_count = int(np.sum(counts < 5))
    total_cells = q * C * C
    min_cell = int(counts.min())

    ti_list = [taus[i_idx, c] for c in range(C - 1)]
    tj_list = [taus[j_idx, c] for c in range(C - 1)]

    R_pear = np.corrcoef(X_zero.astype(float), rowvar=False)
    r_vec = np.clip(R_pear[i_idx, j_idx], -0.85, 0.85)
    eps_n = 1e-4
    for _ in range(12):
        ll0 = np.sum(counts * np.log(_poly_cell_probs_gen(ti_list, tj_list, r_vec)), axis=1)
        llp = np.sum(counts * np.log(_poly_cell_probs_gen(ti_list, tj_list, np.clip(r_vec + eps_n, -0.99, 0.99))), axis=1)
        llm = np.sum(counts * np.log(_poly_cell_probs_gen(ti_list, tj_list, np.clip(r_vec - eps_n, -0.99, 0.99))), axis=1)
        grad = (llp - llm) / (2.0 * eps_n)
        hess = (llp - 2.0 * ll0 + llm) / (eps_n ** 2)
        step = np.where(hess < -1e-6, -grad / hess, np.sign(grad) * 0.05)
        step = np.clip(step, -0.25, 0.25)
        r_try = np.clip(r_vec + step, -0.99, 0.99)
        ll_try = np.sum(counts * np.log(_poly_cell_probs_gen(ti_list, tj_list, r_try)), axis=1)
        r_vec = np.where(ll_try >= ll0, r_try, np.clip(r_vec + 0.5 * step, -0.99, 0.99))

    # Scalar bounded fallback for any non-converged boundary pair
    llp_chk = np.sum(counts * np.log(_poly_cell_probs_gen(ti_list, tj_list, np.clip(r_vec + eps_n, -0.99, 0.99))), axis=1)
    llm_chk = np.sum(counts * np.log(_poly_cell_probs_gen(ti_list, tj_list, np.clip(r_vec - eps_n, -0.99, 0.99))), axis=1)
    rem_grad = np.abs(llp_chk - llm_chk) / (2.0 * eps_n)
    for idx in np.where((rem_grad > 1e-2) & (np.abs(r_vec) < 0.985))[0]:
        i, j = pairs[idx]
        c_vec = counts[idx]
        res_s = optimize.minimize_scalar(
            lambda r: -float(np.sum(c_vec * np.log(_poly_cell_probs_gen(taus[i], taus[j], r)))),
            bounds=(-0.99, 0.99), method='bounded', options={'xatol': 1e-6}
        )
        r_vec[idx] = float(res_s.x)

    extreme_pairs = int(np.sum(np.abs(r_vec) > 0.98))
    R_poly = np.eye(p)
    R_poly[i_idx, j_idx] = r_vec
    R_poly[j_idx, i_idx] = r_vec
    s_hat = r_vec.copy()

    # Step 3: Vectorized analytical derivatives wrt rho and thresholds -> Psi (n x q)
    eps_d = 1e-5
    r_p = np.minimum(r_vec + eps_d, 0.999)
    r_m = np.maximum(r_vec - eps_d, -0.999)
    p0 = _poly_cell_probs_gen(ti_list, tj_list, r_vec)  # (q, C*C)
    dp_dr = (_poly_cell_probs_gen(ti_list, tj_list, r_p) - _poly_cell_probs_gen(ti_list, tj_list, r_m)) / (r_p - r_m)[:, None]
    I_rr = np.sum((dp_dr ** 2) / p0, axis=1)  # (q,)

    score_per_cell = dp_dr / p0  # (q, C*C)
    g_m = score_per_cell[np.arange(q)[None, :], codes]  # (n, q)

    thresh_corr = np.zeros((n, q))
    for c in range(C - 1):
        ti_p = [arr.copy() for arr in ti_list]; ti_p[c] = ti_p[c] + eps_d
        ti_m = [arr.copy() for arr in ti_list]; ti_m[c] = ti_m[c] - eps_d
        dp_dt = (_poly_cell_probs_gen(ti_p, tj_list, r_vec) - _poly_cell_probs_gen(ti_m, tj_list, r_vec)) / (2.0 * eps_d)
        I_rt = np.sum(dp_dr * dp_dt / p0, axis=1)  # (q,)
        thresh_corr += IF_tau[:, i_idx, c] * I_rt[None, :]

        tj_p = [arr.copy() for arr in tj_list]; tj_p[c] = tj_p[c] + eps_d
        tj_m = [arr.copy() for arr in tj_list]; tj_m[c] = tj_m[c] - eps_d
        dp_dtj = (_poly_cell_probs_gen(ti_list, tj_p, r_vec) - _poly_cell_probs_gen(ti_list, tj_m, r_vec)) / (2.0 * eps_d)
        I_rtj = np.sum(dp_dr * dp_dtj / p0, axis=1)
        thresh_corr += IF_tau[:, j_idx, c] * I_rtj[None, :]

    Psi = (g_m - thresh_corr) / np.maximum(I_rr[None, :], 1e-12)

    min_eig_raw = float(np.linalg.eigvalsh(R_poly).min())
    pd_adjusted = False
    if min_eig_raw < 1e-4:
        pd_adjusted = True
        evals, evecs = np.linalg.eigh(R_poly)
        evals = np.maximum(evals, 1e-4)
        R_pd = (evecs * evals) @ evecs.T
        d_inv = 1.0 / np.sqrt(np.diag(R_pd))
        R_poly = R_pd * np.outer(d_inv, d_inv)
        np.fill_diagonal(R_poly, 1.0)
        s_hat = R_poly[i_idx, j_idx].copy()

    Gamma_hat = (Psi.T @ Psi) / float(n)
    gamma_rank = int(np.linalg.matrix_rank(Gamma_hat))

    return {
        'R_poly': R_poly, 's_hat': s_hat, 'Gamma_hat': Gamma_hat, 'taus': taus,
        'IF_tau': IF_tau, 'Psi_s': Psi,
        'pairs': pairs, 'n': n, 'p': p, 'n_cats': C,
        'min_eig_raw': min_eig_raw, 'pd_adjusted': pd_adjusted,
        'gamma_rank': gamma_rank, 'zero_cell_pairs': zero_cell_pairs,
        'pct_cells_lt5': float(100.0 * low_cell_count / total_cells), 'min_cell': min_cell,
        'extreme_pairs': extreme_pairs,
    }


def compute_polychoric_matrix_only(X):
    """Fast pairwise 2-step polychoric correlation matrix for EFA half (no Gamma)."""
    X_zero = np.rint(X).astype(int) - 1
    n, p = X_zero.shape
    taus = np.zeros((p, 2))
    for i in range(p):
        c1 = np.clip(np.mean(X_zero[:, i] <= 0), 1e-5, 1.0 - 2e-5)
        c2 = np.clip(np.mean(X_zero[:, i] <= 1), c1 + 1e-5, 1.0 - 1e-5)
        taus[i, 0] = stats.norm.ppf(c1)
        taus[i, 1] = stats.norm.ppf(c2)
    R_poly = np.eye(p)
    for i in range(p):
        for j in range(i + 1, p):
            codes = X_zero[:, i] * 3 + X_zero[:, j]
            counts = np.bincount(codes, minlength=9).astype(float)
            res = optimize.minimize_scalar(
                lambda r: -float(np.sum(counts * np.log(_poly_cell_probs_gen(taus[i], taus[j], r)))),
                bounds=(-0.99, 0.99), method='bounded', options={'xatol': 1e-6}
            )
            R_poly[i, j] = R_poly[j, i] = float(res.x)
    min_eig = float(np.linalg.eigvalsh(R_poly).min())
    return R_poly, taus, min_eig


def kmo_bartlett_from_R(R, n):
    p = R.shape[0]
    detR = max(float(np.linalg.det(R)), 1e-300)
    chi2 = -(n - 1 - (2 * p + 5) / 6.0) * math.log(detR)
    dof = p * (p - 1) // 2
    p_val = float(stats.chi2.sf(chi2, dof))

    invR = np.linalg.inv(R)
    D = np.diag(1.0 / np.sqrt(np.diag(invR)))
    P = -D @ invR @ D
    np.fill_diagonal(P, 0.0)
    R_off = R.copy()
    np.fill_diagonal(R_off, 0.0)
    r2_sum = np.sum(R_off ** 2)
    p2_sum = np.sum(P ** 2)
    kmo = r2_sum / (r2_sum + p2_sum)
    return float(kmo), float(chi2), int(dof), p_val


def paf_promax_from_R(R, n_factors, kappa=4, max_iter=150):
    p = R.shape[0]
    invR = np.linalg.inv(R)
    h2 = np.clip(1.0 - 1.0 / np.diag(invR), 0.0, 0.999)
    for _ in range(max_iter):
        R_red = R.copy()
        np.fill_diagonal(R_red, h2)
        evals, evecs = np.linalg.eigh(R_red)
        idx = np.argsort(evals)[::-1]
        evals = evals[idx][:n_factors]
        evecs = evecs[:, idx][:, :n_factors]
        A = evecs * np.sqrt(np.maximum(evals, 1e-12))
        new_h2 = np.clip(np.sum(A ** 2, axis=1), 0.0, 0.999)
        if np.max(np.abs(new_h2 - h2)) < 1e-6:
            h2 = new_h2
            break
        h2 = new_h2

    row_norms = np.sqrt(np.sum(A ** 2, axis=1, keepdims=True))
    row_norms[row_norms == 0] = 1.0
    An = A / row_norms
    R_rot = np.eye(n_factors)
    d = 0.0
    for _ in range(150):
        d_old = d
        Lambda = An @ R_rot
        u, s, vt = np.linalg.svd(An.T @ (Lambda ** 3 - (1.0 / p) * Lambda @ np.diag(np.sum(Lambda ** 2, axis=0))))
        R_rot = u @ vt
        d = np.sum(s)
        if d_old != 0 and abs(d - d_old) < 1e-7:
            break
    V = (An @ R_rot) * row_norms

    Vn = V / np.sqrt(np.sum(V ** 2, axis=1, keepdims=True))
    P_target = np.sign(Vn) * (np.abs(Vn) ** kappa)
    Q, _, _, _ = np.linalg.lstsq(V, P_target, rcond=None)
    Q = Q / np.sqrt(np.sum(Q ** 2, axis=0))
    D = np.diag(np.sqrt(np.diag(np.linalg.inv(Q.T @ Q))))
    C = Q @ D
    T_mat = np.linalg.inv(C)
    Phi_exact = T_mat @ T_mat.T
    Pattern_exact = V @ C
    for k in range(n_factors):
        if Pattern_exact[:, k].sum() < 0:
            Pattern_exact[:, k] *= -1
            Phi_exact[k, :] *= -1
            Phi_exact[:, k] *= -1
    recon = Pattern_exact @ Phi_exact @ Pattern_exact.T
    return Pattern_exact, Phi_exact, h2, float(np.max(np.abs((A @ A.T) - recon)))


def polychoric_parallel_analysis(R_obs, taus, n, n_iter=100, seed=SEED):
    """Parallel analysis generating random ordinal data at the exact empirical item thresholds."""
    rng = np.random.default_rng(seed)
    p = R_obs.shape[0]
    evals_obs = np.sort(np.linalg.eigvalsh(R_obs))[::-1]
    pairs = [(i, j) for i in range(p) for j in range(i + 1, p)]
    i_idx = np.array([i for i, _ in pairs])
    j_idx = np.array([j for _, j in pairs])
    t1_arr = taus[:, 0]
    t2_arr = taus[:, 1]
    ti1, ti2 = t1_arr[i_idx], t2_arr[i_idx]
    tj1, tj2 = t1_arr[j_idx], t2_arr[j_idx]

    rand_evals = np.zeros((n_iter, p))
    eps_d = 1e-3
    for it in range(n_iter):
        Z = rng.standard_normal((n, p))
        Xr = (Z >= t1_arr[None, :]).astype(int) + (Z >= t2_arr[None, :]).astype(int)  # 0,1,2
        codes = Xr[:, i_idx] * 3 + Xr[:, j_idx]  # (n, 210)
        counts = np.zeros((len(pairs), 9), dtype=float)
        for cat in range(9):
            counts[:, cat] = np.sum(codes == cat, axis=0)

        # Initialize at Pearson r and do 5 safeguarded damped Newton steps vectorized across all 210 pairs
        R_pear = np.corrcoef(Xr.astype(float), rowvar=False)
        rv = np.clip(R_pear[i_idx, j_idx], -0.8, 0.8)
        for _ in range(5):
            ll0 = np.sum(counts * np.log(_poly_cell_probs_gen([ti1, ti2], [tj1, tj2], rv)), axis=1)
            llp = np.sum(counts * np.log(_poly_cell_probs_gen([ti1, ti2], [tj1, tj2], np.clip(rv + eps_d, -0.95, 0.95))), axis=1)
            llm = np.sum(counts * np.log(_poly_cell_probs_gen([ti1, ti2], [tj1, tj2], np.clip(rv - eps_d, -0.95, 0.95))), axis=1)
            g = (llp - llm) / (2.0 * eps_d)
            h = (llp - 2.0 * ll0 + llm) / (eps_d ** 2)
            step = np.where(h < -1e-6, -g / h, np.sign(g) * 0.05)
            rv = np.clip(rv + np.clip(step, -0.2, 0.2), -0.95, 0.95)
        R_rand = np.eye(p)
        R_rand[i_idx, j_idx] = rv
        R_rand[j_idx, i_idx] = rv
        rand_evals[it] = np.sort(np.linalg.eigvalsh(R_rand))[::-1]
    return evals_obs, np.mean(rand_evals, axis=0), np.percentile(rand_evals, 95, axis=0)


# ---------------- CFA ESTIMATORS (WLSMV, BIFACTOR, ML + AIC/BIC, INVARIANCE) ----------------

def _rmsea_ci(chi2_val, df, n, alpha=0.05):
    def find_nc(target_cdf):
        if stats.chi2.cdf(chi2_val, df) < target_cdf:
            return 0.0
        lo, hi = 0.0, max(50.0, chi2_val * 3.0)
        while stats.ncx2.cdf(chi2_val, df, hi) > target_cdf and hi < 1e6:
            hi *= 2.0
        return optimize.brentq(lambda nc: stats.ncx2.cdf(chi2_val, df, nc) - target_cdf, lo, hi)
    nc_lo = find_nc(1.0 - alpha / 2.0)
    nc_hi = find_nc(alpha / 2.0)
    return float(math.sqrt(nc_lo / (df * (n - 1)))), float(math.sqrt(nc_hi / (df * (n - 1))))


def fit_polychoric_dwls_cfa(poly_info, factor_spec, all_items_order, bifactor=False, n_starts=3, init_theta=None):
    """
    Ordered-categorical DWLS CFA with exact WLSMV scaling (Asparouhov & Muthen, 2010)
    using analytical Gamma_hat. Supports correlated factor models (bifactor=False) and
    orthogonal bifactor models (bifactor=True, where factor_spec['General'] is the general factor
    plus specific factors G_k).
    """
    n = poly_info['n']
    full_pos = {it: idx for idx, it in enumerate(all_items_order)}

    factor_names = list(factor_spec.keys())
    k = len(factor_names)
    used_items = []
    for fn in factor_names:
        for it in factor_spec[fn]:
            if it not in used_items:
                used_items.append(it)
    p = len(used_items)
    pos = {it: idx for idx, it in enumerate(used_items)}

    sub_idx = [full_pos[it] for it in used_items]
    R_sub = poly_info['R_poly'][np.ix_(sub_idx, sub_idx)]

    full_pair_map = {pair: idx for idx, pair in enumerate(poly_info['pairs'])}
    sub_pairs = [(i, j) for i in range(p) for j in range(i + 1, p)]
    sub_gamma_idx = []
    for i, j in sub_pairs:
        gi, gj = sub_idx[i], sub_idx[j]
        a, b = (gi, gj) if gi < gj else (gj, gi)
        sub_gamma_idx.append(full_pair_map[(a, b)])

    s_obs = np.array([R_sub[i, j] for i, j in sub_pairs], dtype=float)
    Gamma = poly_info['Gamma_hat'][np.ix_(sub_gamma_idx, sub_gamma_idx)]
    w_d = 1.0 / np.maximum(np.diag(Gamma), 1e-6)
    W_D = np.diag(w_d)
    q = len(sub_pairs)

    loading_pairs = []
    for fi, fn in enumerate(factor_names):
        for it in factor_spec[fn]:
            loading_pairs.append((pos[it], fi))
    n_load = len(loading_pairs)
    n_chol = 0 if bifactor else k * (k - 1) // 2
    m = n_load + n_chol
    df = q - m

    pair_rows = np.array([i for i, _ in sub_pairs], dtype=int)
    pair_cols = np.array([j for _, j in sub_pairs], dtype=int)

    def unpack_sigma(theta):
        lam_vals = theta[:n_load]
        Lam = np.zeros((p, k))
        for idx, (ii, fi) in enumerate(loading_pairs):
            Lam[ii, fi] = lam_vals[idx]
        if bifactor:
            Phi = np.eye(k)
        else:
            chol_raw = theta[n_load:]
            L = np.eye(k)
            c_idx = 0
            for row in range(1, k):
                for col in range(row):
                    L[row, col] = chol_raw[c_idx]
                    c_idx += 1
                L[row, :] = L[row, :] / np.linalg.norm(L[row, :])
            Phi = L @ L.T
        Sigma_common = Lam @ Phi @ Lam.T
        h2 = np.diag(Sigma_common)
        psi = 1.0 - h2
        Sigma_model = Sigma_common.copy()
        np.fill_diagonal(Sigma_model, 1.0)
        sigma_vec = Sigma_model[pair_rows, pair_cols]
        return Lam, Phi, psi, Sigma_model, sigma_vec

    def f_dwls(theta):
        _, _, psi, _, sigma_vec = unpack_sigma(theta)
        resid = s_obs - sigma_vec
        q_val = float(np.sum(w_d * (resid ** 2)))
        heywood = np.sum(np.maximum(0.02 - psi, 0.0) ** 2)
        return q_val + 1e4 * heywood

    best_res = None
    rng = np.random.default_rng(SEED)
    for start_idx in range(n_starts):
        if start_idx == 0 and init_theta is not None:
            x0 = init_theta.copy()
        else:
            if start_idx == 0:
                if bifactor:
                    lam0 = np.array([0.60 if fi == 0 else 0.35 for _, fi in loading_pairs])
                else:
                    lam0 = np.full(n_load, 0.70)
                chol0 = np.full(n_chol, 0.25)
            else:
                if bifactor:
                    lam0 = np.array([rng.uniform(0.40, 0.75) if fi == 0 else rng.uniform(0.15, 0.55) for _, fi in loading_pairs])
                else:
                    lam0 = rng.uniform(0.45, 0.85, size=n_load)
                chol0 = rng.uniform(0.05, 0.45, size=n_chol)
            x0 = np.concatenate([lam0, chol0])
        bounds = [(-0.98, 0.98)] * n_load + [(-3.0, 3.0)] * n_chol
        res = optimize.minimize(f_dwls, x0, method='L-BFGS-B', bounds=bounds, options={'maxiter': 600, 'ftol': 1e-9, 'gtol': 1e-6})
        if best_res is None or res.fun < best_res.fun:
            best_res = res

    Lam, Phi, psi, Sigma_model, sigma_hat = unpack_sigma(best_res.x)
    # Orient factors so sum of loadings is positive
    for fi in range(k):
        if Lam[:, fi].sum() < 0:
            Lam[:, fi] *= -1
            Phi[fi, :] *= -1
            Phi[:, fi] *= -1
    t_dwls = float(n * np.sum(w_d * ((s_obs - sigma_hat) ** 2)))

    eps_j = 1e-6
    J = np.zeros((q, m))
    x_opt = best_res.x
    for j in range(m):
        dx = np.zeros(m)
        dx[j] = eps_j
        _, _, _, _, sp = unpack_sigma(x_opt + dx)
        _, _, _, _, sm_ = unpack_sigma(x_opt - dx)
        J[:, j] = (sp - sm_) / (2.0 * eps_j)

    JtWJ_inv = np.linalg.pinv(J.T @ W_D @ J)
    U = W_D - W_D @ J @ JtWJ_inv @ J.T @ W_D
    UG = U @ Gamma
    tr1 = float(np.trace(UG))
    tr2 = float(np.trace(UG @ UG))

    scale_a = math.sqrt(df / max(tr2, 1e-12))
    shift_b = df - scale_a * tr1
    chi2_wlsmv = max(scale_a * t_dwls + shift_b, 0.0)
    p_val = float(stats.chi2.sf(chi2_wlsmv, df))

    df_null = q
    t0_dwls = float(n * np.sum(w_d * (s_obs ** 2)))
    UG0 = W_D @ Gamma
    tr1_0 = float(np.trace(UG0))
    tr2_0 = float(np.trace(UG0 @ UG0))
    a0 = math.sqrt(df_null / max(tr2_0, 1e-12))
    b0 = df_null - a0 * tr1_0
    chi2_null_wlsmv = max(a0 * t0_dwls + b0, 0.0)

    cfi = 1.0 - max(chi2_wlsmv - df, 0.0) / max(chi2_null_wlsmv - df_null, 1e-12)
    tli = ((chi2_null_wlsmv / df_null) - (chi2_wlsmv / df)) / ((chi2_null_wlsmv / df_null) - 1.0)
    rmsea = math.sqrt(max(chi2_wlsmv - df, 0.0) / (df * (n - 1)))
    r90_lo, r90_hi = _rmsea_ci(chi2_wlsmv, df, n, 0.10)
    r95_lo, r95_hi = _rmsea_ci(chi2_wlsmv, df, n, 0.05)

    diff = R_sub - Sigma_model
    tril_idx = np.tril_indices(p)
    srmr_poly = math.sqrt(float(np.mean(diff[tril_idx] ** 2)))

    omegas_ord = {}
    for fi, fn in enumerate(factor_names):
        its_idx = [pos[it] for it in factor_spec[fn]]
        lams = Lam[its_idx, fi]
        thetas = np.maximum(psi[its_idx] if bifactor else (1.0 - lams ** 2), 1e-6)
        omegas_ord[fn] = float((lams.sum() ** 2) / ((lams.sum() ** 2) + thetas.sum()))

    bifactor_indices = None
    if bifactor:
        lam_g = Lam[:, 0]
        lam_s_mat = Lam[:, 1:]
        sum_g_sq = float(lam_g.sum() ** 2)
        sum_s_sq_list = [float(lam_s_mat[:, fi - 1].sum() ** 2) for fi in range(1, k)]
        sum_psi = float(psi.sum())
        denom_tot = sum_g_sq + sum(sum_s_sq_list) + sum_psi
        omega_total = (sum_g_sq + sum(sum_s_sq_list)) / denom_tot
        omega_h = sum_g_sq / denom_tot
        omega_hs = {}
        for fi in range(1, k):
            fn = factor_names[fi]
            its_idx = [pos[it] for it in factor_spec[fn]]
            sg_k = float(lam_g[its_idx].sum() ** 2)
            ss_k = float(lam_s_mat[its_idx, fi - 1].sum() ** 2)
            sp_k = float(psi[its_idx].sum())
            omega_hs[fn] = ss_k / (sg_k + ss_k + sp_k)
        ssq_g = float(np.sum(lam_g ** 2))
        ssq_s = float(np.sum(lam_s_mat ** 2))
        ecv = ssq_g / (ssq_g + ssq_s)
        spec_sizes = [len(factor_spec[fn]) for fn in factor_names[1:]]
        tot_pairs = p * (p - 1) // 2
        within_pairs = sum(sz * (sz - 1) // 2 for sz in spec_sizes)
        puc = (tot_pairs - within_pairs) / float(tot_pairs)
        bifactor_indices = {
            'omega_total': float(omega_total), 'omega_h': float(omega_h),
            'omega_hs': omega_hs, 'ecv': float(ecv), 'puc': float(puc),
        }

    return {
        'converged': bool(best_res.success), 'n': int(n), 'p': int(p),
        't_dwls': t_dwls, 'chi2_wlsmv': chi2_wlsmv, 'df': int(df),
        'chi2_df': chi2_wlsmv / df, 'p_val': p_val, 'scale_a': scale_a, 'shift_b': shift_b,
        'cfi': float(cfi), 'tli': float(tli), 'rmsea': float(rmsea),
        'rmsea_90': (r90_lo, r90_hi), 'rmsea_95': (r95_lo, r95_hi),
        'srmr': float(srmr_poly), 'Lam': Lam, 'Phi': Phi, 'psi': psi,
        'used_items': used_items, 'loading_pairs': loading_pairs,
        'factor_names': factor_names, 'omegas': omegas_ord,
        'bifactor': bifactor_indices, 'min_psi': float(psi.min()), 'x_opt': best_res.x.copy(),
    }


def fit_ml_cfa(X, factor_spec, all_items_order=None, bifactor=False, n_starts=2):
    n, p_full = X.shape
    factor_names = list(factor_spec.keys())
    k = len(factor_names)
    used_items = []
    for fn in factor_names:
        for it in factor_spec[fn]:
            if it not in used_items:
                used_items.append(it)
    p = len(used_items)
    if all_items_order is None:
        all_items_order = [f'S{i}' for i in range(1, p_full + 1)]
    full_pos = {it: idx for idx, it in enumerate(all_items_order)}
    sub_idx = [full_pos[it] for it in used_items]
    S = np.corrcoef(X[:, sub_idx], rowvar=False)
    sign_S, logdet_S = np.linalg.slogdet(S)
    assert sign_S > 0

    pos = {it: idx for idx, it in enumerate(used_items)}
    loading_pairs = [(pos[it], fi) for fi, fn in enumerate(factor_names) for it in factor_spec[fn]]
    n_load = len(loading_pairs)
    n_chol = 0 if bifactor else k * (k - 1) // 2

    def unpack(theta):
        lam_vals = theta[:n_load]
        chol_raw = theta[n_load:n_load + n_chol]
        log_psi = theta[n_load + n_chol:]
        Lam = np.zeros((p, k))
        for idx, (ii, fi) in enumerate(loading_pairs):
            Lam[ii, fi] = lam_vals[idx]
        if bifactor:
            Phi = np.eye(k)
        else:
            L = np.eye(k)
            c_idx = 0
            for row in range(1, k):
                for col in range(row):
                    L[row, col] = chol_raw[c_idx]
                    c_idx += 1
                L[row, :] = L[row, :] / np.linalg.norm(L[row, :])
            Phi = L @ L.T
        psi = np.exp(np.clip(log_psi, -8.0, 2.0))
        Sigma = Lam @ Phi @ Lam.T + np.diag(psi)
        return Lam, Phi, psi, Sigma

    def fml(theta):
        _, _, _, Sigma = unpack(theta)
        sign, logdet_Sig = np.linalg.slogdet(Sigma)
        if sign <= 0:
            return 1e10
        try:
            tr_term = np.trace(np.linalg.solve(Sigma, S))
        except np.linalg.LinAlgError:
            return 1e10
        return logdet_Sig + tr_term - logdet_S - p

    best_res = None
    rng = np.random.default_rng(SEED)
    for start_idx in range(n_starts):
        if start_idx == 0:
            lam0 = np.array([0.55 if fi == 0 else 0.30 for _, fi in loading_pairs]) if bifactor else np.full(n_load, 0.65)
            chol0 = np.full(n_chol, 0.25)
            psi0 = np.full(p, math.log(0.55))
        else:
            lam0 = np.array([rng.uniform(0.35, 0.70) if fi == 0 else rng.uniform(0.10, 0.45) for _, fi in loading_pairs]) if bifactor else rng.uniform(0.45, 0.80, size=n_load)
            chol0 = rng.uniform(0.05, 0.45, size=n_chol)
            psi0 = np.log(rng.uniform(0.35, 0.70, size=p))
        x0 = np.concatenate([lam0, chol0, psi0])
        bounds = [(-1.5, 1.5)] * n_load + [(-3.0, 3.0)] * n_chol + [(-6.0, 1.5)] * p
        res = optimize.minimize(fml, x0, method='L-BFGS-B', bounds=bounds, options={'maxiter': 600, 'ftol': 1e-9, 'gtol': 1e-6})
        if best_res is None or res.fun < best_res.fun:
            best_res = res

    Lam, Phi, psi, Sigma = unpack(best_res.x)
    d_sig = np.sqrt(np.diag(Sigma))
    Lam_std = Lam / d_sig[:, None]
    psi_std = psi / (d_sig ** 2)
    Sigma_std = Sigma / np.outer(d_sig, d_sig)
    for fi in range(k):
        if Lam_std[:, fi].sum() < 0:
            Lam_std[:, fi] *= -1
            Phi[fi, :] *= -1
            Phi[:, fi] *= -1

    f_min = best_res.fun
    chi2 = (n - 1) * f_min
    n_free = n_load + n_chol + p
    df = p * (p + 1) // 2 - n_free
    p_val = float(stats.chi2.sf(chi2, df))

    # Full Gaussian AIC and BIC (on standardized S) + chi2-based relative AIC/BIC
    neg2ll_norm = n * (f_min + logdet_S + p + p * math.log(2.0 * math.pi))
    aic = neg2ll_norm + 2.0 * n_free
    bic = neg2ll_norm + math.log(n) * n_free

    chi2_null = -(n - 1) * logdet_S
    df_null = p * (p - 1) // 2
    cfi = 1.0 - max(chi2 - df, 0.0) / max(chi2_null - df_null, 1e-12)
    tli = ((chi2_null / df_null) - (chi2 / df)) / ((chi2_null / df_null) - 1.0)
    rmsea = math.sqrt(max(chi2 - df, 0.0) / (df * (n - 1)))
    r90_lo, r90_hi = _rmsea_ci(chi2, df, n, 0.10)
    r95_lo, r95_hi = _rmsea_ci(chi2, df, n, 0.05)

    diff = S - Sigma_std
    tril_idx = np.tril_indices(p)
    srmr = math.sqrt(float(np.mean(diff[tril_idx] ** 2)))

    omegas = {}
    for fi, fn in enumerate(factor_names):
        its_idx = [pos[it] for it in factor_spec[fn]]
        lams = Lam_std[its_idx, fi]
        thetas = psi_std[its_idx]
        omegas[fn] = float((lams.sum() ** 2) / ((lams.sum() ** 2) + thetas.sum()))

    return {
        'converged': bool(best_res.success), 'n': int(n), 'p': int(p),
        'chi2': float(chi2), 'df': int(df), 'chi2_df': float(chi2 / df), 'p_val': p_val,
        'aic': float(aic), 'bic': float(bic), 'n_free': int(n_free),
        'cfi': float(cfi), 'tli': float(tli), 'rmsea': float(rmsea),
        'rmsea_90': (r90_lo, r90_hi), 'rmsea_95': (r95_lo, r95_hi),
        'srmr': float(srmr), 'Lam': Lam_std, 'Phi': Phi, 'psi': psi_std,
        'used_items': used_items, 'loading_pairs': loading_pairs,
        'factor_names': factor_names, 'omegas': omegas,
    }


def categorical_omega_gy(Lam_sub, taus_sub):
    """
    Observed-score categorical McDonald's omega for 3-category ordinal items (1, 2, 3)
    following Green & Yang (2009, Psychometrika, Eq. 21) via bivariate normal probabilities.
    """
    m_it = len(Lam_sub)
    E_y = np.zeros(m_it)
    Var_y = np.zeros(m_it)
    for i in range(m_it):
        p1 = float(ndtr(taus_sub[i, 0]))
        p2 = float(ndtr(taus_sub[i, 1])) - p1
        p3 = 1.0 - p1 - p2
        probs = np.array([p1, p2, p3])
        scores = np.array([1.0, 2.0, 3.0])
        ey = float(np.sum(scores * probs))
        E_y[i] = ey
        Var_y[i] = float(np.sum((scores ** 2) * probs)) - ey ** 2

    cov_off_sum = 0.0
    score_grid = np.outer(np.array([1.0, 2.0, 3.0]), np.array([1.0, 2.0, 3.0])).ravel()
    for i in range(m_it):
        for j in range(i + 1, m_it):
            r_mod = float(np.clip(Lam_sub[i] * Lam_sub[j], -0.995, 0.995))
            pr = _poly_cell_probs_gen(taus_sub[i], taus_sub[j], r_mod)
            e_xy = float(np.sum(score_grid * pr))
            cov_off_sum += 2.0 * (e_xy - E_y[i] * E_y[j])

    num = cov_off_sum
    denom = float(np.sum(Var_y)) + cov_off_sum
    # Note: Green & Yang (2009) Eq 21 uses implied common variance divided by implied total variance
    # For single-factor items, exact true-score variance is sum_{i,j} Cov_mod(Y_i, Y_j) using tau-implied polychoric model:
    cov_true_sum = cov_off_sum + sum(
        (float(np.sum(score_grid * _poly_cell_probs_gen(taus_sub[i], taus_sub[i], min(float(Lam_sub[i] ** 2), 0.995)))) - E_y[i] ** 2)
        for i in range(m_it)
    )
    return float(cov_true_sum / denom)


def fit_multigroup_sex_wlsmv(poly_F, poly_M, factor_spec, all_items_order):
    """
    Ordered-categorical 2-group (Female vs Male) Polychoric DWLS/WLSMV CFA for Configural,
    Metric (equal factor loadings), and Scalar (equal thresholds + loadings, Wu & Estabrook, 2016)
    invariance on joint analytical threshold + polychoric asymptotic covariances.
    """
    nF, nM = poly_F['n'], poly_M['n']
    N_tot = nF + nM
    full_pos = {it: idx for idx, it in enumerate(all_items_order)}
    factor_names = list(factor_spec.keys())
    k = len(factor_names)
    used_items = [it for fn in factor_names for it in factor_spec[fn]]
    p = len(used_items)
    pos = {it: idx for idx, it in enumerate(used_items)}
    sub_idx = [full_pos[it] for it in used_items]
    sub_pairs = [(i, j) for i in range(p) for j in range(i + 1, p)]
    q_g = len(sub_pairs)
    pair_rows = np.array([i for i, _ in sub_pairs], dtype=int)
    pair_cols = np.array([j for _, j in sub_pairs], dtype=int)

    full_pair_map = {pair: idx for idx, pair in enumerate(poly_F['pairs'])}
    sub_gamma_idx = [full_pair_map[(min(sub_idx[i], sub_idx[j]), max(sub_idx[i], sub_idx[j]))] for i, j in sub_pairs]

    tauF_obs = poly_F['taus'][sub_idx, :]  # (p, 2)
    tauM_obs = poly_M['taus'][sub_idx, :]
    RF = poly_F['R_poly'][np.ix_(sub_idx, sub_idx)]
    RM = poly_M['R_poly'][np.ix_(sub_idx, sub_idx)]
    s_F = np.array([RF[i, j] for i, j in sub_pairs])
    s_M = np.array([RM[i, j] for i, j in sub_pairs])
    s_all = np.concatenate([s_F, s_M])

    n_tau_g = 2 * p
    m_g = n_tau_g + q_g
    m_all = np.concatenate([tauF_obs.ravel(), s_F, tauM_obs.ravel(), s_M])

    PsiF_j = np.hstack([poly_F['IF_tau'][:, sub_idx, :].reshape(nF, n_tau_g), poly_F['Psi_s'][:, sub_gamma_idx]])
    PsiM_j = np.hstack([poly_M['IF_tau'][:, sub_idx, :].reshape(nM, n_tau_g), poly_M['Psi_s'][:, sub_gamma_idx]])
    GF_j = ((PsiF_j.T @ PsiF_j) / float(nF)) * (float(N_tot) / nF)
    GM_j = ((PsiM_j.T @ PsiM_j) / float(nM)) * (float(N_tot) / nM)
    Gamma_joint = np.zeros((2 * m_g, 2 * m_g))
    Gamma_joint[:m_g, :m_g] = GF_j
    Gamma_joint[m_g:, m_g:] = GM_j

    w_joint = 1.0 / np.maximum(np.diag(Gamma_joint), 1e-6)
    W_J = np.diag(w_joint)

    s_idx_joint = np.concatenate([np.arange(n_tau_g, m_g), np.arange(m_g + n_tau_g, 2 * m_g)])
    tauF_idx_joint = np.arange(0, n_tau_g)
    tauM_idx_joint = np.arange(m_g, m_g + n_tau_g)

    GF_s = GF_j[n_tau_g:, n_tau_g:]
    GM_s = GM_j[n_tau_g:, n_tau_g:]
    Gamma_s = np.zeros((2 * q_g, 2 * q_g))
    Gamma_s[:q_g, :q_g] = GF_s
    Gamma_s[q_g:, q_g:] = GM_s
    w_s = w_joint[s_idx_joint]
    W_Ds = np.diag(w_s)

    # Independence null baseline (thresholds free, all correlations = 0)
    df0 = 2 * q_g
    t0 = float(N_tot * np.sum(w_s * (s_all ** 2)))
    UG0 = W_Ds @ Gamma_s
    a0 = math.sqrt(df0 / max(float(np.trace(UG0 @ UG0)), 1e-12))
    b0 = df0 - a0 * float(np.trace(UG0))
    chi2_0 = max(a0 * t0 + b0, 0.0)

    loading_pairs = [(pos[it], fi) for fi, fn in enumerate(factor_names) for it in factor_spec[fn]]
    n_load = len(loading_pairs)
    n_chol = k * (k - 1) // 2

    def build_Phi(chol_raw):
        L = np.eye(k)
        c_idx = 0
        for row in range(1, k):
            for col in range(row):
                L[row, col] = chol_raw[c_idx]
                c_idx += 1
            L[row, :] = L[row, :] / np.linalg.norm(L[row, :])
        return L @ L.T

    def _finish_wlsmv(t_dwls, J_full, df_mod, SigF, SigM):
        JtWJ_inv = np.linalg.pinv(J_full.T @ W_J @ J_full)
        U = W_J - W_J @ J_full @ JtWJ_inv @ J_full.T @ W_J
        UG = U @ Gamma_joint
        tr1 = float(np.trace(UG))
        tr2 = float(np.trace(UG @ UG))
        scale_a = math.sqrt(df_mod / max(tr2, 1e-12))
        shift_b = df_mod - scale_a * tr1
        chi2_w = max(scale_a * t_dwls + shift_b, 0.0)
        cfi = 1.0 - max(chi2_w - df_mod, 0.0) / max(chi2_0 - df0, 1e-12)
        tli = ((chi2_0 / df0) - (chi2_w / df_mod)) / ((chi2_0 / df0) - 1.0)
        rmsea = math.sqrt(max(chi2_w - df_mod, 0.0) / (df_mod * (N_tot - 2)))
        tril_idx = np.tril_indices(p)
        srmr = math.sqrt(0.5 * (float(np.mean((RF - SigF)[tril_idx] ** 2)) + float(np.mean((RM - SigM)[tril_idx] ** 2))))
        return {'t_dwls': t_dwls, 'chi2': chi2_w, 'df': int(df_mod), 'cfi': float(cfi), 'tli': float(tli), 'rmsea': float(rmsea), 'srmr': float(srmr)}

    def eval_free_tau_wlsmv(sigma_s_fn, x_opt, df_mod):
        s_hat, SigF, SigM = sigma_s_fn(x_opt)
        t_dwls = float(N_tot * np.sum(w_s * ((s_all - s_hat) ** 2)))
        m_par = len(x_opt)
        J_full = np.zeros((2 * m_g, 2 * n_tau_g + m_par))
        J_full[tauF_idx_joint, np.arange(n_tau_g)] = 1.0
        J_full[tauM_idx_joint, n_tau_g + np.arange(n_tau_g)] = 1.0
        eps_j = 1e-6
        for jj in range(m_par):
            dx = np.zeros(m_par); dx[jj] = eps_j
            sp, _, _ = sigma_s_fn(x_opt + dx)
            sm_, _, _ = sigma_s_fn(x_opt - dx)
            J_full[s_idx_joint, 2 * n_tau_g + jj] = (sp - sm_) / (2.0 * eps_j)
        return _finish_wlsmv(t_dwls, J_full, df_mod, SigF, SigM)

    # 1. Configural model
    w_F = w_s[:q_g]
    w_M = w_s[q_g:]

    def single_grp_obj(s_grp, w_grp):
        def fn(th_g):
            LamG = np.zeros((p, k))
            for idx, (ii, fi) in enumerate(loading_pairs):
                LamG[ii, fi] = th_g[idx]
            PhiG = build_Phi(th_g[n_load:])
            SG_c = LamG @ PhiG @ LamG.T
            psiG = 1.0 - np.diag(SG_c)
            SG = SG_c.copy(); np.fill_diagonal(SG, 1.0)
            s_hat_g = SG[pair_rows, pair_cols]
            pen = 1e4 * np.sum(np.maximum(0.02 - psiG, 0.0) ** 2)
            return float(np.sum(w_grp * ((s_grp - s_hat_g) ** 2))) + pen
        return fn

    def unpack_cfg(th):
        LamF = np.zeros((p, k)); LamM = np.zeros((p, k))
        for idx, (ii, fi) in enumerate(loading_pairs):
            LamF[ii, fi] = th[idx]
            LamM[ii, fi] = th[n_load + n_chol + idx]
        PhiF = build_Phi(th[n_load:n_load + n_chol])
        PhiM = build_Phi(th[2 * n_load + n_chol:])
        SF_c = LamF @ PhiF @ LamF.T
        SM_c = LamM @ PhiM @ LamM.T
        psiF = 1.0 - np.diag(SF_c)
        psiM = 1.0 - np.diag(SM_c)
        SF = SF_c.copy(); np.fill_diagonal(SF, 1.0)
        SM = SM_c.copy(); np.fill_diagonal(SM, 1.0)
        return np.concatenate([SF[pair_rows, pair_cols], SM[pair_rows, pair_cols]]), SF, SM, psiF, psiM

    x0_g = np.concatenate([np.full(n_load, 0.7), np.full(n_chol, 0.25)])
    b_g = [(-0.98, 0.98)] * n_load + [(-3.0, 3.0)] * n_chol
    resF = optimize.minimize(single_grp_obj(s_F, w_F), x0_g, method='L-BFGS-B', bounds=b_g, options={'maxiter': 600, 'ftol': 1e-9, 'gtol': 1e-6})
    resM = optimize.minimize(single_grp_obj(s_M, w_M), x0_g, method='L-BFGS-B', bounds=b_g, options={'maxiter': 600, 'ftol': 1e-9, 'gtol': 1e-6})
    x_cfg = np.concatenate([resF.x, resM.x])
    df_cfg = 2 * q_g - len(x_cfg)
    fit_cfg = eval_free_tau_wlsmv(lambda th: unpack_cfg(th)[:3], x_cfg, df_cfg)
    fit_cfg['converged'] = bool(resF.success and resM.success)

    # 2. Metric invariance: equal Lam, free Male factor SDs, free thresholds
    def unpack_met(th):
        Lam = np.zeros((p, k))
        for idx, (ii, fi) in enumerate(loading_pairs):
            Lam[ii, fi] = th[idx]
        PhiF = build_Phi(th[n_load:n_load + n_chol])
        sdM = np.exp(np.clip(th[n_load + n_chol:n_load + n_chol + k], -1.0, 1.0))
        PhiM = build_Phi(th[n_load + n_chol + k:])
        LamM = Lam * sdM[None, :]
        SF_c = Lam @ PhiF @ Lam.T
        SM_c = LamM @ PhiM @ LamM.T
        psiF = 1.0 - np.diag(SF_c)
        psiM = 1.0 - np.diag(SM_c)
        SF = SF_c.copy(); np.fill_diagonal(SF, 1.0)
        SM = SM_c.copy(); np.fill_diagonal(SM, 1.0)
        return np.concatenate([SF[pair_rows, pair_cols], SM[pair_rows, pair_cols]]), SF, SM, psiF, psiM

    def obj_met(th):
        s_hat, _, _, psiF, psiM = unpack_met(th)
        pen = 1e4 * (np.sum(np.maximum(0.02 - psiF, 0.0) ** 2) + np.sum(np.maximum(0.02 - psiM, 0.0) ** 2))
        return float(np.sum(w_s * ((s_all - s_hat) ** 2))) + pen

    x0_met = np.concatenate([resF.x[:n_load], resF.x[n_load:], np.zeros(k), resM.x[n_load:]])
    b_met = [(-0.98, 0.98)] * n_load + [(-3.0, 3.0)] * n_chol + [(-1.0, 1.0)] * k + [(-3.0, 3.0)] * n_chol
    res_met = optimize.minimize(obj_met, x0_met, method='L-BFGS-B', bounds=b_met, options={'maxiter': 600, 'ftol': 1e-9, 'gtol': 1e-6})
    df_met = 2 * q_g - len(x0_met)
    fit_met = eval_free_tau_wlsmv(lambda th: unpack_met(th)[:3], res_met.x, df_met)
    fit_met['converged'] = bool(res_met.success)

    # 3. Scalar invariance (Wu & Estabrook, 2016 delta parameterization): equal thresholds + loadings
    # Female fixed alpha_F = 0, delta_F = 1; Male free alpha_M (k), sd_M (k), delta_M (p)
    i_t_end = n_tau_g
    i_l_end = i_t_end + n_load
    i_cf_end = i_l_end + n_chol
    i_sd_end = i_cf_end + k
    i_dm_end = i_sd_end + p
    i_am_end = i_dm_end + k

    def unpack_sca(th):
        tau_sh = th[:i_t_end].reshape(p, 2)
        Lam = np.zeros((p, k))
        for idx, (ii, fi) in enumerate(loading_pairs):
            Lam[ii, fi] = th[i_t_end + idx]
        PhiF = build_Phi(th[i_l_end:i_cf_end])
        sdM = np.exp(np.clip(th[i_cf_end:i_sd_end], -1.0, 1.0))
        deltaM = np.exp(np.clip(th[i_sd_end:i_dm_end], -1.0, 1.0))
        alphaM = th[i_dm_end:i_am_end]
        PhiM = build_Phi(th[i_am_end:])

        SF_c = Lam @ PhiF @ Lam.T
        psiF = 1.0 - np.diag(SF_c)
        SF = SF_c.copy(); np.fill_diagonal(SF, 1.0)

        LamM_std = (deltaM[:, None] * Lam) * sdM[None, :]
        SM_c = LamM_std @ PhiM @ LamM_std.T
        psiM = 1.0 - np.diag(SM_c)
        SM = SM_c.copy(); np.fill_diagonal(SM, 1.0)

        tauF_hat = tau_sh.ravel()
        shift_M = (Lam @ alphaM)[:, None]
        tauM_hat = (deltaM[:, None] * (tau_sh - shift_M)).ravel()
        m_hat = np.concatenate([tauF_hat, SF[pair_rows, pair_cols], tauM_hat, SM[pair_rows, pair_cols]])
        return m_hat, SF, SM, psiF, psiM, alphaM

    def obj_sca(th):
        m_hat, _, _, psiF, psiM, _ = unpack_sca(th)
        pen = 1e4 * (np.sum(np.maximum(0.02 - psiF, 0.0) ** 2) + np.sum(np.maximum(0.02 - psiM, 0.0) ** 2))
        return float(np.sum(w_joint * ((m_all - m_hat) ** 2))) + pen

    x0_sca = np.concatenate([
        0.5 * (tauF_obs + tauM_obs).ravel(),
        res_met.x[:n_load],
        res_met.x[n_load:n_load + n_chol],
        res_met.x[n_load + n_chol:n_load + n_chol + k],
        np.zeros(p),
        np.zeros(k),
        res_met.x[n_load + n_chol + k:],
    ])
    b_sca = (
        [(-3.5, 3.5)] * n_tau_g +
        [(-0.98, 0.98)] * n_load +
        [(-3.0, 3.0)] * n_chol +
        [(-1.0, 1.0)] * k +
        [(-1.0, 1.0)] * p +
        [(-2.5, 2.5)] * k +
        [(-3.0, 3.0)] * n_chol
    )
    res_sca = optimize.minimize(obj_sca, x0_sca, method='L-BFGS-B', bounds=b_sca, options={'maxiter': 800, 'ftol': 1e-9, 'gtol': 1e-6})
    m_hat_sca, SigF_s, SigM_s, _, _, alphaM_hat = unpack_sca(res_sca.x)
    t_dwls_sca = float(N_tot * np.sum(w_joint * ((m_all - m_hat_sca) ** 2)))
    m_p_sca = len(res_sca.x)
    J_sca = np.zeros((2 * m_g, m_p_sca))
    eps_j = 1e-6
    for jj in range(m_p_sca):
        dx = np.zeros(m_p_sca); dx[jj] = eps_j
        mp, _, _, _, _, _ = unpack_sca(res_sca.x + dx)
        mm, _, _, _, _, _ = unpack_sca(res_sca.x - dx)
        J_sca[:, jj] = (mp - mm) / (2.0 * eps_j)
    df_sca = 2 * m_g - m_p_sca
    fit_sca = _finish_wlsmv(t_dwls_sca, J_sca, df_sca, SigF_s, SigM_s)
    fit_sca['converged'] = bool(res_sca.success)
    fit_sca['alpha_male_std'] = {fn: float(alphaM_hat[fi]) for fi, fn in enumerate(factor_names)}

    dtau = np.abs(tauM_obs - tauF_obs)
    return {
        'n_female': int(nF), 'n_male': int(nM),
        'configural': fit_cfg, 'metric': fit_met, 'scalar': fit_sca,
        'delta_cfi': float(fit_met['cfi'] - fit_cfg['cfi']),
        'delta_rmsea': float(fit_met['rmsea'] - fit_cfg['rmsea']),
        'delta_srmr': float(fit_met['srmr'] - fit_cfg['srmr']),
        'delta_df': int(df_met - df_cfg),
        'delta_cfi_scalar': float(fit_sca['cfi'] - fit_met['cfi']),
        'delta_rmsea_scalar': float(fit_sca['rmsea'] - fit_met['rmsea']),
        'delta_srmr_scalar': float(fit_sca['srmr'] - fit_met['srmr']),
        'delta_df_scalar': int(df_sca - df_met),
        'max_abs_dtau': float(np.max(dtau)), 'mean_abs_dtau': float(np.mean(dtau)),
    }


def cronbach_alpha(df_sub):
    k = df_sub.shape[1]
    item_vars = df_sub.var(axis=0, ddof=1).sum()
    total_var = df_sub.sum(axis=1).var(ddof=1)
    return float((k / (k - 1)) * (1.0 - item_vars / total_var))


def compute_htmt(R_mat, factor_spec, all_items):
    pos = {it: idx for idx, it in enumerate(all_items)}
    fnames = list(factor_spec.keys())
    within_means = {}
    for fn in fnames:
        idxs = [pos[it] for it in factor_spec[fn]]
        vals = [abs(R_mat[idxs[a], idxs[b]]) for a in range(len(idxs)) for b in range(a + 1, len(idxs))]
        within_means[fn] = float(np.mean(vals))
    htmt = np.ones((len(fnames), len(fnames)))
    max_htmt = 0.0
    for i, f1 in enumerate(fnames):
        for j in range(i + 1, len(fnames)):
            f2 = fnames[j]
            idx1 = [pos[it] for it in factor_spec[f1]]
            idx2 = [pos[it] for it in factor_spec[f2]]
            het = [abs(R_mat[a, b]) for a in idx1 for b in idx2]
            val = float(np.mean(het)) / math.sqrt(within_means[f1] * within_means[f2])
            htmt[i, j] = htmt[j, i] = val
            max_htmt = max(max_htmt, val)
    return htmt, max_htmt


def psychometric_validation(df, log, summary):
    ts0 = time.time()
    log.append("\n=== 4. SPLIT-SAMPLE PSYCHOMETRIC VALIDATION (POLYCHORIC EFA + WLSMV CFA + BIFACTOR + INVARIANCE) ===")
    s_cols = [f'S{i}' for i in range(1, 22)]

    log.append("--- Item-Level Descriptives (1=No, 2=Undecided, 3=Yes) ---")
    item_desc = {}
    for sc in s_cols:
        col = df[sc].dropna()
        n_v = len(col)
        pct_yes = 100.0 * (col == 3.0).mean()
        pct_und = 100.0 * (col == 2.0).mean()
        pct_no = 100.0 * (col == 1.0).mean()
        m_v, sd_v = float(col.mean()), float(col.std(ddof=1))
        item_desc[sc] = {'n': n_v, 'pct_yes': pct_yes, 'pct_und': pct_und, 'pct_no': pct_no, 'mean': m_v, 'sd': sd_v}
        log.append(f"  {sc:3s} (n={n_v}): Yes={pct_yes:5.1f}%, Und={pct_und:5.1f}%, No={pct_no:5.1f}% | M={m_v:.2f}, SD={sd_v:.2f}")
    summary['item_desc'] = item_desc

    df_s = df[s_cols].dropna().copy()
    df_efa = df_s.sample(frac=0.5, random_state=SEED)
    df_cfa = df_s.drop(df_efa.index)
    log.append(f"\nComplete S1-S21 cases: N = {len(df_s)} (EFA half n = {len(df_efa)}, CFA half n = {len(df_cfa)})")

    # Polychoric EFA + Polychoric Parallel Analysis on EFA half (n = 299)
    X_efa = df_efa.values
    R_poly_efa, taus_efa, min_eig_efa = compute_polychoric_matrix_only(X_efa)
    R_poly_efa_pd = R_poly_efa.copy()
    if min_eig_efa < 1e-4:
        ev, evec = np.linalg.eigh(R_poly_efa_pd)
        R_pd = (evec * np.maximum(ev, 1e-4)) @ evec.T
        di = 1.0 / np.sqrt(np.diag(R_pd))
        R_poly_efa_pd = R_pd * np.outer(di, di); np.fill_diagonal(R_poly_efa_pd, 1.0)

    kmo_poly, chi2_poly_b, dof_poly_b, p_poly_b = kmo_bartlett_from_R(R_poly_efa_pd, len(df_efa))
    log.append(f"Polychoric EFA half sampling adequacy: KMO = {kmo_poly:.3f}, Bartlett chi2({dof_poly_b}) = {chi2_poly_b:.1f}, p = {p_poly_b:.4g}, min_eig_raw={min_eig_efa:.5f}")

    ev_obs, ev_mean, ev_95 = polychoric_parallel_analysis(R_poly_efa, taus_efa, len(df_efa), n_iter=100, seed=SEED)
    log.append("Polychoric Eigenvalues & Polychoric Parallel Analysis (first 7 components, n_iter=100):")
    for k in range(7):
        log.append(f"  Component {k+1}: Observed_poly={ev_obs[k]:.3f}, PA_Mean={ev_mean[k]:.3f}, PA_95th={ev_95[k]:.3f}")
    pct_var_c1 = float(100.0 * ev_obs[0] / 21.0)
    log.append(f"  First polychoric eigenvalue explains {pct_var_c1:.1f}% of variance (9.74/21 on Pearson vs {ev_obs[0]:.2f}/21 on polychoric).")

    summary['efa_poly'] = {
        'n': len(df_efa), 'kmo': kmo_poly, 'bartlett_chi2': chi2_poly_b, 'bartlett_df': dof_poly_b,
        'evals_obs': [float(x) for x in ev_obs[:7]], 'pa_95': [float(x) for x in ev_95[:7]],
        'pct_var_c1': pct_var_c1, 'solutions': {},
    }

    spec_4f_poly = {f'F{j+1}': [] for j in range(4)}
    for nf in [2, 4, 5]:
        Pat, Phi, h2, recon_err = paf_promax_from_R(R_poly_efa_pd, nf)
        log.append(f"\n--- Polychoric EFA Half (n={len(df_efa)}): PAF with Promax (kappa=4) on R_poly, {nf}-Factor Solution (max recon err={recon_err:.4f}) ---")
        log.append("  Item | " + " | ".join(f"F{j+1:d}" for j in range(nf)) + " | h2")
        for i in range(21):
            log.append(f"  S{i+1:2d}  | " + " | ".join(f"{Pat[i, j]:6.3f}" for j in range(nf)) + f" | {h2[i]:.3f}")
        log.append("  Factor Correlation Matrix (Phi):")
        for r in range(nf):
            log.append("    " + "  ".join(f"{Phi[r, c]:6.3f}" for c in range(nf)))
        summary['efa_poly']['solutions'][str(nf)] = {
            'pattern': {f'S{i+1}': [float(x) for x in Pat[i]] for i in range(21)},
            'h2': {f'S{i+1}': float(h2[i]) for i in range(21)},
            'phi': [[float(x) for x in row] for row in Phi],
        }
        if nf == 4:
            for i in range(21):
                best_f = int(np.argmax(np.abs(Pat[i])))
                spec_4f_poly[f'F{best_f+1}'].append(f'S{i+1}')
    spec_4f_poly = {k: v for k, v in spec_4f_poly.items() if len(v) >= 2}
    log.append(f"\n  Model B (4-Factor Polychoric-EFA-Derived Structure): {spec_4f_poly}")
    print(f"  [+{time.time()-ts0:.1f}s] Polychoric EFA + PA done", flush=True)

    # Primary CFA on Holdout Half (n = 299): Analytical Polychoric DWLS/WLSMV
    X_cfa = df_cfa.values
    log.append(f"\n--- Primary CFA Half (n={len(df_cfa)}): Analytical Influence-Function Polychoric DWLS / WLSMV ---")
    poly_info = compute_polychoric_analytical_gamma(X_cfa, n_cats=3)
    log.append(
        f"  Analytical Polychoric & Gamma Diagnostics: min_eig_R={poly_info['min_eig_raw']:.5f}, pd_adjusted={poly_info['pd_adjusted']}, "
        f"Gamma_rank={poly_info['gamma_rank']}/210, zero_cell_pairs={poly_info['zero_cell_pairs']}/210, "
        f"cells<5={poly_info['pct_cells_lt5']:.1f}%, min_cell={poly_info['min_cell']}"
    )

    spec_1f = {'General': [f'S{i}' for i in range(1, 22)]}
    spec_bifactor = {'General': [f'S{i}' for i in range(1, 22)]}
    for fn, its in SPEC_5F.items():
        spec_bifactor[fn] = its

    models_cfa = [
        ('Model A (5-Factor Theoretical)', SPEC_5F, False),
        ('Model A-18 (5-Factor Excl. S3, S4, S8)', SPEC_5F_18, False),
        ('Model B (4-Factor Polychoric-EFA)', spec_4f_poly, False),
        ('Model C (1-Factor Unidimensional)', spec_1f, False),
        ('Model D (Bifactor: General + 5 Specific)', spec_bifactor, True),
    ]

    summary['cfa_dwls'] = {
        'diagnostics': {k: poly_info[k] for k in ('min_eig_raw', 'pd_adjusted', 'gamma_rank', 'zero_cell_pairs', 'pct_cells_lt5', 'min_cell')},
        'model_b_spec': spec_4f_poly,
        'models': {},
    }
    xopt_a = None
    xopt_18 = None
    for mname, sp, is_bf in models_cfa:
        dw = fit_polychoric_dwls_cfa(poly_info, sp, s_cols, bifactor=is_bf)
        if mname.startswith('Model A ('):
            xopt_a = dw['x_opt']
        elif mname.startswith('Model A-18'):
            xopt_18 = dw['x_opt']
        log.append(f"\n  {mname} [Analytical WLSMV]: converged={dw['converged']}, min_psi={dw['min_psi']:.4f}")
        log.append(
            f"    T_DWLS={dw['t_dwls']:.2f}, chi2_WLSMV({dw['df']})={dw['chi2_wlsmv']:.2f} (p={dw['p_val']:.4g}), "
            f"CFI={dw['cfi']:.3f}, TLI={dw['tli']:.3f}, SRMR_poly={dw['srmr']:.3f}, RMSEA={dw['rmsea']:.3f} (95% CI [{dw['rmsea_95'][0]:.3f}, {dw['rmsea_95'][1]:.3f}])"
        )
        load_dict = {}
        for idx, (ii, fi) in enumerate(dw['loading_pairs']):
            it = dw['used_items'][ii]
            fn = dw['factor_names'][fi]
            load_dict[f"{fn}:{it}"] = float(dw['Lam'][ii, fi])
        if is_bf:
            bf = dw['bifactor']
            log.append(f"    Bifactor Indices (Rodriguez et al., 2016): omega_total={bf['omega_total']:.3f}, omega_H={bf['omega_h']:.3f}, ECV={bf['ecv']:.3f}, PUC={bf['puc']:.3f}")
            for fn, whs in bf['omega_hs'].items():
                log.append(f"      omega_HS ({fn}): {whs:.3f}")
        elif mname.startswith('Model A ('):
            log.append("    Model A Subscale Reliability (alpha / ordinal omega / Green-Yang categorical omega_cat):")
            cat_omegas = {}
            full_pos = {it: idx for idx, it in enumerate(s_cols)}
            for fi, fn in enumerate(dw['factor_names']):
                its = sp[fn]
                its_pos = [dw['used_items'].index(it) for it in its]
                tau_sub = poly_info['taus'][[full_pos[it] for it in its], :]
                om_cat = categorical_omega_gy(dw['Lam'][its_pos, fi], tau_sub)
                cat_omegas[fn] = om_cat
                al_full = cronbach_alpha(df_s[its])
                log.append(f"      {fn:15s}: alpha={al_full:.3f}, omega_ord={dw['omegas'][fn]:.3f}, omega_cat={om_cat:.3f}")
            dw['cat_omegas'] = cat_omegas

        summary['cfa_dwls']['models'][mname] = {
            'n': dw['n'], 't_dwls': dw['t_dwls'], 'chi2': dw['chi2_wlsmv'], 'df': dw['df'], 'chi2_df': dw['chi2_df'],
            'cfi': dw['cfi'], 'tli': dw['tli'], 'srmr': dw['srmr'], 'rmsea': dw['rmsea'],
            'rmsea_90': list(dw['rmsea_90']), 'rmsea_95': list(dw['rmsea_95']),
            'omegas': dw['omegas'], 'cat_omegas': dw.get('cat_omegas'),
            'bifactor': dw.get('bifactor'), 'loadings': load_dict,
            'phi': [[float(x) for x in row] for row in dw['Phi']],
            'factor_names': dw['factor_names'], 'converged': dw['converged'], 'min_psi': dw['min_psi'],
        }

    # HTMT Discriminant Validity & Latent Phi (Model A WLSMV)
    htmt_mat, max_htmt = compute_htmt(poly_info['R_poly'], SPEC_5F, s_cols)
    log.append(f"\n  HTMT Discriminant Validity Matrix (CFA Half R_poly, max HTMT = {max_htmt:.3f}):")
    f_short = list(SPEC_5F.keys())
    for r in range(5):
        log.append(f"    {f_short[r]:14s}: " + "  ".join(f"{htmt_mat[r, c]:.3f}" for c in range(5)))
    phi_dw_a = summary['cfa_dwls']['models']['Model A (5-Factor Theoretical)']['phi']
    log.append("  Model A WLSMV Latent Factor Correlations (Phi):")
    for r in range(5):
        log.append(f"    {f_short[r]:14s}: " + "  ".join(f"{phi_dw_a[r][c]:.3f}" for c in range(5)))
    summary['htmt'] = {'matrix': [[float(x) for x in row] for row in htmt_mat], 'max': max_htmt, 'factors': f_short}

    # Convergent / Criterion Validity (Spearman rho)
    log.append("\n  Criterion Validity (Spearman rho of 5 Subscales with Gaming, Internet, GPA):")
    crit_corr = {}
    for fn in SPEC_5F:
        crit_corr[fn] = {}
        for dv in ['daily_gaming_ord', 'daily_internet_ord', 'gpa_ord']:
            subc = df[[f'sub_{fn}', dv]].dropna()
            rho_s, p_s = stats.spearmanr(subc[f'sub_{fn}'], subc[dv])
            crit_corr[fn][dv] = {'rho': float(rho_s), 'p': float(p_s), 'n': int(len(subc))}
        log.append(
            f"    {fn:14s}: gaming r={crit_corr[fn]['daily_gaming_ord']['rho']:.3f} (p={crit_corr[fn]['daily_gaming_ord']['p']:.4g}), "
            f"internet r={crit_corr[fn]['daily_internet_ord']['rho']:.3f} (p={crit_corr[fn]['daily_internet_ord']['p']:.4g}), "
            f"gpa r={crit_corr[fn]['gpa_ord']['rho']:.3f} (p={crit_corr[fn]['gpa_ord']['p']:.4g})"
        )
    summary['criterion_validity'] = crit_corr

    # ML Sensitivity CFA (with AIC/BIC)
    print(f"  [+{time.time()-ts0:.1f}s] Primary WLSMV CFA + Bifactor + HTMT done", flush=True)
    log.append(f"\n--- Secondary ML Sensitivity CFA (Holdout n={len(df_cfa)}) with AIC & BIC ---")
    summary['cfa_ml'] = {}
    for mname, sp, is_bf in models_cfa:
        ml = fit_ml_cfa(X_cfa, sp, all_items_order=s_cols, bifactor=is_bf)
        log.append(
            f"  {mname} [ML]: chi2({ml['df']})={ml['chi2']:.2f}, CFI={ml['cfi']:.3f}, TLI={ml['tli']:.3f}, "
            f"SRMR={ml['srmr']:.3f}, RMSEA={ml['rmsea']:.3f}, AIC={ml['aic']:.1f}, BIC={ml['bic']:.1f}"
        )
        summary['cfa_ml'][mname] = {
            'chi2': ml['chi2'], 'df': ml['df'], 'chi2_df': ml['chi2_df'],
            'cfi': ml['cfi'], 'tli': ml['tli'], 'srmr': ml['srmr'], 'rmsea': ml['rmsea'],
            'rmsea_95': list(ml['rmsea_95']), 'aic': ml['aic'], 'bic': ml['bic'],
            'omegas': ml['omegas'], 'converged': ml['converged'],
        }

    # Psychometric Sensitivity Suite
    print(f"  [+{time.time()-ts0:.1f}s] ML sensitivity CFA done", flush=True)
    log.append("\n--- Psychometric Sensitivity Suite ---")
    # (a) Full Sample (N = 598) & Active Gamer Complete Scale
    poly_full = compute_polychoric_analytical_gamma(df_s.values, n_cats=3)
    dw_full_a = fit_polychoric_dwls_cfa(poly_full, SPEC_5F, s_cols, n_starts=1, init_theta=xopt_a)
    dw_full_18 = fit_polychoric_dwls_cfa(poly_full, SPEC_5F_18, s_cols, n_starts=1, init_theta=xopt_18)
    df_s_ag = df.loc[(df['active_gamer'] == 1) & (df['scale_complete'] == 1), s_cols]
    poly_ag = compute_polychoric_analytical_gamma(df_s_ag.values, n_cats=3)
    dw_ag_a = fit_polychoric_dwls_cfa(poly_ag, SPEC_5F, s_cols, n_starts=1, init_theta=xopt_a)
    log.append(f"  Full-sample (N={len(df_s)}) WLSMV Model A: CFI={dw_full_a['cfi']:.3f}, TLI={dw_full_a['tli']:.3f}, RMSEA={dw_full_a['rmsea']:.3f}, SRMR={dw_full_a['srmr']:.3f}")
    log.append(f"  Full-sample (N={len(df_s)}) WLSMV Model A-18: CFI={dw_full_18['cfi']:.3f}, TLI={dw_full_18['tli']:.3f}, RMSEA={dw_full_18['rmsea']:.3f}, SRMR={dw_full_18['srmr']:.3f}")
    log.append(f"  Active-gamer (N={len(df_s_ag)}) WLSMV Model A: CFI={dw_ag_a['cfi']:.3f}, TLI={dw_ag_a['tli']:.3f}, RMSEA={dw_ag_a['rmsea']:.3f}, SRMR={dw_ag_a['srmr']:.3f}")

    # (b) 10-Repeat Random Split Stability
    splits_a, splits_18 = [], []
    for sd in range(2026, 2036):
        tr = df_s.sample(frac=0.5, random_state=sd)
        ho = df_s.drop(tr.index)
        p_ho = compute_polychoric_analytical_gamma(ho.values, n_cats=3)
        fa = fit_polychoric_dwls_cfa(p_ho, SPEC_5F, s_cols, n_starts=1, init_theta=xopt_a)
        f18 = fit_polychoric_dwls_cfa(p_ho, SPEC_5F_18, s_cols, n_starts=1, init_theta=xopt_18)
        splits_a.append({'cfi': fa['cfi'], 'rmsea': fa['rmsea'], 'srmr': fa['srmr']})
        splits_18.append({'cfi': f18['cfi'], 'rmsea': f18['rmsea'], 'srmr': f18['srmr']})
    log.append(
        f"  10-Repeat Holdout WLSMV Stability (seeds 2026-2035): "
        f"Model A CFI=[{min(x['cfi'] for x in splits_a):.3f}, {max(x['cfi'] for x in splits_a):.3f}] (med={np.median([x['cfi'] for x in splits_a]):.3f}), "
        f"RMSEA=[{min(x['rmsea'] for x in splits_a):.3f}, {max(x['rmsea'] for x in splits_a):.3f}] | "
        f"Model A-18 CFI=[{min(x['cfi'] for x in splits_18):.3f}, {max(x['cfi'] for x in splits_18):.3f}]"
    )

    # (c) Binary Tetrachoric CFA (Yes vs Undecided/No) on CFA half
    X_bin_cfa = np.where(X_cfa == 3, 2, 1)  # Yes->2, Undecided/No->1
    poly_tet = compute_polychoric_analytical_gamma(X_bin_cfa, n_cats=2)
    dw_tet_a = fit_polychoric_dwls_cfa(poly_tet, SPEC_5F, s_cols, n_starts=1, init_theta=xopt_a)
    dw_tet_18 = fit_polychoric_dwls_cfa(poly_tet, SPEC_5F_18, s_cols, n_starts=1, init_theta=xopt_18)
    log.append(
        f"  Binary Tetrachoric Sensitivity (Yes vs Undecided/No, n={len(df_cfa)}): "
        f"Model A WLSMV CFI={dw_tet_a['cfi']:.3f}, RMSEA={dw_tet_a['rmsea']:.3f}, SRMR={dw_tet_a['srmr']:.3f} | "
        f"Model A-18 CFI={dw_tet_18['cfi']:.3f}, RMSEA={dw_tet_18['rmsea']:.3f}"
    )

    # Store Model A-18 loadings in summary & full-sample Bifactor factor scores (fs_General, fs_Emotional)
    load_a18 = {}
    for idx, (ii, fi) in enumerate(dw_full_18['loading_pairs']):
        load_a18[f"{dw_full_18['factor_names'][fi]}:{dw_full_18['used_items'][ii]}"] = float(dw_full_18['Lam'][ii, fi])
    # Wait: store holdout Model A-18 loadings from holdout run? Actually dw_18_hold wasn't saved above; grab from fit on poly_info:
    dw_hold_18 = fit_polychoric_dwls_cfa(poly_info, SPEC_5F_18, s_cols, n_starts=1, init_theta=xopt_18)
    load_hold_18 = {f"{dw_hold_18['factor_names'][fi]}:{dw_hold_18['used_items'][ii]}": float(dw_hold_18['Lam'][ii, fi]) for idx, (ii, fi) in enumerate(dw_hold_18['loading_pairs'])}
    summary['cfa_dwls']['models']['Model A-18 (5-Factor Excl. S3, S4, S8)']['loadings'] = load_hold_18

    dw_full_bf = fit_polychoric_dwls_cfa(poly_full, spec_bifactor, s_cols, bifactor=True, n_starts=1)
    Z_s = (df_s.values - df_s.values.mean(axis=0)) / df_s.values.std(axis=0, ddof=0)
    W_fs = np.linalg.solve(poly_full['R_poly'], dw_full_bf['Lam'])
    FS = Z_s @ W_fs
    FS = (FS - FS.mean(axis=0)) / np.maximum(FS.std(axis=0, ddof=0), 1e-12)
    df['fs_General'] = np.nan
    df['fs_Emotional'] = np.nan
    df.loc[df_s.index, 'fs_General'] = FS[:, 0]
    df.loc[df_s.index, 'fs_Emotional'] = FS[:, 1]
    df.to_csv(CSV_OUT, index=False, na_rep='NA')

    # (d) Ordered-Categorical Multi-Group Sex Invariance: Configural -> Metric -> Scalar (N = 598)
    print(f"  [+{time.time()-ts0:.1f}s] Full/active/splits/tetrachoric done; starting 3-step sex invariance", flush=True)
    df_s_sex = df.loc[df['scale_complete'] == 1, ['sex_male'] + s_cols].dropna()
    poly_F = compute_polychoric_analytical_gamma(df_s_sex.loc[df_s_sex['sex_male'] == 0, s_cols].values, n_cats=3)
    poly_M = compute_polychoric_analytical_gamma(df_s_sex.loc[df_s_sex['sex_male'] == 1, s_cols].values, n_cats=3)
    inv_a = fit_multigroup_sex_wlsmv(poly_F, poly_M, SPEC_5F, s_cols)
    inv_18 = fit_multigroup_sex_wlsmv(poly_F, poly_M, SPEC_5F_18, s_cols)
    log.append(
        f"  Multi-Group Sex Invariance [Model A, F={inv_a['n_female']}, M={inv_a['n_male']}]:\n"
        f"    Configural chi2({inv_a['configural']['df']})={inv_a['configural']['chi2']:.2f}, CFI={inv_a['configural']['cfi']:.3f}, TLI={inv_a['configural']['tli']:.3f}, RMSEA={inv_a['configural']['rmsea']:.3f}, SRMR={inv_a['configural']['srmr']:.3f}\n"
        f"    Metric     chi2({inv_a['metric']['df']})={inv_a['metric']['chi2']:.2f}, CFI={inv_a['metric']['cfi']:.3f}, TLI={inv_a['metric']['tli']:.3f}, RMSEA={inv_a['metric']['rmsea']:.3f}, SRMR={inv_a['metric']['srmr']:.3f} (dCFI={inv_a['delta_cfi']:+.4f}, dRMSEA={inv_a['delta_rmsea']:+.4f})\n"
        f"    Scalar     chi2({inv_a['scalar']['df']})={inv_a['scalar']['chi2']:.2f}, CFI={inv_a['scalar']['cfi']:.3f}, TLI={inv_a['scalar']['tli']:.3f}, RMSEA={inv_a['scalar']['rmsea']:.3f}, SRMR={inv_a['scalar']['srmr']:.3f} (dCFI={inv_a['delta_cfi_scalar']:+.4f}, dRMSEA={inv_a['delta_rmsea_scalar']:+.4f}, max|dtau|={inv_a['max_abs_dtau']:.3f})\n"
        f"    Latent Male-Female Mean Diffs (alpha_M, SD units): {inv_a['scalar']['alpha_male_std']}"
    )
    log.append(
        f"  Multi-Group Sex Invariance [Model A-18]:\n"
        f"    Configural CFI={inv_18['configural']['cfi']:.3f}, RMSEA={inv_18['configural']['rmsea']:.3f} -> "
        f"Metric CFI={inv_18['metric']['cfi']:.3f}, RMSEA={inv_18['metric']['rmsea']:.3f} -> "
        f"Scalar CFI={inv_18['scalar']['cfi']:.3f}, RMSEA={inv_18['scalar']['rmsea']:.3f} (dCFI={inv_18['delta_cfi_scalar']:+.4f})"
    )

    full_alpha = cronbach_alpha(df_s)
    summary['full_scale_alpha'] = float(full_alpha)
    summary['n_scale_complete'] = int(len(df_s))
    summary['cfa_sensitivity'] = {
        'full_a': {'n': dw_full_a['n'], 'cfi': dw_full_a['cfi'], 'tli': dw_full_a['tli'], 'rmsea': dw_full_a['rmsea'], 'srmr': dw_full_a['srmr']},
        'full_18': {'n': dw_full_18['n'], 'cfi': dw_full_18['cfi'], 'tli': dw_full_18['tli'], 'rmsea': dw_full_18['rmsea'], 'srmr': dw_full_18['srmr']},
        'active_a': {'n': dw_ag_a['n'], 'cfi': dw_ag_a['cfi'], 'tli': dw_ag_a['tli'], 'rmsea': dw_ag_a['rmsea'], 'srmr': dw_ag_a['srmr']},
        'splits_10_a': {'cfi_min': min(x['cfi'] for x in splits_a), 'cfi_med': float(np.median([x['cfi'] for x in splits_a])), 'cfi_max': max(x['cfi'] for x in splits_a), 'rmsea_med': float(np.median([x['rmsea'] for x in splits_a]))},
        'splits_10_18': {'cfi_min': min(x['cfi'] for x in splits_18), 'cfi_med': float(np.median([x['cfi'] for x in splits_18])), 'cfi_max': max(x['cfi'] for x in splits_18)},
        'tetrachoric_a': {'cfi': dw_tet_a['cfi'], 'tli': dw_tet_a['tli'], 'rmsea': dw_tet_a['rmsea'], 'srmr': dw_tet_a['srmr']},
        'tetrachoric_18': {'cfi': dw_tet_18['cfi'], 'tli': dw_tet_18['tli'], 'rmsea': dw_tet_18['rmsea'], 'srmr': dw_tet_18['srmr']},
        'sex_invariance_a': inv_a, 'sex_invariance_18': inv_18,
    }


# ---------------- FIRTH LOGISTIC, AUC, CALIBRATION, MICE, OLS ----------------

def fit_firth_logit(X, y):
    """
    Firth (1993) bias-reduced penalized maximum likelihood logistic regression
    maximizing l*(beta) = l(beta) + 0.5 * log(det(X^T W X)) with profile penalized LR CIs and p-values.
    """
    n, k = X.shape

    def pen_ll(beta):
        eta = np.clip(X @ beta, -25.0, 25.0)
        p = 1.0 / (1.0 + np.exp(-eta))
        p = np.clip(p, 1e-12, 1.0 - 1e-12)
        ll = float(np.sum(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))
        w = p * (1.0 - p)
        info = (X * w[:, None]).T @ X
        sign, logdet = np.linalg.slogdet(info)
        if sign <= 0:
            return -1e12
        return ll + 0.5 * float(logdet)

    def fit_free(X_sub, init=None):
        x0 = np.zeros(X_sub.shape[1]) if init is None else init
        res = optimize.minimize(
            lambda b: -pen_ll_mat(X_sub, b), x0, method='BFGS', options={'gtol': 1e-7, 'maxiter': 500}
        )
        return res.x, -float(res.fun)

    def pen_ll_mat(Xm, beta):
        eta = np.clip(Xm @ beta, -25.0, 25.0)
        p = np.clip(1.0 / (1.0 + np.exp(-eta)), 1e-12, 1.0 - 1e-12)
        ll = float(np.sum(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))
        w = p * (1.0 - p)
        info = (Xm * w[:, None]).T @ Xm
        sign, logdet = np.linalg.slogdet(info)
        if sign <= 0:
            return -1e12
        return ll + 0.5 * float(logdet)

    beta_hat, ll_full = fit_free(X)
    eta_hat = np.clip(X @ beta_hat, -25.0, 25.0)
    p_hat = np.clip(1.0 / (1.0 + np.exp(-eta_hat)), 1e-12, 1.0 - 1e-12)
    info_hat = (X * (p_hat * (1.0 - p_hat))[:, None]).T @ X
    cov_hat = np.linalg.inv(info_hat)
    se_hat = np.sqrt(np.diag(cov_hat))

    # Likelihood-ratio p-values & profile penalized 95% CIs
    p_lr = np.ones(k)
    ci_low = np.zeros(k)
    ci_high = np.zeros(k)
    crit = 0.5 * stats.chi2.ppf(0.95, 1)  # 1.920729

    for j in range(k):
        keep = [idx for idx in range(k) if idx != j]
        Xj = X[:, keep]

        def prof_ll(bj):
            # Maximize over remaining k-1 parameters holding beta[j] = bj
            # Using penalized likelihood computed WITH FULL X information determinant!
            def neg_obj(b_other):
                b_full = np.empty(k)
                b_full[j] = bj
                b_full[keep] = b_other
                return -pen_ll(b_full)
            r_sub = optimize.minimize(neg_obj, beta_hat[keep], method='BFGS', options={'gtol': 1e-4, 'maxiter': 80})
            return -float(r_sub.fun)

        if j > 0:
            ll_null_j = prof_ll(0.0)
            lr_j = max(0.0, 2.0 * (ll_full - ll_null_j))
            p_lr[j] = float(stats.chi2.sf(lr_j, 1))

        if j > 0:
            step = max(se_hat[j] * 2.5, 0.5)
            # Lower bound
            lo, hi = beta_hat[j] - step * 3.0, beta_hat[j]
            while prof_ll(lo) > ll_full - crit and abs(lo - beta_hat[j]) < 12.0:
                lo -= step
            ci_low[j] = float(optimize.brentq(lambda b: prof_ll(b) - (ll_full - crit), lo, hi, xtol=1e-3)) if prof_ll(lo) < ll_full - crit else float(lo)
            # Upper bound
            lo_u, hi_u = beta_hat[j], beta_hat[j] + step * 3.0
            while prof_ll(hi_u) > ll_full - crit and abs(hi_u - beta_hat[j]) < 12.0:
                hi_u += step
            ci_high[j] = float(optimize.brentq(lambda b: prof_ll(b) - (ll_full - crit), lo_u, hi_u, xtol=1e-3)) if prof_ll(hi_u) < ll_full - crit else float(hi_u)
        else:
            ci_low[0] = float(beta_hat[0] - 1.96 * se_hat[0])
            ci_high[0] = float(beta_hat[0] + 1.96 * se_hat[0])

    # Unpenalized log-likelihood metrics + AUC + Brier + calibration slope
    ll_unpen = float(np.sum(y * np.log(p_hat) + (1.0 - y) * np.log(1.0 - p_hat)))
    p_bar = float(np.mean(y))
    ll_0 = float(len(y) * (p_bar * math.log(p_bar) + (1.0 - p_bar) * math.log(1.0 - p_bar)))
    mcfadden = 1.0 - ll_unpen / ll_0
    cs = 1.0 - math.exp((2.0 / len(y)) * (ll_0 - ll_unpen))
    nagelkerke = cs / (1.0 - math.exp((2.0 / len(y)) * ll_0))

    # ROC-AUC via Mann-Whitney U equivalence + bootstrap 95% CI
    pos_idx = y == 1
    u_auc, _ = stats.mannwhitneyu(p_hat[pos_idx], p_hat[~pos_idx], alternative='two-sided')
    auc = float(u_auc / (np.sum(pos_idx) * np.sum(~pos_idx)))
    rng = np.random.default_rng(SEED)
    aucs_b = []
    for _ in range(1000):
        bi = rng.integers(0, n, size=n)
        yb, pb = y[bi], p_hat[bi]
        if 0 < np.sum(yb == 1) < n:
            ub, _ = stats.mannwhitneyu(pb[yb == 1], pb[yb == 0], alternative='two-sided')
            aucs_b.append(float(ub / (np.sum(yb == 1) * np.sum(yb == 0))))
    auc_ci = [float(np.percentile(aucs_b, 2.5)), float(np.percentile(aucs_b, 97.5))]
    brier = float(np.mean((y - p_hat) ** 2))
    cal_mod = sm.Logit(y, sm.add_constant(np.log(p_hat / (1.0 - p_hat)))).fit(disp=False)

    return {
        'n': int(n), 'events': int(np.sum(y)),
        'beta': beta_hat, 'se': se_hat, 'p_lr': p_lr, 'ci_low': ci_low, 'ci_high': ci_high,
        'll': ll_unpen, 'mcfadden': float(mcfadden), 'nagelkerke': float(nagelkerke),
        'auc': auc, 'auc_ci': auc_ci, 'brier': brier,
        'cal_intercept': float(cal_mod.params[0]), 'cal_slope': float(cal_mod.params[1]),
    }


def mice_impute_and_pool(df, predictors_firth, predictors_ols, sub_cols, log, summary):
    """MICE multiple imputation (m = 20) + Rubin's rules across all N = 626 cases."""
    mi_extra_outcomes = ['neg_conseq_mean', 'neg_conseq_notime', 'sub_F1_Emotional_18']
    all_mi_y = mi_extra_outcomes + sub_cols
    cols_imp = ['high_gaming_3h', 'daily_gaming_ord', 'sex_male', 'gpa_ord', 'income_usd', 'cafe_any',
                'mot_entertainment_top2', 'mot_stress_relief_top2', 'mot_social_top2'] + all_mi_y
    bin_cols = {'high_gaming_3h', 'sex_male', 'cafe_any', 'mot_entertainment_top2', 'mot_stress_relief_top2', 'mot_social_top2'}
    ord_bounds = {'daily_gaming_ord': (1, 4), 'gpa_ord': (1, 4), 'income_usd': (1, 5)}

    work = df[cols_imp].copy()
    miss_mask = work.isna()
    rng = np.random.default_rng(SEED)

    base_fill = work.copy()
    for c in cols_imp:
        if base_fill[c].isna().any():
            base_fill[c] = base_fill[c].fillna(base_fill[c].median())

    m_imps = 20
    firth_betas, firth_vars = [], []
    ols_betas = {sc: [] for sc in all_mi_y}
    ols_vars = {sc: [] for sc in all_mi_y}

    for m_idx in range(m_imps):
        cur = base_fill.copy()
        for _ in range(4):
            for c in cols_imp:
                if not miss_mask[c].any():
                    continue
                other = [oc for oc in cols_imp if oc != c and not (c == 'high_gaming_3h' and oc == 'daily_gaming_ord') and not (c == 'daily_gaming_ord' and oc == 'high_gaming_3h')]
                obs = ~miss_mask[c]
                Xc = sm.add_constant(cur.loc[obs, other].values)
                yc = cur.loc[obs, c].values
                Xm = sm.add_constant(cur.loc[~obs, other].values, has_constant='add')
                if c in bin_cols:
                    try:
                        mod_i = sm.Logit(yc, Xc).fit(disp=False, maxiter=100)
                        pr = np.clip(mod_i.predict(Xm), 1e-4, 1 - 1e-4)
                        cur.loc[~obs, c] = rng.binomial(1, pr).astype(float)
                    except Exception:
                        pass
                else:
                    mod_i = sm.OLS(yc, Xc).fit()
                    pred = mod_i.predict(Xm)
                    draw = pred + rng.normal(0.0, float(np.sqrt(mod_i.mse_resid)), size=len(pred))
                    if c in ord_bounds:
                        lo, hi = ord_bounds[c]
                        draw = np.clip(np.rint(draw), lo, hi)
                    else:
                        draw = np.clip(draw, 1.0, 3.0)
                    cur.loc[~obs, c] = draw
        cur.loc[miss_mask['daily_gaming_ord'], 'high_gaming_3h'] = (cur.loc[miss_mask['daily_gaming_ord'], 'daily_gaming_ord'] >= 2.0).astype(float)

        Xf = sm.add_constant(cur[predictors_firth]).values
        yf = cur['high_gaming_3h'].values
        def npen_ll(beta):
            eta = np.clip(Xf @ beta, -25.0, 25.0)
            p = np.clip(1.0 / (1.0 + np.exp(-eta)), 1e-12, 1.0 - 1e-12)
            ll = float(np.sum(yf * np.log(p) + (1.0 - yf) * np.log(1.0 - p)))
            info = (Xf * (p * (1.0 - p))[:, None]).T @ Xf
            sgn, ld = np.linalg.slogdet(info)
            return -(ll + 0.5 * float(ld)) if sgn > 0 else 1e12
        rf = optimize.minimize(npen_ll, np.zeros(Xf.shape[1]), method='BFGS', options={'gtol': 1e-6})
        pf = np.clip(1.0 / (1.0 + np.exp(-np.clip(Xf @ rf.x, -25, 25))), 1e-12, 1 - 1e-12)
        covf = np.linalg.inv((Xf * (pf * (1.0 - pf))[:, None]).T @ Xf)
        firth_betas.append(rf.x)
        firth_vars.append(np.diag(covf))

        Xo = sm.add_constant(cur[predictors_ols]).values
        for sc in all_mi_y:
            mo = sm.OLS(cur[sc].values, Xo).fit(cov_type='HC3')
            ols_betas[sc].append(mo.params)
            ols_vars[sc].append(mo.bse ** 2)

    def pool_rubin(b_list, v_list, col_names):
        B_mat = np.array(b_list)
        V_mat = np.array(v_list)
        q_bar = np.mean(B_mat, axis=0)
        u_bar = np.mean(V_mat, axis=0)
        b_var = np.var(B_mat, axis=0, ddof=1)
        t_var = u_bar + (1.0 + 1.0 / m_imps) * b_var
        se = np.sqrt(t_var)
        p_vals = 2.0 * stats.norm.sf(np.abs(q_bar / se))
        return {nm: {'b': float(q_bar[i]), 'se': float(se[i]), 'p': float(p_vals[i])} for i, nm in enumerate(col_names)}

    pooled_firth = pool_rubin(firth_betas, firth_vars, ['const'] + predictors_firth)
    for k in predictors_firth:
        b = pooled_firth[k]['b']; se = pooled_firth[k]['se']
        pooled_firth[k]['or'] = float(math.exp(b))
        pooled_firth[k]['ci'] = [float(math.exp(b - 1.96 * se)), float(math.exp(b + 1.96 * se))]
    pooled_ols = {sc: pool_rubin(ols_betas[sc], ols_vars[sc], ['const'] + predictors_ols) for sc in all_mi_y}

    log.append(f"\n--- Multiple Imputation Sensitivity (MICE m = {m_imps}, N = {len(df)}, Rubin's Rules) ---")
    for k in predictors_firth:
        v = pooled_firth[k]
        log.append(f"  MI Firth (>=3h) {k:24s}: OR={v['or']:.2f} [{v['ci'][0]:.2f}, {v['ci'][1]:.2f}], p={v['p']:.4f}")
    for sc in all_mi_y:
        vg = pooled_ols[sc]['daily_gaming_ord']
        log.append(f"  MI OLS {sc:20s} daily_gaming_ord: B={vg['b']:.3f}, SE={vg['se']:.3f}, p={vg['p']:.4f}")
    summary['mice_pooled'] = {'m': m_imps, 'n': int(len(df)), 'firth_3h': pooled_firth, 'ols_subscales': pooled_ols}


def predictive_models(df, log, summary):
    log.append("\n=== 5. PREDICTIVE, ORDINAL, SUBSCALE OLS & IMPUTATION ANALYSES ===")
    summary['regressions'] = {}

    # Parsimonious 6 predictors WITHOUT daily_internet_ord (removes part-whole confounding, boosts EPV ~7.2)
    preds_6 = ['sex_male', 'gpa_ord', 'income_usd', 'cafe_any', 'mot_entertainment_top2', 'mot_stress_relief_top2']
    sub_f = df.dropna(subset=['high_gaming_3h'] + preds_6).copy()
    sub_f_ag = sub_f.loc[sub_f['active_gamer'] == 1].copy()

    # Missing-Data Comparison (analytic completers vs excluded)
    log.append("\n--- Missing-Data Audit (Analytic Completers vs. Excluded Cases) ---")
    comp_mask = df.index.isin(sub_f.index)
    miss_audit = {}
    for col in ['sex_male', 'age_group', 'gpa_ord', 'daily_gaming_ord', 'sub_F3_Academic', 'sub_F4_Control']:
        g1 = df.loc[comp_mask, col].dropna()
        g0 = df.loc[~comp_mask, col].dropna()
        _, p_m = stats.mannwhitneyu(g1, g0, alternative='two-sided') if len(g0) > 0 else (np.nan, np.nan)
        miss_audit[col] = {'n_inc': int(len(g1)), 'm_inc': float(g1.mean()), 'n_exc': int(len(g0)), 'm_exc': float(g0.mean()), 'p': float(p_m)}
        log.append(f"  {col:18s}: Included (n={len(g1)}, M={g1.mean():.2f}) vs Excluded (n={len(g0)}, M={g0.mean():.2f}), p={p_m:.4f}")
    summary['regressions']['missing_audit_logit'] = miss_audit

    # 1. Primary Heavy Gaming (>=3h/day): Firth Penalized Logistic (6 predictors, no daily_internet_ord)
    log.append(f"\n--- Model 1 (Primary): Firth Penalized Logistic Regression (>=3 h/day, No Internet Confounder; N={len(sub_f)}, events={int(sub_f['high_gaming_3h'].sum())}, EPV={sub_f['high_gaming_3h'].sum()/6.0:.2f}) ---")
    X_f6 = sm.add_constant(sub_f[preds_6]).values
    y_f6 = sub_f['high_gaming_3h'].values
    firth_6 = fit_firth_logit(X_f6, y_f6)
    log.append(
        f"  Firth Fit: LL={firth_6['ll']:.2f}, McFadden R2={firth_6['mcfadden']:.3f}, Nagelkerke R2={firth_6['nagelkerke']:.3f}, "
        f"AUC={firth_6['auc']:.3f} (95% CI [{firth_6['auc_ci'][0]:.3f}, {firth_6['auc_ci'][1]:.3f}]), "
        f"Brier={firth_6['brier']:.4f}, CalInt={firth_6['cal_intercept']:.2f}, CalSlope={firth_6['cal_slope']:.2f}"
    )
    firth_terms = {}
    for idx_c, c in enumerate(['const'] + preds_6):
        b = float(firth_6['beta'][idx_c]); se = float(firth_6['se'][idx_c]); p = float(firth_6['p_lr'][idx_c])
        cl = float(firth_6['ci_low'][idx_c]); ch = float(firth_6['ci_high'][idx_c])
        or_v = math.exp(b) if abs(b) < 20 else float('nan')
        cil = math.exp(cl) if abs(cl) < 20 else float('nan')
        cih = math.exp(ch) if abs(ch) < 20 else float('nan')
        firth_terms[c] = {'b': b, 'se': se, 'p': p, 'or': or_v, 'ci': [cil, cih]}
        log.append(f"    {c:24s}: B={b:7.3f}, SE={se:.3f}, LR-p={p:.4f}, OR={or_v:5.2f}, Prof95%CI=[{cil:.2f}, {cih:.2f}]")
    summary['regressions']['firth_primary'] = {
        'n': firth_6['n'], 'events': firth_6['events'], 'epv': float(firth_6['events'] / 6.0),
        'mcfadden': firth_6['mcfadden'], 'nagelkerke': firth_6['nagelkerke'],
        'auc': firth_6['auc'], 'auc_ci': firth_6['auc_ci'], 'brier': firth_6['brier'],
        'cal_intercept': firth_6['cal_intercept'], 'cal_slope': firth_6['cal_slope'],
        'terms': firth_terms,
    }

    # Sensitivity 1a: Firth on Active-Gamer Subsample
    firth_ag = fit_firth_logit(sm.add_constant(sub_f_ag[preds_6]).values, sub_f_ag['high_gaming_3h'].values)
    firth_ag_terms = {c: {'or': float(math.exp(firth_ag['beta'][i])), 'p': float(firth_ag['p_lr'][i]), 'ci': [float(math.exp(firth_ag['ci_low'][i])), float(math.exp(firth_ag['ci_high'][i]))]} for i, c in enumerate(['const'] + preds_6)}
    log.append(f"\n  [Sensitivity 1a] Active-Gamer Firth (>=3h, n={firth_ag['n']}, events={firth_ag['events']}): AUC={firth_ag['auc']:.3f}, sex_male OR={firth_ag_terms['sex_male']['or']:.2f} (p={firth_ag_terms['sex_male']['p']:.4f})")
    summary['regressions']['firth_active'] = {'n': firth_ag['n'], 'events': firth_ag['events'], 'auc': firth_ag['auc'], 'nagelkerke': firth_ag['nagelkerke'], 'terms': firth_ag_terms}

    # Sensitivity 1b: Firth + daily_internet_ord (Quantifying Part-Whole Confounding)
    sub_fi = df.dropna(subset=['high_gaming_3h', 'daily_internet_ord'] + preds_6).copy()
    preds_6i = preds_6 + ['daily_internet_ord']
    firth_int = fit_firth_logit(sm.add_constant(sub_fi[preds_6i]).values, sub_fi['high_gaming_3h'].values)
    firth_int_terms = {c: {'or': float(math.exp(firth_int['beta'][i])), 'p': float(firth_int['p_lr'][i]), 'ci': [float(math.exp(firth_int['ci_low'][i])), float(math.exp(firth_int['ci_high'][i]))]} for i, c in enumerate(['const'] + preds_6i)}
    log.append(
        f"  [Sensitivity 1b] Firth + daily_internet_ord (part-whole confounder check, N={firth_int['n']}, events={firth_int['events']}): "
        f"AUC={firth_int['auc']:.3f}, Nagelkerke R2={firth_int['nagelkerke']:.3f}, internet OR={firth_int_terms['daily_internet_ord']['or']:.2f} (p={firth_int_terms['daily_internet_ord']['p']:.4g}), "
        f"sex_male OR={firth_int_terms['sex_male']['or']:.2f} (p={firth_int_terms['sex_male']['p']:.4f})"
    )
    summary['regressions']['firth_with_internet'] = {'n': firth_int['n'], 'events': firth_int['events'], 'auc': firth_int['auc'], 'nagelkerke': firth_int['nagelkerke'], 'terms': firth_int_terms}

    # 2. 3-Level Ordinal Logistic (0-2h / 3-5h / >=6h) + Proportional Odds Test
    log.append("\n--- Model 2: 3-Level Ordinal Logistic Regression (0-2h / 3-5h / >=6h) & Proportional-Odds Test ---")
    sub_f['g3cat'] = np.minimum(sub_f['daily_gaming_ord'], 3.0)
    m_ord = OrderedModel(sub_f['g3cat'], sub_f[preds_6], distr='logit').fit(method='bfgs', disp=False)
    m_mnl = sm.MNLogit(sub_f['g3cat'], sm.add_constant(sub_f[preds_6])).fit(method='bfgs', disp=False, maxiter=300)
    lr_po = max(0.0, 2.0 * (float(m_mnl.llf) - float(m_ord.llf)))
    df_po = len(preds_6)  # 3 categories -> 2 slope vectors in MNLogit vs 1 slope vector in OrderedModel
    p_po = float(stats.chi2.sf(lr_po, df_po))
    ord_pr2 = float(1.0 - m_ord.llf / m_ord.llnull)
    ci_o = m_ord.conf_int()
    log.append(f"  3-Level Ordinal Logit (N={len(sub_f)}): LL={m_ord.llf:.2f}, Pseudo-R2={ord_pr2:.3f} | Proportional-Odds Test (vs MNLogit): LR chi2({df_po})={lr_po:.2f}, p={p_po:.4f}")
    ord_terms = {}
    for c in preds_6:
        b = float(m_ord.params[c]); p = float(m_ord.pvalues[c]); or_v = math.exp(b)
        cil, cih = math.exp(float(ci_o.loc[c, 0])), math.exp(float(ci_o.loc[c, 1]))
        ord_terms[c] = {'b': b, 'p': p, 'or': or_v, 'ci': [cil, cih]}
        log.append(f"    {c:24s}: B={b:7.3f}, p={p:.4f}, Proportional OR={or_v:5.2f}, 95%CI=[{cil:.2f}, {cih:.2f}]")
    summary['regressions']['ordinal_3cat'] = {'n': int(len(sub_f)), 'll': float(m_ord.llf), 'pseudo_r2': ord_pr2, 'po_lr': lr_po, 'po_df': int(df_po), 'po_p': p_po, 'terms': ord_terms}

    # 3A. Primary Psychometrically Aligned Outcomes (Bifactor Composites, Time-Free Composites & Factor Scores)
    log.append("\n--- Model 3A (Primary): HC3 OLS on Bifactor-Aligned Outcomes (N=510) ---")
    preds_ols_b1 = ['sex_male', 'gpa_ord', 'income_usd']
    preds_ols_b2 = preds_ols_b1 + ['cafe_any', 'mot_entertainment_top2', 'mot_stress_relief_top2', 'mot_social_top2']
    preds_ols_b3 = preds_ols_b2 + ['daily_gaming_ord']
    primary_cols = ['neg_conseq_mean', 'neg_conseq_notime', 'sub_F1_Emotional_18', 'fs_General', 'fs_Emotional']
    sub_cols = [f'sub_{fn}' for fn in SPEC_5F]

    sub_ols = df.loc[df['scale_complete'] == 1].dropna(subset=preds_ols_b3 + primary_cols + sub_cols).copy()
    log.append(f"  Complete-case N for all OLS regressions: {len(sub_ols)}")

    def _fit_hier_ols_suite(data_df, y_list, pred_b1, pred_b2, pred_b3, label_prefix):
        suite = {}
        p_fdr_all, k_fdr_all = [], []
        for yc in y_list:
            y = data_df[yc]
            m1 = sm.OLS(y, sm.add_constant(data_df[pred_b1])).fit()
            m2 = sm.OLS(y, sm.add_constant(data_df[pred_b2])).fit()
            m3_cl = sm.OLS(y, sm.add_constant(data_df[pred_b3])).fit()
            m3 = sm.OLS(y, sm.add_constant(data_df[pred_b3])).fit(cov_type='HC3')
            dr2_2 = float(m2.rsquared - m1.rsquared)
            f_chg2 = float(((m1.ssr - m2.ssr) / (len(pred_b2) - len(pred_b1))) / m2.mse_resid)
            p_chg2 = float(stats.f.sf(f_chg2, len(pred_b2) - len(pred_b1), m2.df_resid))
            dr2_3 = float(m3_cl.rsquared - m2.rsquared)
            f_chg3 = float(((m2.ssr - m3_cl.ssr) / (len(pred_b3) - len(pred_b2))) / m3_cl.mse_resid)
            p_chg3 = float(stats.f.sf(f_chg3, len(pred_b3) - len(pred_b2), m3_cl.df_resid))
            log.append(
                f"\n  {label_prefix} {yc} (N={len(data_df)}): B1 R2={m1.rsquared:.3f} -> B2 dR2={dr2_2:.3f} (p={p_chg2:.4g}) -> "
                f"B3 dR2={dr2_3:.3f} (p={p_chg3:.4g}) | Full R2={m3.rsquared:.3f}, Adj R2={m3.rsquared_adj:.3f}, "
                f"HC3 F={m3.fvalue:.2f} (p={m3.f_pvalue:.4g}), Class F={m3_cl.fvalue:.2f}"
            )
            terms_o = {}
            for c in ['const'] + pred_b3:
                b = float(m3.params[c]); se = float(m3.bse[c]); t = float(m3.tvalues[c]); p = float(m3.pvalues[c])
                std_b = float(b * (data_df[c].std() / y.std())) if (c != 'const' and y.std() > 0) else 0.0
                terms_o[c] = {'b': b, 'se': se, 'beta': std_b, 't': t, 'p': p}
                if c != 'const':
                    p_fdr_all.append(p); k_fdr_all.append((yc, c))
                    if p < 0.15:
                        log.append(f"    {c:24s}: B={b:7.3f}, SE_HC3={se:.3f}, beta={std_b:6.3f}, t={t:6.2f}, p={p:.4f}")
            suite[yc] = {
                'n': int(len(data_df)), 'r2_b1': float(m1.rsquared), 'r2_b2': float(m2.rsquared), 'dr2_b2': dr2_2, 'p_chg2': p_chg2,
                'r2_b3': float(m3.rsquared), 'adj_r2': float(m3.rsquared_adj), 'dr2_b3': dr2_3, 'p_chg3': p_chg3,
                'f_hc3': float(m3.fvalue), 'p_hc3': float(m3.f_pvalue), 'f_classical': float(m3_cl.fvalue), 'p_classical': float(m3_cl.f_pvalue),
                'terms': terms_o,
            }
        q_v = bh_fdr(p_fdr_all)
        for (yc, c), qv in zip(k_fdr_all, q_v):
            suite[yc]['terms'][c]['q_fdr'] = float(qv)
        return suite

    summary['regressions']['ols_primary'] = _fit_hier_ols_suite(sub_ols, primary_cols, preds_ols_b1, preds_ols_b2, preds_ols_b3, 'Primary')
    summary['regressions']['n_ols'] = int(len(sub_ols))

    # 3B. Duration Coding Sensitivities (Binary >=3h and Categorical 3-5h / >=6h vs 0-2h)
    log.append("\n--- Model 3B: Gaming Duration Coding Sensitivity (Binary >=3h & Categorical Dummies) ---")
    dur_sens = {'binary_3h': {}, 'cat_3level': {}}
    preds_bin = preds_ols_b2 + ['high_gaming_3h']
    preds_cat = preds_ols_b2 + ['g_3_5h', 'g_ge6h']
    for yc in ['neg_conseq_mean', 'neg_conseq_notime', 'sub_F1_Emotional_18']:
        mb = sm.OLS(sub_ols[yc], sm.add_constant(sub_ols[preds_bin])).fit(cov_type='HC3')
        dur_sens['binary_3h'][yc] = {
            'r2': float(mb.rsquared), 'b': float(mb.params['high_gaming_3h']), 'p': float(mb.pvalues['high_gaming_3h']),
            'beta': float(mb.params['high_gaming_3h'] * sub_ols['high_gaming_3h'].std() / sub_ols[yc].std()),
        }
        mc = sm.OLS(sub_ols[yc], sm.add_constant(sub_ols[preds_cat])).fit(cov_type='HC3')
        dur_sens['cat_3level'][yc] = {
            'r2': float(mc.rsquared),
            'b_3_5h': float(mc.params['g_3_5h']), 'p_3_5h': float(mc.pvalues['g_3_5h']),
            'b_ge6h': float(mc.params['g_ge6h']), 'p_ge6h': float(mc.pvalues['g_ge6h']),
        }
        log.append(f"  {yc:20s}: Bin >=3h beta={dur_sens['binary_3h'][yc]['beta']:.3f} (p={dur_sens['binary_3h'][yc]['p']:.4f}) | Cat 3-5h B={mc.params['g_3_5h']:.3f} (p={mc.pvalues['g_3_5h']:.4f}), >=6h B={mc.params['g_ge6h']:.3f} (p={mc.pvalues['g_ge6h']:.4f})")
    summary['regressions']['ols_duration_coding'] = dur_sens

    # 3C. Complete-Ranker Motivation Sensitivity (excluding participants who left motivation ranks blank)
    log.append("\n--- Model 3C: Complete-Ranker Motivation Sensitivity (Avoiding Unranked->0 Ambiguity) ---")
    sub_f_any_mot = sub_f.loc[sub_f['has_any_mot'] == 1].copy()
    sub_f_exact_mot = sub_f.dropna(subset=['mot_entertainment_rank', 'mot_stress_relief_rank']).copy()
    f_anym = fit_firth_logit(sm.add_constant(sub_f_any_mot[preds_6]).values, sub_f_any_mot['high_gaming_3h'].values)
    f_exm = fit_firth_logit(sm.add_constant(sub_f_exact_mot[preds_6]).values, sub_f_exact_mot['high_gaming_3h'].values)
    sub_ols_any_mot = sub_ols.loc[sub_ols['has_any_mot'] == 1].copy()
    sub_ols_exact_mot = sub_ols.dropna(subset=['mot_entertainment_rank', 'mot_stress_relief_rank', 'mot_social_rank']).copy()
    m_nc_ex = sm.OLS(sub_ols_exact_mot['neg_conseq_mean'], sm.add_constant(sub_ols_exact_mot[preds_ols_b3])).fit(cov_type='HC3')
    m_em_ex = sm.OLS(sub_ols_exact_mot['sub_F1_Emotional_18'], sm.add_constant(sub_ols_exact_mot[preds_ols_b3])).fit(cov_type='HC3')
    mot_sens = {
        'firth_has_any_mot': {'n': f_anym['n'], 'events': f_anym['events'], 'sex_or': float(math.exp(f_anym['beta'][1])), 'sex_p': float(f_anym['p_lr'][1]), 'ent_or': float(math.exp(f_anym['beta'][5])), 'ent_p': float(f_anym['p_lr'][5])},
        'firth_exact_rankers': {'n': f_exm['n'], 'events': f_exm['events'], 'sex_or': float(math.exp(f_exm['beta'][1])), 'sex_p': float(f_exm['p_lr'][1]), 'ent_or': float(math.exp(f_exm['beta'][5])), 'ent_p': float(f_exm['p_lr'][5])},
        'ols_exact_n': int(len(sub_ols_exact_mot)),
        'ols_any_n': int(len(sub_ols_any_mot)),
        'ols_exact_neg_conseq_beta_gaming': float(m_nc_ex.params['daily_gaming_ord'] * sub_ols_exact_mot['daily_gaming_ord'].std() / sub_ols_exact_mot['neg_conseq_mean'].std()),
        'ols_exact_neg_conseq_p_gaming': float(m_nc_ex.pvalues['daily_gaming_ord']),
        'ols_exact_emot18_beta_ent': float(m_em_ex.params['mot_entertainment_top2'] * sub_ols_exact_mot['mot_entertainment_top2'].std() / sub_ols_exact_mot['sub_F1_Emotional_18'].std()),
        'ols_exact_emot18_p_ent': float(m_em_ex.pvalues['mot_entertainment_top2']),
        'ols_exact_emot18_beta_soc': float(m_em_ex.params['mot_social_top2'] * sub_ols_exact_mot['mot_social_top2'].std() / sub_ols_exact_mot['sub_F1_Emotional_18'].std()),
        'ols_exact_emot18_p_soc': float(m_em_ex.pvalues['mot_social_top2']),
    }
    log.append(f"  Firth (ranked >=1 motive, n={f_anym['n']}): sex OR={mot_sens['firth_has_any_mot']['sex_or']:.2f} (p={mot_sens['firth_has_any_mot']['sex_p']:.4f}), ent OR={mot_sens['firth_has_any_mot']['ent_or']:.2f} (p={mot_sens['firth_has_any_mot']['ent_p']:.4f})")
    log.append(f"  Firth (exact rankers, n={f_exm['n']}): sex OR={mot_sens['firth_exact_rankers']['sex_or']:.2f} (p={mot_sens['firth_exact_rankers']['sex_p']:.4f}), ent OR={mot_sens['firth_exact_rankers']['ent_or']:.2f} (p={mot_sens['firth_exact_rankers']['ent_p']:.4f})")
    summary['regressions']['motivation_ranker_sens'] = mot_sens

    # 3D. Exploratory All 5 Correlated Subscales OLS (HC3, Supplemental Reference)
    log.append("\n--- Model 3D (Exploratory Supplement): Hierarchical OLS Across 5 Correlated Subscales ---")
    summary['regressions']['ols_subscales'] = _fit_hier_ols_suite(sub_ols, sub_cols, preds_ols_b1, preds_ols_b2, preds_ols_b3, 'Subscale')

    # OLS Sensitivities: (a) Active-gamer subsample, (b) Model A-18 F1/F2, (c) Adding daily_internet_ord + VIFs
    log.append("\n  OLS Sensitivity Checks (Active Gamers, Model A-18 Trimmed F1/F2, +Internet & VIF):")
    sub_ols_ag = sub_ols.loc[sub_ols['active_gamer'] == 1].copy()
    sub_ols_int = sub_ols.dropna(subset=['daily_internet_ord']).copy()
    # Compute VIFs for preds_ols_b3 + ['daily_internet_ord']
    X_vif = sub_ols_int[preds_ols_b3 + ['daily_internet_ord']]
    vifs = {}
    for col in X_vif.columns:
        other_c = [oc for oc in X_vif.columns if oc != col]
        r2_v = sm.OLS(X_vif[col], sm.add_constant(X_vif[other_c])).fit().rsquared
        vifs[col] = float(1.0 / max(1.0 - r2_v, 1e-9))

    sens_ols = {'n_active': int(len(sub_ols_ag)), 'n_with_internet': int(len(sub_ols_int)), 'vifs': vifs, 'active_subscales': {}, 'model_a18': {}, 'with_internet': {}}
    for sc in ['neg_conseq_mean', 'neg_conseq_notime', 'sub_F1_Emotional_18'] + sub_cols:
        mag = sm.OLS(sub_ols_ag[sc], sm.add_constant(sub_ols_ag[preds_ols_b3])).fit(cov_type='HC3')
        dg_b = float(mag.params['daily_gaming_ord'] * (sub_ols_ag['daily_gaming_ord'].std() / sub_ols_ag[sc].std()))
        sens_ols['active_subscales'][sc] = {'r2': float(mag.rsquared), 'beta_gaming': dg_b, 'p_gaming': float(mag.pvalues['daily_gaming_ord'])}

        mint = sm.OLS(sub_ols_int[sc], sm.add_constant(sub_ols_int[preds_ols_b3 + ['daily_internet_ord']])).fit(cov_type='HC3')
        dg_bi = float(mint.params['daily_gaming_ord'] * (sub_ols_int['daily_gaming_ord'].std() / sub_ols_int[sc].std()))
        int_bi = float(mint.params['daily_internet_ord'] * (sub_ols_int['daily_internet_ord'].std() / sub_ols_int[sc].std()))
        sens_ols['with_internet'][sc] = {'r2': float(mint.rsquared), 'beta_gaming': dg_bi, 'p_gaming': float(mint.pvalues['daily_gaming_ord']), 'beta_internet': int_bi, 'p_internet': float(mint.pvalues['daily_internet_ord'])}

    for sc18 in ['sub_F1_Emotional_18', 'sub_F2_Physical_18']:
        m18 = sm.OLS(sub_ols[sc18], sm.add_constant(sub_ols[preds_ols_b3])).fit(cov_type='HC3')
        dg18 = float(m18.params['daily_gaming_ord'] * (sub_ols['daily_gaming_ord'].std() / sub_ols[sc18].std()))
        sens_ols['model_a18'][sc18] = {'r2': float(m18.rsquared), 'beta_gaming': dg18, 'p_gaming': float(m18.pvalues['daily_gaming_ord'])}

    log.append(f"    Max VIF with internet included: {max(vifs.values()):.2f} (daily_internet_ord={vifs['daily_internet_ord']:.2f}, daily_gaming_ord={vifs['daily_gaming_ord']:.2f})")
    log.append(f"    Model A-18 F1_18 R2={sens_ols['model_a18']['sub_F1_Emotional_18']['r2']:.3f} (beta_g={sens_ols['model_a18']['sub_F1_Emotional_18']['beta_gaming']:.3f}), F2_18 R2={sens_ols['model_a18']['sub_F2_Physical_18']['r2']:.3f} (beta_g={sens_ols['model_a18']['sub_F2_Physical_18']['beta_gaming']:.3f})")
    summary['regressions']['ols_sensitivity'] = sens_ols

    # MICE pooling (m = 20, N = 626)
    mice_impute_and_pool(df, preds_6, preds_ols_b3, sub_cols, log, summary)


if __name__ == '__main__':
    t0 = time.time()
    log = []
    summary = {}
    if SAV_PATH and os.path.exists(SAV_PATH):
        raw_df, _ = read_spss_sav(SAV_PATH)
        df = clean_and_export(raw_df, log, summary)
        print(f"[{time.time()-t0:.1f}s] Cleaned", flush=True)
    else:
        df = pd.read_csv(CSV_OUT)
        genre_cols = [c for c in df.columns if c.startswith('genre_')]
        mot_cols = [c for c in df.columns if c.startswith('mot_') and c.endswith('_rank')]
        has_genre = (df[genre_cols].fillna(0).sum(axis=1) > 0)
        has_mot = df[mot_cols].notna().any(axis=1)
        ge3h = (df['daily_gaming_ord'] >= 2.0).fillna(False)
        summary['cleaning_audit'] = []
        summary['n_total'] = int(len(df))
        summary['active_gamer_counts'] = {
            'has_genre': int(has_genre.sum()),
            'has_mot': int(has_mot.sum()),
            'ge3h': int(ge3h.sum()),
            'active_gamer': int(df['active_gamer'].sum()),
            'active_pct': float(100.0 * df['active_gamer'].mean()),
            'non_gamer_probable': int((df['active_gamer'] == 0).sum()),
        }
        log.append("=== 1. DATA CLEANING & PRE-PROCESSING ===")
        log.append(f"Loaded anonymized clean CSV: {os.path.basename(CSV_OUT)} (rows={len(df)}, cols={df.shape[1]}, complete S1-S21={int(df['scale_complete'].sum())}, active_gamer={int(df['active_gamer'].sum())})")
        print(f"[{time.time()-t0:.1f}s] Loaded clean CSV", flush=True)
    describe_all(df, log, summary)
    print(f"[{time.time()-t0:.1f}s] Described", flush=True)
    group_comparisons(df, log, summary)
    print(f"[{time.time()-t0:.1f}s] Groups done", flush=True)
    psychometric_validation(df, log, summary)
    print(f"[{time.time()-t0:.1f}s] Psychometrics done", flush=True)
    predictive_models(df, log, summary)
    print(f"[{time.time()-t0:.1f}s] Predictive done", flush=True)

    out_text = '\n'.join(log)
    with open(LOG_OUT, 'w', encoding='utf-8') as f:
        f.write(out_text)
    if JSON_OUT:
        with open(JSON_OUT, 'w', encoding='utf-8') as f:
            json.dump(summary, f, indent=2)
    print(f"COMPLETED in {time.time() - t0:.1f}s! Wrote {os.path.basename(CSV_OUT)}, {os.path.basename(LOG_OUT)} ({len(log)} lines)")
