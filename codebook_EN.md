# English Data Dictionary / Codebook (`data_clean_2026.csv`)

**Dataset Provenance:** Cross-sectional university student survey collected in Türkiye in 2026 (*N* = 626 adult respondents; anonymized raw SPSS file cleaned transparently by setting only blank `0` codes and unambiguous out-of-range data-entry errors to `NA` without altering any valid participant responses).  
**Missing Value Convention:** `NA` (see `analysis_output.txt` Section 1 for exact per-variable audit counts).

---

## 1. Identifier, Active-Gamer Flag, & Sociodemographic Variables

| Variable (`CSV`) | Original SPSS Var | Type | Description & Coding |
| :--- | :--- | :--- | :--- |
| `participant_id` | *(generated)* | Integer | Sequential anonymized ID (`1`–`626`) |
| `active_gamer` | *(derived)* | Binary | Liberal upper-bound active-gamer indicator (`1` if participant endorsed ≥ 1 game genre OR ranked ≥ 1 gaming motivation OR reported daily gaming `≥ 3 h/day`; `0` = probable non-gamer, `n = 18` of `626`) |
| `has_any_mot` | *(derived)* | Binary | Ranked at least one gaming motivation (`1 = Yes`, `0 = No`) |
| `sex_male` | `cinsiyet` | Binary | Participant sex (`0 = Female`, `1 = Male`) |
| `age_group` | `yas` | Ordinal | Age bracket (`1 = ≤ 19` [printed as `16–19` on the survey form; all participants were legal adults with the youngest aged 19], `2 = 20–24`, `3 = 25–29`, `4 = 30+`; `0` [blank] and `14` [data-entry error outside valid `1–4` codes] `-> NA`) |
| `faculty_raw` | `fakulte` | Numeric | Unfiltered numeric faculty code from raw SPSS data |
| `faculty_group` | `fakulte` | Categorical | Analytic faculty group (`1, 3, 4, 5, 6`; invalid/singleton codes `0, 2 [n=1], 15 -> NA`; textual labels omitted in the raw file) |
| `grade_year` | `sinif` | Ordinal | Year of study (`1`–`5`; `0, 15 -> NA`) |
| `gpa_ord` | `transkript` | Ordinal | Self-reported cumulative GPA bracket (`1 = 0–0.99`, `2 = 1.00–1.99`, `3 = 2.00–2.99`, `4 = 3.00–4.00`; `0, 5, 6 -> NA`) |
| `income_usd` | `aile_geliri` | Ordinal | Monthly family income in USD (`1 = ≤ $600`, `2 = $601–1,100`, `3 = $1,101–1,600`, `4 = $1,601–2,100`, `5 = ≥ $2,101`; `0 -> NA`) |

## 2. Technology Access & Usage Variables

| Variable (`CSV`) | Original SPSS Var | Type | Description & Coding |
| :--- | :--- | :--- | :--- |
| `computer_own` | `bilg_var_mi` | Binary | Personal computer ownership (`0 = No`, `1 = Yes`; `0, 3 -> NA`) |
| `home_internet` | `int_bag_var_mi` | Binary | Home internet connection (`0 = No`, `1 = Yes`; `0, 3 -> NA`) |
| `loc_home_rank` | `ev` | Ordinal Rank | Priority rank for home access (`1 = primary`, `2 = secondary`, `3 = tertiary`; unranked `0, 4 -> NA`) |
| `loc_school_rank` | `okul` | Ordinal Rank | Priority rank for school/campus access (`1–3`; `0, 4 -> NA`) |
| `loc_cafe_rank` | `internetcafe` | Ordinal Rank | Priority rank for internet café access (`1–3`; `0, 4 -> NA`) |
| `cafe_any` | *(derived)* | Binary | Ranked internet café among access locations (`1 = Ranked 1–3`, `0 = Not ranked`) |
| `cafe_primary` | *(derived)* | Binary | Internet café as primary (`Rank 1`) access location (`1 = Yes`, `0 = No`) |
| `daily_internet_ord` | `int_gunluk_bag_sikligi` | Ordinal | Daily internet use (`1 = 0–2 h`, `2 = 3–5 h`, `3 = 6–8 h`, `4 = > 8 h`; `0 -> NA`) |
| `daily_gaming_ord` | `gunluk_ort_oyun_saati` | Ordinal | Daily online gaming duration (`1 = 0–2 h`, `2 = 3–5 h`, `3 = 6–8 h`, `4 = ≥ 8 h`; `0 -> NA`). **Note:** discrete categories contain a 2–3 h gap and an 8 h boundary overlap (`6–8 h` vs. `≥ 8 h`). |
| `daily_gaming_3cat` | *(derived)* | Ordinal (3-Cat) | Three-level ordinal outcome (`1 = 0–2 h`, `2 = 3–5 h`, `3 = ≥ 6 h` combining `3` and `4`) |
| `g_3_5h`, `g_ge6h` | *(derived)* | Binary | Categorical dummy indicators (`3–5 h` vs. `0–2 h` and `≥ 6 h` vs. `0–2 h`) |
| `high_gaming_3h` | *(derived)* | Binary | High-exposure gaming threshold (`0 = 0–2 h/day`, `1 = ≥ 3 h/day`; `NA` if missing) |
| `high_gaming_6h` | *(derived)* | Binary | High-exposure subgroup indicator (`0 = < 6 h/day`, `1 = ≥ 6 h/day`; `NA` if missing) |

## 3. Game Genres (`0 = Not Endorsed`, `1 = Endorsed`)

`genre_war_shooting` (`savas_oyunu`), `genre_racing` (`yarıs_oyunu`), `genre_sports` (`futbol_oyunu`), `genre_strategy` (`strateji_oyunu`), `genre_adventure` (`macera_oyunu`), `genre_skill_puzzle` (`beceri_oyunu`), `genre_other` (`diger`). Out-of-range values (`2, 3, 4`) recoded to `NA`.

## 4. Gaming Motivations (Priority Ranks `1`–`6` & Derived Top-1 / Top-2 Indicators)

Each motivation (`mot_language`, `mot_entertainment`, `mot_commercial`, `mot_cognitive`, `mot_social`, `mot_stress_relief`) includes:
- `*_rank`: Ipsative priority ranking (`1 = highest priority` to `6 = lowest priority`; unranked `0 -> NA`)
- `*_top1`: Binary (`1` if ranked #1, `0` otherwise in primary analyses; tested on complete rankers in sensitivity checks)
- `*_top2`: Binary (`1` if ranked #1 or #2, `0` otherwise in primary analyses)

## 5. 21-Item Perceived Gaming Effects Scale (`S1`–`S21`), Bifactor Composites, & Factor Scores

Raw items (`s1`–`s21`, coded `1 = Yes [Evet]`, `2 = Undecided [Kararsızım]`, `3 = No [Hayır]`) were reverse-scored as **`S_i = 4 - raw`** so higher scores indicate stronger endorsement (**`1 = No`, `2 = Undecided`, `3 = Yes`**; `0, 4, 33 -> NA`):

- **Primary Bifactor-Aligned Outcomes:**
  - `neg_conseq_mean`: Mean across the 17 negative-consequence items (`S5`–`S21`)
  - `neg_conseq_notime`: Mean across 13 negative-consequence items excluding time-referenced items (`S5`–`S9`, `S11`, `S13`, `S15`–`S17`, `S19`–`S21`; omitting `S10, S12, S14, S18`)
  - `sub_F1_Emotional_18`: Clean 2-item Benign Emotional Engagement mean (`S1`–`S2`; omitting cross-loading `S3` and salience `S4`)
  - `fs_General`, `fs_Emotional`: Standardized Thurstone linear factor scores estimated from full-sample (*N* = 598) WLSMV Bifactor Model D
- **Exploratory Theoretical Clusters (`sub_F1_Emotional`–`sub_F5_Social`, `1.00`–`3.00`):**
  - `sub_F1_Emotional` (`S1`–`S4`), `sub_F2_Physical` (`S5`–`S8`), `sub_F2_Physical_18` (`S5`–`S7`), `sub_F3_Academic` (`S9`–`S13`), `sub_F4_Control` (`S14`–`S18`), `sub_F5_Social` (`S19`–`S21`)
- **`scale_complete`:** Binary (`1` if all 21 items valid, *N* = 598; `0` otherwise); **`scale_mean`:** Overall 21-item mean (reference only).
