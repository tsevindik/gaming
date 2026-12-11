# ==============================================================================
# R / lavaan Companion Script (WLSMV, Bifactor, 3-Step Scalar Sex Invariance,
# Firth, Proportional Odds, Duration & Ranker Sensitivities, and MICE)
# Reads: data_clean_2026.csv
# ==============================================================================

library(tidyverse)
library(psych)
library(lavaan)
library(semTools)
library(MASS)
library(brant)
library(logistf)
library(mice)

df <- read_csv("data_clean_2026.csv", show_col_types = FALSE) %>%
  mutate(
    sex_f = factor(sex_male, levels = c(0, 1), labels = c("Female", "Male")),
    faculty_f = factor(faculty_group),
    daily_gaming_f = ordered(daily_gaming_3cat)
  )

scale_items <- paste0("S", 1:21)
df_scale <- df %>% dplyr::select(all_of(c(scale_items, "sex_male"))) %>% drop_na(all_of(scale_items))

set.seed(2026)
efa_idx <- sample(seq_len(nrow(df_scale)), size = floor(0.5 * nrow(df_scale)))
df_efa <- df_scale[efa_idx, scale_items]
df_cfa <- df_scale[-efa_idx, ]

# 1. Polychoric Split-Sample EFA & Parallel Analysis (Training n = 299)
poly_efa <- polychoric(df_efa)$rho
print(KMO(poly_efa))
print(fa.parallel(df_efa, cor = "poly", fa = "pc", n.iter = 100))
print(fa(poly_efa, nfactors = 5, n.obs = nrow(df_efa), fm = "pa", rotate = "promax")$loadings, cutoff = 0.30)

# 2. WLSMV CFA Models (Holdout n = 299)
cfa_5f <- '
  F1_Emotional =~ S1 + S2 + S3 + S4
  F2_Physical  =~ S5 + S6 + S7 + S8
  F3_Academic  =~ S9 + S10 + S11 + S12 + S13
  F4_Control   =~ S14 + S15 + S16 + S17 + S18
  F5_Social    =~ S19 + S20 + S21
'
fit_5f <- cfa(cfa_5f, data = df_cfa, ordered = scale_items, estimator = "WLSMV")
print(fitMeasures(fit_5f, c("chisq.scaled", "df.scaled", "pvalue.scaled", "cfi.scaled", "tli.scaled", "rmsea.scaled", "srmr")))
print(compRelSEM(fit_5f, ord.scale = TRUE))

# 3. Model D: Bifactor WLSMV CFA (1 General + 5 Orthogonal Specific Factors)
cfa_bif <- '
  G =~ S1 + S2 + S3 + S4 + S5 + S6 + S7 + S8 + S9 + S10 + S11 + S12 + S13 + S14 + S15 + S16 + S17 + S18 + S19 + S20 + S21
  F1_Emotional =~ S1 + S2 + S3 + S4
  F2_Physical  =~ S5 + S6 + S7 + S8
  F3_Academic  =~ S9 + S10 + S11 + S12 + S13
  F4_Control   =~ S14 + S15 + S16 + S17 + S18
  F5_Social    =~ S19 + S20 + S21
'
fit_bif <- cfa(cfa_bif, data = df_cfa, ordered = scale_items, estimator = "WLSMV", orthogonal = TRUE)
print(fitMeasures(fit_bif, c("chisq.scaled", "df.scaled", "pvalue.scaled", "cfi.scaled", "tli.scaled", "rmsea.scaled", "srmr")))

# 4. Three-Step Multi-Group Sex Measurement Invariance (Wu & Estabrook, 2016; N = 598)
fit_cfg <- cfa(cfa_5f, data = df_scale, ordered = scale_items, estimator = "WLSMV", group = "sex_male", parameterization = "delta")
fit_met <- cfa(cfa_5f, data = df_scale, ordered = scale_items, estimator = "WLSMV", group = "sex_male", parameterization = "delta", group.equal = c("loadings"))
fit_sca <- cfa(cfa_5f, data = df_scale, ordered = scale_items, estimator = "WLSMV", group = "sex_male", parameterization = "delta", group.equal = c("thresholds", "loadings"))
print(rbind(
  configural = fitMeasures(fit_cfg, c("chisq.scaled", "df.scaled", "cfi.scaled", "rmsea.scaled", "srmr")),
  metric     = fitMeasures(fit_met, c("chisq.scaled", "df.scaled", "cfi.scaled", "rmsea.scaled", "srmr")),
  scalar     = fitMeasures(fit_sca, c("chisq.scaled", "df.scaled", "cfi.scaled", "rmsea.scaled", "srmr"))
))

# 5. Primary Firth Penalized Logistic (>=3h, Excluding Daily Internet) & 3-Level Ordinal + Brant Test
df_reg <- df %>%
  dplyr::select(high_gaming_3h, daily_gaming_f, sex_male, gpa_ord, income_usd,
                cafe_any, mot_entertainment_top2, mot_stress_relief_top2) %>%
  drop_na()
fit_firth <- logistf(high_gaming_3h ~ sex_male + gpa_ord + income_usd + cafe_any +
                     mot_entertainment_top2 + mot_stress_relief_top2, data = df_reg)
summary(fit_firth)

fit_ord <- polr(daily_gaming_f ~ sex_male + gpa_ord + income_usd + cafe_any +
                mot_entertainment_top2 + mot_stress_relief_top2, data = df_reg, Hess = TRUE)
print(brant(fit_ord))

# 6. Multiple Imputation (m = 20) Companion Check
imp_vars <- c("high_gaming_3h", "sex_male", "gpa_ord", "income_usd", "cafe_any",
              "mot_entertainment_top2", "mot_stress_relief_top2", "mot_social_top2",
              "daily_gaming_ord", "neg_conseq_mean", "neg_conseq_notime", "sub_F1_Emotional_18",
              "sub_F1_Emotional", "sub_F2_Physical", "sub_F3_Academic", "sub_F4_Control", "sub_F5_Social")
imp <- mice(df[, imp_vars], m = 20, seed = 2026, printFlag = FALSE)
fit_mi_neg <- with(imp, lm(neg_conseq_mean ~ sex_male + gpa_ord + income_usd + cafe_any +
                             mot_entertainment_top2 + mot_stress_relief_top2 + mot_social_top2 + daily_gaming_ord))
summary(pool(fit_mi_neg))
