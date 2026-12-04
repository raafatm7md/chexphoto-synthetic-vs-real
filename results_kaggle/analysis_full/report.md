# Full-run follow-up analysis

drop_* = mean AUROC drop over usable pairs (original AUROC >= 0.60); cons_* = mean label-free rank consistency with the original (1 = scores unchanged). sp = synthetic photographic, sd = synthetic digital.

### per_model_probe

| set           | model       |   pairs_usable |   auc_original |   auc_real |   drop_real |   drop_sp |   drop_sd |   cons_real |   cons_sp |   cons_sd |
|:--------------|:------------|---------------:|---------------:|-----------:|------------:|----------:|----------:|------------:|----------:|----------:|
| valid_oneplus | biomedclip  |              5 |          0.842 |      0.763 |       0.079 |     0.012 |     0.008 |       0.705 |     0.914 |     0.981 |
| valid_oneplus | dinov2      |              5 |          0.812 |      0.756 |       0.057 |     0.022 |     0.003 |       0.704 |     0.912 |     0.981 |
| valid_oneplus | openai_clip |              5 |          0.728 |      0.707 |       0.022 |    -0.002 |     0.006 |       0.596 |     0.811 |     0.94  |
| valid_oneplus | pubmedclip  |              5 |          0.776 |      0.713 |       0.063 |    -0.013 |     0.013 |       0.54  |     0.893 |     0.963 |
| valid_oneplus | rad_dino    |              5 |          0.827 |      0.816 |       0.011 |     0.008 |    -0     |       0.935 |     0.981 |     0.999 |
| valid_oneplus | xrayclip    |              5 |          0.91  |      0.898 |       0.012 |     0.004 |     0.001 |       0.872 |     0.971 |     0.996 |
| valid_oneplus | xraysiglip  |              5 |          0.911 |      0.905 |       0.005 |     0.007 |    -0     |       0.912 |     0.972 |     0.997 |
| train_nokia   | biomedclip  |              5 |          0.739 |      0.676 |       0.063 |     0.001 |     0.001 |       0.666 |     0.927 |     0.983 |
| train_nokia   | dinov2      |              5 |          0.711 |      0.664 |       0.046 |     0.002 |     0.001 |       0.696 |     0.918 |     0.987 |
| train_nokia   | openai_clip |              4 |          0.667 |      0.624 |       0.049 |     0.004 |     0.005 |       0.58  |     0.815 |     0.948 |
| train_nokia   | pubmedclip  |              5 |          0.687 |      0.64  |       0.048 |     0.002 |     0.004 |       0.605 |     0.883 |     0.966 |
| train_nokia   | rad_dino    |              5 |          0.769 |      0.732 |       0.037 |     0.001 |     0     |       0.833 |     0.99  |     1     |
| train_nokia   | xrayclip    |              5 |          0.825 |      0.78  |       0.045 |     0.004 |     0     |       0.865 |     0.981 |     0.997 |
| train_nokia   | xraysiglip  |              5 |          0.824 |      0.783 |       0.041 |     0.002 |     0.001 |       0.876 |     0.98  |     0.997 |
| train_iphone  | biomedclip  |              5 |          0.73  |      0.683 |       0.047 |     0.004 |     0.004 |       0.701 |     0.924 |     0.982 |
| train_iphone  | dinov2      |              5 |          0.712 |      0.653 |       0.058 |     0.003 |    -0.003 |       0.607 |     0.908 |     0.986 |
| train_iphone  | openai_clip |              4 |          0.654 |      0.608 |       0.056 |     0.007 |     0.007 |       0.506 |     0.809 |     0.945 |
| train_iphone  | pubmedclip  |              4 |          0.666 |      0.602 |       0.064 |     0.002 |     0.004 |       0.554 |     0.882 |     0.966 |
| train_iphone  | rad_dino    |              5 |          0.766 |      0.743 |       0.023 |     0     |    -0     |       0.9   |     0.987 |     1     |
| train_iphone  | xrayclip    |              5 |          0.819 |      0.776 |       0.043 |     0.002 |     0.002 |       0.87  |     0.98  |     0.997 |
| train_iphone  | xraysiglip  |              5 |          0.814 |      0.78  |       0.035 |    -0.003 |     0.001 |       0.883 |     0.978 |     0.997 |

### per_model_zero_shot

| set           | model       |   pairs_usable |   auc_original |   auc_real |   drop_real |   drop_sp |   drop_sd |   cons_real |   cons_sp |   cons_sd |
|:--------------|:------------|---------------:|---------------:|-----------:|------------:|----------:|----------:|------------:|----------:|----------:|
| valid_oneplus | biomedclip  |              4 |          0.729 |      0.681 |       0.061 |     0.016 |     0.014 |       0.709 |     0.891 |     0.98  |
| valid_oneplus | openai_clip |              1 |          0.527 |      0.508 |       0.176 |     0.057 |     0.033 |       0.332 |     0.727 |     0.937 |
| valid_oneplus | pubmedclip  |              3 |          0.619 |      0.572 |       0.074 |    -0.008 |    -0.001 |       0.585 |     0.864 |     0.968 |
| valid_oneplus | xrayclip    |              5 |          0.854 |      0.823 |       0.031 |     0.004 |    -0.003 |       0.803 |     0.967 |     0.993 |
| train_nokia   | biomedclip  |              4 |          0.668 |      0.637 |       0.041 |     0.001 |     0.002 |       0.667 |     0.906 |     0.98  |
| train_nokia   | openai_clip |              0 |          0.467 |      0.496 |     nan     |   nan     |   nan     |       0.382 |     0.756 |     0.939 |
| train_nokia   | pubmedclip  |              2 |          0.583 |      0.559 |       0.048 |    -0.002 |    -0.001 |       0.539 |     0.852 |     0.967 |
| train_nokia   | xrayclip    |              4 |          0.736 |      0.707 |       0.034 |     0     |    -0.001 |       0.818 |     0.975 |     0.995 |
| train_iphone  | biomedclip  |              4 |          0.651 |      0.631 |       0.027 |    -0.004 |     0.003 |       0.671 |     0.913 |     0.98  |
| train_iphone  | openai_clip |              0 |          0.483 |      0.498 |     nan     |   nan     |   nan     |       0.416 |     0.734 |     0.937 |
| train_iphone  | pubmedclip  |              1 |          0.552 |      0.527 |       0.089 |     0.001 |    -0.001 |       0.508 |     0.854 |     0.968 |
| train_iphone  | xrayclip    |              5 |          0.741 |      0.709 |       0.032 |     0.001 |    -0     |       0.83  |     0.975 |     0.995 |

Correction is applied within each test family across all 16 rows (Holm = family-wise error; BH = false discovery rate).

### summary_corrected

| set                            | method    | real          | synthetic          |   pairs |   rho_pairs |   p_pairs |   p_pairs_holm |   p_pairs_bh |   models |   rho_models |   p_models |   p_models_bh |   rho_instability_all |   p_instability |   p_instability_holm |
|:-------------------------------|:----------|:--------------|:-------------------|--------:|------------:|----------:|---------------:|-------------:|---------:|-------------:|-----------:|--------------:|----------------------:|----------------:|---------------------:|
| valid_phone_oneplus            | probe     | phone_oneplus | synth_photographic |      35 |       0.075 |     0.667 |          1     |        0.667 |        7 |        0.071 |      0.879 |         0.879 |                 0.86  |               0 |                    0 |
| valid_phone_oneplus            | probe     | phone_oneplus | synth_digital      |      35 |       0.469 |     0.005 |          0.063 |        0.024 |        7 |        0.893 |      0.007 |         0.068 |                 0.899 |               0 |                    0 |
| valid_phone_oneplus            | zero_shot | phone_oneplus | synth_photographic |      13 |       0.538 |     0.058 |          0.634 |        0.154 |        4 |        0.4   |      0.6   |         0.75  |                 0.866 |               0 |                    0 |
| valid_phone_oneplus            | zero_shot | phone_oneplus | synth_digital      |      13 |       0.604 |     0.029 |          0.344 |        0.092 |        4 |        0.8   |      0.2   |         0.506 |                 0.848 |               0 |                    0 |
| train_phone_nokia              | probe     | phone_nokia   | synth_photographic |      34 |       0.306 |     0.078 |          0.781 |        0.178 |        7 |        0.071 |      0.879 |         0.879 |                 0.863 |               0 |                    0 |
| train_phone_nokia              | probe     | phone_nokia   | synth_digital      |      34 |       0.648 |     0     |          0.001 |        0.001 |        7 |        0.75  |      0.052 |         0.261 |                 0.837 |               0 |                    0 |
| train_phone_nokia              | zero_shot | phone_nokia   | synth_photographic |      10 |      -0.273 |     0.446 |          1     |        0.542 |        3 |      nan     |    nan     |       nan     |                 0.956 |               0 |                    0 |
| train_phone_nokia              | zero_shot | phone_nokia   | synth_digital      |      10 |       0.539 |     0.108 |          0.968 |        0.209 |        3 |      nan     |    nan     |       nan     |                 0.896 |               0 |                    0 |
| train_phone_nokia+phone_iphone | probe     | phone_nokia   | synth_photographic |      33 |       0.49  |     0.004 |          0.057 |        0.024 |        7 |        0.5   |      0.253 |         0.506 |                 0.866 |               0 |                    0 |
| train_phone_nokia+phone_iphone | probe     | phone_nokia   | synth_digital      |      33 |       0.129 |     0.474 |          1     |        0.542 |        7 |        0.286 |      0.535 |         0.75  |                 0.838 |               0 |                    0 |
| train_phone_nokia+phone_iphone | zero_shot | phone_nokia   | synth_photographic |      10 |       0.442 |     0.2   |          1     |        0.321 |        3 |      nan     |    nan     |       nan     |                 0.943 |               0 |                    0 |
| train_phone_nokia+phone_iphone | zero_shot | phone_nokia   | synth_digital      |      10 |      -0.527 |     0.117 |          0.968 |        0.209 |        3 |      nan     |    nan     |       nan     |                 0.893 |               0 |                    0 |
| train_phone_nokia+phone_iphone | probe     | phone_iphone  | synth_photographic |      33 |       0.393 |     0.024 |          0.309 |        0.092 |        7 |        0.5   |      0.253 |         0.506 |                 0.947 |               0 |                    0 |
| train_phone_nokia+phone_iphone | probe     | phone_iphone  | synth_digital      |      33 |       0.094 |     0.602 |          1     |        0.642 |        7 |        0.393 |      0.383 |         0.639 |                 0.901 |               0 |                    0 |
| train_phone_nokia+phone_iphone | zero_shot | phone_iphone  | synth_photographic |      10 |       0.261 |     0.467 |          1     |        0.542 |        3 |      nan     |    nan     |       nan     |                 0.964 |               0 |                    0 |
| train_phone_nokia+phone_iphone | zero_shot | phone_iphone  | synth_digital      |      10 |      -0.358 |     0.31  |          1     |        0.451 |        3 |      nan     |    nan     |       nan     |                 0.902 |               0 |                    0 |

## RQ3 - where the proxy misleads (linear probes, usable pairs)

### rq3_by_pathology

| set           | pathology        |   pairs |   drop_real |   drop_sp |   drop_sd |   gap_sp |   sig_gap_sp |   sig_gap_sd |   cons_real |   cons_sp |
|:--------------|:-----------------|--------:|------------:|----------:|----------:|---------:|-------------:|-------------:|------------:|----------:|
| valid_oneplus | Atelectasis      |       7 |       0.045 |    -0.001 |     0.004 |    0.045 |            2 |            2 |       0.75  |     0.934 |
| valid_oneplus | Cardiomegaly     |       7 |       0.027 |     0.005 |     0.008 |    0.023 |            0 |            0 |       0.669 |     0.899 |
| valid_oneplus | Consolidation    |       7 |       0.03  |     0.011 |     0.004 |    0.018 |            0 |            0 |       0.765 |     0.905 |
| valid_oneplus | Edema            |       7 |       0.047 |     0.011 |     0.004 |    0.036 |            4 |            3 |       0.786 |     0.958 |
| valid_oneplus | Pleural_Effusion |       7 |       0.03  |     0.002 |     0.002 |    0.028 |            1 |            1 |       0.79  |     0.914 |
| train_nokia   | Atelectasis      |       7 |       0.038 |     0.004 |     0.001 |    0.034 |            7 |            7 |       0.698 |     0.919 |
| train_nokia   | Cardiomegaly     |       7 |       0.055 |     0.003 |     0.003 |    0.052 |            7 |            7 |       0.676 |     0.907 |
| train_nokia   | Consolidation    |       6 |       0.026 |    -0     |    -0.001 |    0.026 |            5 |            4 |       0.804 |     0.949 |
| train_nokia   | Edema            |       7 |       0.059 |     0.002 |     0.001 |    0.057 |            7 |            7 |       0.765 |     0.96  |
| train_nokia   | Pleural_Effusion |       7 |       0.053 |     0.002 |     0.003 |    0.051 |            7 |            7 |       0.748 |     0.926 |
| train_iphone  | Atelectasis      |       7 |       0.032 |     0.009 |     0.004 |    0.023 |            2 |            2 |       0.669 |     0.918 |
| train_iphone  | Cardiomegaly     |       7 |       0.053 |    -0.004 |     0.001 |    0.057 |            3 |            2 |       0.622 |     0.892 |
| train_iphone  | Consolidation    |       5 |       0.027 |    -0.005 |    -0.001 |    0.032 |            0 |            0 |       0.82  |     0.96  |
| train_iphone  | Edema            |       7 |       0.067 |     0.006 |     0     |    0.062 |            7 |            7 |       0.792 |     0.959 |
| train_iphone  | Pleural_Effusion |       7 |       0.043 |     0.002 |     0.004 |    0.041 |            7 |            7 |       0.768 |     0.93  |

### rq3_by_family

| set           | family          |   pairs |   drop_real |   drop_sp |   drop_sd |   gap_sp |   sig_gap_sp |   sig_gap_sd |   cons_real |   cons_sp |
|:--------------|:----------------|--------:|------------:|----------:|----------:|---------:|-------------:|-------------:|------------:|----------:|
| valid_oneplus | self-supervised |      10 |       0.034 |     0.015 |     0.001 |    0.019 |            2 |            3 |       0.82  |     0.946 |
| valid_oneplus | vision-language |      25 |       0.036 |     0.002 |     0.006 |    0.035 |            5 |            3 |       0.725 |     0.912 |
| train_nokia   | self-supervised |      10 |       0.042 |     0.001 |     0.001 |    0.04  |            9 |            9 |       0.764 |     0.954 |
| train_nokia   | vision-language |      24 |       0.049 |     0.003 |     0.002 |    0.046 |           24 |           23 |       0.725 |     0.922 |
| train_iphone  | self-supervised |      10 |       0.041 |     0.001 |    -0.002 |    0.039 |            4 |            5 |       0.753 |     0.948 |
| train_iphone  | vision-language |      23 |       0.048 |     0.002 |     0.003 |    0.046 |           15 |           13 |       0.718 |     0.922 |

### rq3_by_domain

| set           | domain   |   pairs |   drop_real |   drop_sp |   drop_sd |   gap_sp |   sig_gap_sp |   sig_gap_sd |   cons_real |   cons_sp |
|:--------------|:---------|--------:|------------:|----------:|----------:|---------:|-------------:|-------------:|------------:|----------:|
| valid_oneplus | general  |      10 |       0.039 |     0.01  |     0.004 |    0.029 |            1 |            1 |       0.65  |     0.861 |
| valid_oneplus | medical  |      25 |       0.034 |     0.004 |     0.004 |    0.031 |            6 |            5 |       0.793 |     0.946 |
| train_nokia   | general  |       9 |       0.047 |     0.003 |     0.003 |    0.045 |            8 |            8 |       0.646 |     0.875 |
| train_nokia   | medical  |      25 |       0.047 |     0.002 |     0.001 |    0.045 |           25 |           24 |       0.769 |     0.952 |
| train_iphone  | general  |       9 |       0.057 |     0.005 |     0.002 |    0.053 |            4 |            5 |       0.565 |     0.869 |
| train_iphone  | medical  |      24 |       0.041 |     0.001 |     0.002 |    0.04  |           15 |           13 |       0.79  |     0.953 |

View: point estimates only (no bootstrap); lateral views are fewer, so their pairs are noisier.

### rq3_by_view

| split   | view    |   pairs |   median_n |   drop_real |   drop_sp |   drop_sd |
|:--------|:--------|--------:|-----------:|------------:|----------:|----------:|
| train   | frontal |      33 |        848 |       0.046 |     0.002 |     0.002 |
| train   | lateral |      33 |        152 |       0.04  |    -0.004 |    -0.001 |
| valid   | frontal |      35 |        202 |       0.032 |     0.006 |     0.004 |
| valid   | lateral |       7 |         32 |      -0.017 |     0.004 |     0.014 |

## RQ4 - synthetic-to-real calibration (linear probes, usable pairs)
Target: real AUROC drop of each model-pathology pair. Leave-one-model-out: the predictor never sees the target model. Features use only digital and synthetic images (no real photo): synthetic AUROC drops, label-free instability (1 - rank consistency), original AUROC, and the model's mean embedding shift (cosine distance original vs synthetic). p_vs_constant: Wilcoxon signed-rank test of absolute errors.

### rq4_lomo_valid_oneplus

| set           |   pairs | predictor                            |   MAE |   MAE_lo |   MAE_hi |   diff_vs_uncorrected |   diff_lo |   diff_hi |   median_AE |   bias |   spearman_pred_vs_real |   p_vs_constant |
|:--------------|--------:|:-------------------------------------|------:|---------:|---------:|----------------------:|----------:|----------:|------------:|-------:|------------------------:|----------------:|
| valid_oneplus |      35 | uncorrected synthetic (photographic) | 0.036 |    0.025 |    0.049 |                 0     |     0     |     0     |       0.021 | -0.03  |                   0.075 |           0.704 |
| valid_oneplus |      35 | uncorrected synthetic (digital)      | 0.036 |    0.025 |    0.047 |                -0     |    -0.007 |     0.006 |       0.025 | -0.031 |                   0.469 |           0.368 |
| valid_oneplus |      35 | constant (mean of other models)      | 0.032 |    0.024 |    0.041 |                -0.004 |    -0.014 |     0.005 |       0.024 | -0     |                  -0.744 |         nan     |
| valid_oneplus |      35 | linear on synthetic drops            | 0.036 |    0.027 |    0.047 |                 0     |    -0.01  |     0.012 |       0.024 | -0.001 |                  -0.523 |           0.016 |
| valid_oneplus |      35 | linear on label-free instability     | 0.038 |    0.028 |    0.048 |                 0.002 |    -0.009 |     0.013 |       0.03  |  0.006 |                  -0.387 |           0.377 |
| valid_oneplus |      35 | ridge, all features                  | 0.037 |    0.028 |    0.048 |                 0.001 |    -0.01  |     0.012 |       0.028 |  0.004 |                  -0.596 |           0.073 |

### rq4_lomo_train_nokia

| set         |   pairs | predictor                            |   MAE |   MAE_lo |   MAE_hi |   diff_vs_uncorrected |   diff_lo |   diff_hi |   median_AE |   bias |   spearman_pred_vs_real |   p_vs_constant |
|:------------|--------:|:-------------------------------------|------:|---------:|---------:|----------------------:|----------:|----------:|------------:|-------:|------------------------:|----------------:|
| train_nokia |      34 | uncorrected synthetic (photographic) | 0.045 |    0.038 |    0.052 |                 0     |     0     |     0     |       0.039 | -0.045 |                   0.306 |           0     |
| train_nokia |      34 | uncorrected synthetic (digital)      | 0.045 |    0.039 |    0.052 |                 0.001 |    -0.001 |     0.002 |       0.04  | -0.045 |                   0.648 |           0     |
| train_nokia |      34 | constant (mean of other models)      | 0.018 |    0.013 |    0.022 |                -0.027 |    -0.034 |    -0.021 |       0.014 |  0     |                  -0.313 |         nan     |
| train_nokia |      34 | linear on synthetic drops            | 0.017 |    0.013 |    0.022 |                -0.027 |    -0.034 |    -0.021 |       0.017 |  0     |                   0.3   |           0.203 |
| train_nokia |      34 | linear on label-free instability     | 0.02  |    0.015 |    0.024 |                -0.025 |    -0.032 |    -0.018 |       0.018 |  0.001 |                  -0.323 |           0.427 |
| train_nokia |      34 | ridge, all features                  | 0.018 |    0.013 |    0.023 |                -0.027 |    -0.033 |    -0.021 |       0.015 |  0     |                   0.263 |           0.736 |

### rq4_lomo_train_iphone

| set          |   pairs | predictor                            |   MAE |   MAE_lo |   MAE_hi |   diff_vs_uncorrected |   diff_lo |   diff_hi |   median_AE |   bias |   spearman_pred_vs_real |   p_vs_constant |
|:-------------|--------:|:-------------------------------------|------:|---------:|---------:|----------------------:|----------:|----------:|------------:|-------:|------------------------:|----------------:|
| train_iphone |      33 | uncorrected synthetic (photographic) | 0.044 |    0.036 |    0.052 |                 0     |     0     |     0     |       0.041 | -0.044 |                   0.393 |           0     |
| train_iphone |      33 | uncorrected synthetic (digital)      | 0.044 |    0.036 |    0.052 |                 0     |    -0.003 |     0.003 |       0.042 | -0.044 |                   0.094 |           0     |
| train_iphone |      33 | constant (mean of other models)      | 0.019 |    0.014 |    0.024 |                -0.025 |    -0.033 |    -0.016 |       0.015 |  0     |                  -0.562 |         nan     |
| train_iphone |      33 | linear on synthetic drops            | 0.019 |    0.014 |    0.025 |                -0.025 |    -0.033 |    -0.016 |       0.018 |  0     |                  -0.489 |           0.321 |
| train_iphone |      33 | linear on label-free instability     | 0.02  |    0.015 |    0.027 |                -0.023 |    -0.033 |    -0.014 |       0.015 |  0.003 |                  -0.221 |           0.805 |
| train_iphone |      33 | ridge, all features                  | 0.023 |    0.017 |    0.029 |                -0.021 |    -0.031 |    -0.011 |       0.025 | -0.001 |                  -0.003 |           0.426 |

Cross-phone transfer: fitted on all valid (OnePlus, radiologist labels), applied unchanged to train sets.

### rq4_transfer_oneplus_to_train

| target       | predictor                            |   MAE |   bias |   spearman_pred_vs_real |
|:-------------|:-------------------------------------|------:|-------:|------------------------:|
| train_nokia  | linear on label-free instability     | 0.019 | -0.012 |                   0.22  |
| train_nokia  | ridge, all features                  | 0.018 | -0.011 |                   0.004 |
| train_nokia  | uncorrected synthetic (photographic) | 0.045 | -0.045 |                   0.306 |
| train_nokia  | constant (valid mean)                | 0.018 | -0.011 |                 nan     |
| train_iphone | linear on label-free instability     | 0.019 | -0.011 |                   0.383 |
| train_iphone | ridge, all features                  | 0.019 | -0.01  |                   0.253 |
| train_iphone | uncorrected synthetic (photographic) | 0.044 | -0.044 |                   0.393 |
| train_iphone | constant (valid mean)                | 0.019 | -0.01  |                 nan     |