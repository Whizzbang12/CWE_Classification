# Result tables (controlled experiments)

Mean ± sample standard deviation over 5 seeds. A single number is one run. Differences are `a minus b` with 95% paired project bootstrap intervals.

## RQ1 and RQ2: main split, CodeBERT, test set

### All methods

| Method | Labels | macro f1 | rare f1 | common f1 |
|---|---|---|---|---|
| Short supervised | 5% | 0.005 ± 0.002 | 0.001 ± 0.001 | 0.010 ± 0.004 |
| Short supervised | 10% | 0.009 ± 0.004 | 0.001 ± 0.002 | 0.018 ± 0.009 |
| Short supervised | 25% | 0.017 ± 0.005 | 0.002 ± 0.001 | 0.033 ± 0.009 |
| Step-matched supervised | 5% | 0.018 ± 0.004 | 0.001 ± 0.002 | 0.035 ± 0.006 |
| Step-matched supervised | 10% | 0.025 ± 0.006 | 0.001 ± 0.001 | 0.050 ± 0.013 |
| Step-matched supervised | 25% | 0.026 ± 0.004 | 0.003 ± 0.002 | 0.049 ± 0.008 |
| SSL standard | 5% | 0.002 ± 0.001 | 0.000 ± 0.000 | 0.003 ± 0.001 |
| SSL standard | 10% | 0.006 ± 0.005 | 0.000 ± 0.000 | 0.012 ± 0.010 |
| SSL standard | 25% | 0.018 ± 0.006 | 0.002 ± 0.002 | 0.034 ± 0.011 |
| SSL class-aware | 5% | 0.003 ± 0.001 | 0.000 ± 0.001 | 0.006 ± 0.002 |
| SSL class-aware | 10% | 0.007 ± 0.002 | 0.002 ± 0.004 | 0.011 ± 0.006 |
| SSL class-aware | 25% | 0.018 ± 0.006 | 0.003 ± 0.002 | 0.034 ± 0.011 |
| SSL long teacher | 5% | 0.011 ± 0.004 | 0.001 ± 0.001 | 0.021 ± 0.007 |
| SSL long teacher | 10% | 0.017 ± 0.006 | 0.003 ± 0.004 | 0.032 ± 0.012 |
| SSL long teacher | 25% | 0.020 ± 0.005 | 0.002 ± 0.002 | 0.038 ± 0.009 |
| SSL mixed pool | 5% | 0.006 ± 0.002 | 0.003 ± 0.005 | 0.008 ± 0.003 |
| SSL mixed pool | 10% | 0.013 ± 0.005 | 0.001 ± 0.001 | 0.024 ± 0.010 |
| SSL mixed pool | 25% | 0.026 ± 0.006 | 0.001 ± 0.003 | 0.051 ± 0.012 |
| All labels | all | 0.024 | 0.003 | 0.046 |

### Primary comparison: standard SSL minus step-matched supervised

| Labels | macro F1 | rare F1 | common F1 |
|---|---|---|---|
| 5% | -0.0163 [-0.0227, -0.0143] | -0.0011 [-0.0055, +0.0002] | -0.0320 [-0.0365, -0.0244] |
| 10% | -0.0188 [-0.0254, -0.0149] | -0.0002 [-0.0035, +0.0007] | -0.0379 [-0.0441, -0.0256] |
| 25% | -0.0078 [-0.0128, -0.0040] | -0.0007 [-0.0037, +0.0031] | -0.0150 [-0.0216, -0.0067] |
| mean of budgets | -0.0143 [-0.0195, -0.0116] | -0.0007 [-0.0027, +0.0004] | -0.0283 [-0.0328, -0.0201] |

### Secondary comparisons, mean of the 3 budgets

| a − b | macro F1 | rare F1 |
|---|---|---|
| SSL standard − Short supervised | -0.0020 [-0.0048, -0.0006] | -0.0001 [-0.0007, +0.0015] |
| Step-matched supervised − Short supervised | +0.0123 [+0.0087, +0.0170] | +0.0006 [+0.0001, +0.0027] |
| SSL class-aware − Step-matched supervised | -0.0135 [-0.0181, -0.0100] | +0.0002 [-0.0014, +0.0028] |
| SSL class-aware − SSL standard | +0.0008 [-0.0009, +0.0040] | +0.0009 [-0.0004, +0.0042] |
| SSL long teacher − Step-matched supervised | -0.0069 [-0.0113, -0.0053] | +0.0003 [-0.0022, +0.0013] |
| SSL long teacher − SSL standard | +0.0074 [+0.0049, +0.0100] | +0.0010 [-0.0011, +0.0020] |
| SSL mixed pool − Step-matched supervised | -0.0081 [-0.0126, -0.0050] | +0.0001 [-0.0025, +0.0022] |
| SSL mixed pool − SSL standard | +0.0062 [+0.0049, +0.0088] | +0.0008 [-0.0007, +0.0028] |
| MoEVD router (adapted) − Short supervised | -0.0072 [-0.0098, -0.0058] | +0.0007 [+0.0000, +0.0019] |

## Other models

### UniXcoder

| Method | Labels | macro f1 | rare f1 | common f1 |
|---|---|---|---|---|
| Short supervised | 5% | 0.016 ± 0.004 | 0.003 ± 0.002 | 0.030 ± 0.008 |
| Short supervised | 10% | 0.018 ± 0.005 | 0.003 ± 0.003 | 0.034 ± 0.010 |
| Short supervised | 25% | 0.026 ± 0.003 | 0.006 ± 0.005 | 0.047 ± 0.005 |
| Step-matched supervised | 5% | 0.021 ± 0.003 | 0.000 ± 0.001 | 0.043 ± 0.006 |
| Step-matched supervised | 10% | 0.027 ± 0.003 | 0.005 ± 0.009 | 0.049 ± 0.004 |
| Step-matched supervised | 25% | 0.030 ± 0.005 | 0.006 ± 0.006 | 0.055 ± 0.014 |
| SSL standard | 5% | 0.013 ± 0.003 | 0.002 ± 0.002 | 0.024 ± 0.008 |
| SSL standard | 10% | 0.019 ± 0.008 | 0.008 ± 0.013 | 0.029 ± 0.008 |
| SSL standard | 25% | 0.025 ± 0.003 | 0.003 ± 0.004 | 0.047 ± 0.010 |
| All labels | all | 0.022 | 0.004 | 0.041 |

### MoEVD router and Qwen2.5-Coder-7B

| Method | Labels | macro f1 | rare f1 | common f1 |
|---|---|---|---|---|
| MoEVD router (adapted) | 5% | 0.002 ± 0.001 | 0.000 ± 0.001 | 0.004 ± 0.003 |
| MoEVD router (adapted) | 10% | 0.002 ± 0.001 | 0.001 ± 0.001 | 0.003 ± 0.002 |
| MoEVD router (adapted) | 25% | 0.006 ± 0.002 | 0.004 ± 0.004 | 0.008 ± 0.003 |
| MoEVD router (adapted) | all | 0.016 | 0.010 | 0.022 |
| Qwen zero-shot | no training | 0.011 | 0.013 | 0.008 |
| Qwen 5-shot | 5 examples from the 5% set | 0.011 | 0.002 | 0.020 |

## Confirmation: second split and other labeling rule

### Second split (seed 2026)

| Method | Labels | macro f1 | rare f1 | common f1 |
|---|---|---|---|---|
| Short supervised | 5% | 0.005 ± 0.004 | 0.001 ± 0.001 | 0.008 ± 0.006 |
| Short supervised | 10% | 0.008 ± 0.005 | 0.002 ± 0.003 | 0.013 ± 0.008 |
| Short supervised | 25% | 0.014 ± 0.005 | 0.008 ± 0.008 | 0.019 ± 0.009 |
| Step-matched supervised | 5% | 0.016 ± 0.002 | 0.001 ± 0.001 | 0.028 ± 0.004 |
| Step-matched supervised | 10% | 0.017 ± 0.003 | 0.002 ± 0.002 | 0.029 ± 0.004 |
| Step-matched supervised | 25% | 0.022 ± 0.006 | 0.012 ± 0.008 | 0.031 ± 0.008 |
| SSL standard | 5% | 0.002 ± 0.002 | 0.001 ± 0.001 | 0.003 ± 0.003 |
| SSL standard | 10% | 0.005 ± 0.005 | 0.002 ± 0.002 | 0.008 ± 0.009 |
| SSL standard | 25% | 0.014 ± 0.008 | 0.009 ± 0.010 | 0.019 ± 0.007 |
| SSL long teacher | 5% | 0.010 ± 0.003 | 0.000 ± 0.001 | 0.017 ± 0.005 |
| SSL long teacher | 10% | 0.012 ± 0.005 | 0.005 ± 0.003 | 0.018 ± 0.007 |
| SSL long teacher | 25% | 0.019 ± 0.007 | 0.012 ± 0.009 | 0.025 ± 0.007 |
| All labels | all | 0.029 | 0.020 | 0.036 |

### Single-label rule (functions with exactly one CWE)

| Method | Labels | macro f1 | rare f1 | common f1 |
|---|---|---|---|---|
| Short supervised | 5% | 0.010 ± 0.008 | 0.003 ± 0.005 | 0.016 ± 0.014 |
| Short supervised | 10% | 0.014 ± 0.007 | 0.001 ± 0.002 | 0.025 ± 0.011 |
| Short supervised | 25% | 0.027 ± 0.006 | 0.011 ± 0.006 | 0.042 ± 0.011 |
| Step-matched supervised | 5% | 0.028 ± 0.015 | 0.019 ± 0.039 | 0.035 ± 0.015 |
| Step-matched supervised | 10% | 0.033 ± 0.005 | 0.017 ± 0.014 | 0.047 ± 0.008 |
| Step-matched supervised | 25% | 0.033 ± 0.004 | 0.010 ± 0.005 | 0.052 ± 0.005 |
| SSL standard | 5% | 0.004 ± 0.002 | 0.001 ± 0.002 | 0.006 ± 0.004 |
| SSL standard | 10% | 0.006 ± 0.003 | 0.002 ± 0.002 | 0.010 ± 0.004 |
| SSL standard | 25% | 0.027 ± 0.012 | 0.013 ± 0.009 | 0.040 ± 0.017 |

### Standard SSL minus step-matched supervised, mean of budgets

| Setting | macro F1 | rare F1 |
|---|---|---|
| Main split, CodeBERT | -0.0143 [-0.0195, -0.0116] | -0.0007 [-0.0027, +0.0004] |
| Main split, UniXcoder | -0.0072 [-0.0121, -0.0053] | +0.0006 [-0.0024, +0.0019] |
| Second split | -0.0111 [-0.0161, -0.0088] | -0.0012 [-0.0042, +0.0035] |
| Single-label rule | -0.0188 [-0.0278, -0.0134] | -0.0105 [-0.0265, -0.0014] |

## Parent-level classes (test set)

### MITRE pillar level

| Method | Labels | macro f1 | accuracy |
|---|---|---|---|
| Short supervised | 5% | 0.080 ± 0.010 | 0.285 ± 0.050 |
| Short supervised | 10% | 0.103 ± 0.008 | 0.271 ± 0.078 |
| Short supervised | 25% | 0.120 ± 0.028 | 0.289 ± 0.076 |
| Step-matched supervised | 5% | 0.110 ± 0.005 | 0.348 ± 0.056 |
| Step-matched supervised | 10% | 0.125 ± 0.020 | 0.342 ± 0.041 |
| Step-matched supervised | 25% | 0.127 ± 0.014 | 0.335 ± 0.031 |
| SSL standard | 5% | 0.064 ± 0.015 | 0.237 ± 0.094 |
| SSL standard | 10% | 0.085 ± 0.037 | 0.252 ± 0.122 |
| SSL standard | 25% | 0.127 ± 0.027 | 0.315 ± 0.054 |
| SSL long teacher | 5% | 0.098 ± 0.006 | 0.310 ± 0.054 |
| SSL long teacher | 10% | 0.112 ± 0.019 | 0.269 ± 0.064 |
| SSL long teacher | 25% | 0.125 ± 0.022 | 0.328 ± 0.059 |

Standard SSL minus step-matched supervised, macro F1, mean of budgets: -0.0288 [-0.0378, -0.0202]

### View 1003 level

| Method | Labels | macro f1 | accuracy |
|---|---|---|---|
| Short supervised | 5% | 0.015 ± 0.005 | 0.053 ± 0.043 |
| Short supervised | 10% | 0.025 ± 0.006 | 0.057 ± 0.036 |
| Short supervised | 25% | 0.034 ± 0.006 | 0.075 ± 0.033 |
| Step-matched supervised | 5% | 0.037 ± 0.008 | 0.147 ± 0.020 |
| Step-matched supervised | 10% | 0.046 ± 0.011 | 0.150 ± 0.040 |
| Step-matched supervised | 25% | 0.047 ± 0.002 | 0.152 ± 0.056 |
| SSL standard | 5% | 0.008 ± 0.006 | 0.031 ± 0.032 |
| SSL standard | 10% | 0.018 ± 0.011 | 0.041 ± 0.020 |
| SSL standard | 25% | 0.036 ± 0.007 | 0.125 ± 0.046 |
| SSL long teacher | 5% | 0.026 ± 0.008 | 0.063 ± 0.036 |
| SSL long teacher | 10% | 0.035 ± 0.010 | 0.065 ± 0.030 |
| SSL long teacher | 25% | 0.042 ± 0.008 | 0.156 ± 0.056 |

Standard SSL minus step-matched supervised, macro F1, mean of budgets: -0.0220 [-0.0326, -0.0161]

## RQ3: external datasets (main split models, no tuning)

### bigvul

| Subset | Method | macro 5% | macro 10% | macro 25% | rare 25% |
|---|---|---|---|---|---|
| exact copies removed | Short supervised | 0.007 ± 0.004 | 0.016 ± 0.006 | 0.025 ± 0.005 | 0.011 ± 0.010 |
| exact copies removed | Step-matched supervised | 0.025 ± 0.006 | 0.027 ± 0.010 | 0.040 ± 0.016 | 0.034 ± 0.034 |
| exact copies removed | SSL standard | 0.004 ± 0.002 | 0.005 ± 0.002 | 0.024 ± 0.008 | 0.015 ± 0.020 |
| unseen in training projects | Short supervised | 0.007 ± 0.008 | 0.006 ± 0.004 | 0.014 ± 0.003 | 0.000 ± 0.000 |
| unseen in training projects | Step-matched supervised | 0.013 ± 0.005 | 0.013 ± 0.006 | 0.015 ± 0.004 | 0.000 ± 0.000 |
| unseen in training projects | SSL standard | 0.001 ± 0.001 | 0.003 ± 0.003 | 0.012 ± 0.005 | 0.007 ± 0.016 |
| unseen in training and validation projects | Short supervised | 0.005 ± 0.004 | 0.006 ± 0.004 | 0.011 ± 0.005 | 0.000 ± 0.000 |
| unseen in training and validation projects | Step-matched supervised | 0.010 ± 0.005 | 0.012 ± 0.007 | 0.015 ± 0.004 | 0.000 ± 0.000 |
| unseen in training and validation projects | SSL standard | 0.001 ± 0.001 | 0.003 ± 0.003 | 0.012 ± 0.004 | 0.007 ± 0.016 |
| strict | Short supervised | 0.005 ± 0.004 | 0.006 ± 0.004 | 0.012 ± 0.006 | 0.000 ± 0.000 |
| strict | Step-matched supervised | 0.011 ± 0.005 | 0.013 ± 0.006 | 0.015 ± 0.004 | 0.000 ± 0.000 |
| strict | SSL standard | 0.001 ± 0.001 | 0.003 ± 0.003 | 0.012 ± 0.005 | 0.007 ± 0.016 |

Standard SSL minus step-matched supervised, mean of budgets:

| Subset | macro F1 | rare F1 |
|---|---|---|
| exact copies removed | -0.0199 [-0.0413, -0.0106] | -0.0152 [-0.0345, -0.0004] |
| unseen projects | -0.0071 [-0.0283, -0.0049] | +0.0021 [-0.0008, +0.0037] |
| strict | -0.0075 [-0.0303, -0.0052] | +0.0021 [-0.0010, +0.0037] |

### megavul

| Subset | Method | macro 5% | macro 10% | macro 25% | rare 25% |
|---|---|---|---|---|---|
| exact copies removed | Short supervised | 0.008 ± 0.004 | 0.017 ± 0.002 | 0.035 ± 0.009 | 0.029 ± 0.012 |
| exact copies removed | Step-matched supervised | 0.029 ± 0.003 | 0.041 ± 0.006 | 0.061 ± 0.006 | 0.052 ± 0.005 |
| exact copies removed | SSL standard | 0.005 ± 0.001 | 0.012 ± 0.006 | 0.042 ± 0.007 | 0.036 ± 0.010 |
| unseen in training projects | Short supervised | 0.006 ± 0.003 | 0.009 ± 0.002 | 0.019 ± 0.006 | 0.016 ± 0.009 |
| unseen in training projects | Step-matched supervised | 0.016 ± 0.003 | 0.019 ± 0.005 | 0.029 ± 0.003 | 0.020 ± 0.003 |
| unseen in training projects | SSL standard | 0.003 ± 0.001 | 0.007 ± 0.005 | 0.024 ± 0.004 | 0.021 ± 0.006 |
| unseen in training and validation projects | Short supervised | 0.007 ± 0.004 | 0.009 ± 0.003 | 0.020 ± 0.006 | 0.018 ± 0.009 |
| unseen in training and validation projects | Step-matched supervised | 0.017 ± 0.003 | 0.021 ± 0.006 | 0.031 ± 0.004 | 0.023 ± 0.004 |
| unseen in training and validation projects | SSL standard | 0.003 ± 0.001 | 0.007 ± 0.005 | 0.026 ± 0.004 | 0.024 ± 0.006 |
| strict | Short supervised | 0.006 ± 0.003 | 0.008 ± 0.002 | 0.018 ± 0.004 | 0.014 ± 0.007 |
| strict | Step-matched supervised | 0.016 ± 0.002 | 0.020 ± 0.005 | 0.028 ± 0.005 | 0.018 ± 0.006 |
| strict | SSL standard | 0.003 ± 0.002 | 0.006 ± 0.005 | 0.024 ± 0.003 | 0.022 ± 0.007 |

Standard SSL minus step-matched supervised, mean of budgets:

| Subset | macro F1 | rare F1 |
|---|---|---|
| exact copies removed | -0.0242 [-0.0295, -0.0182] | -0.0142 [-0.0198, -0.0070] |
| unseen projects | -0.0110 [-0.0146, -0.0086] | -0.0008 [-0.0039, +0.0023] |
| strict | -0.0099 [-0.0133, -0.0079] | +0.0009 [-0.0018, +0.0032] |

## Budget-sized validation set for the checkpoint choice

### CodeBERT, checkpoint chosen with the small validation set

| Method | Labels | macro f1 | rare f1 | common f1 |
|---|---|---|---|---|
| Short supervised | 5% | 0.005 ± 0.002 | 0.001 ± 0.001 | 0.009 ± 0.004 |
| Short supervised | 10% | 0.010 ± 0.004 | 0.001 ± 0.002 | 0.018 ± 0.007 |
| Short supervised | 25% | 0.017 ± 0.004 | 0.002 ± 0.001 | 0.032 ± 0.007 |
| Step-matched supervised | 5% | 0.016 ± 0.005 | 0.001 ± 0.001 | 0.031 ± 0.009 |
| Step-matched supervised | 10% | 0.023 ± 0.005 | 0.001 ± 0.001 | 0.046 ± 0.011 |
| Step-matched supervised | 25% | 0.025 ± 0.003 | 0.002 ± 0.002 | 0.049 ± 0.007 |
| SSL standard | 5% | 0.002 ± 0.001 | 0.000 ± 0.000 | 0.003 ± 0.001 |
| SSL standard | 10% | 0.005 ± 0.004 | 0.000 ± 0.000 | 0.011 ± 0.008 |
| SSL standard | 25% | 0.016 ± 0.003 | 0.002 ± 0.001 | 0.030 ± 0.006 |

Standard SSL minus step-matched supervised, mean of budgets: macro F1 -0.0136 [-0.0187, -0.0109], rare F1 -0.0005 [-0.0024, +0.0008]

## Chance reference (predictions that ignore the code)

| Set | Level | Reference | macro F1 | rare F1 |
|---|---|---|---|---|
| eval_test | fine | uniform random | 0.0084 | 0.0047 |
| eval_test | fine | training-frequency random | 0.0126 | 0.0015 |
| eval_test | fine | always CWE-787 | 0.0015 | 0.0000 |
| eval_test | pillar | uniform random | 0.0971 | - |
| eval_test | pillar | training-frequency random | 0.1034 | - |
| eval_test | pillar | always CWE-787 | 0.0802 | - |
| eval_test | view_1003 | uniform random | 0.0219 | - |
| eval_test | view_1003 | training-frequency random | 0.0309 | - |
| eval_test | view_1003 | always CWE-787 | 0.0211 | - |
| bigvul:eval_original | fine | uniform random | 0.0071 | 0.0030 |
| bigvul:eval_original | fine | training-frequency random | 0.0128 | 0.0014 |
| bigvul:eval_original | fine | always CWE-787 | 0.0009 | 0.0000 |
| bigvul:eval_strict | fine | uniform random | 0.0075 | 0.0031 |
| bigvul:eval_strict | fine | training-frequency random | 0.0134 | 0.0011 |
| bigvul:eval_strict | fine | always CWE-787 | 0.0010 | 0.0000 |
| megavul:eval_original | fine | uniform random | 0.0079 | 0.0041 |
| megavul:eval_original | fine | training-frequency random | 0.0122 | 0.0020 |
| megavul:eval_original | fine | always CWE-787 | 0.0022 | 0.0000 |
| megavul:eval_strict | fine | uniform random | 0.0087 | 0.0049 |
| megavul:eval_strict | fine | training-frequency random | 0.0128 | 0.0020 |
| megavul:eval_strict | fine | always CWE-787 | 0.0019 | 0.0000 |
