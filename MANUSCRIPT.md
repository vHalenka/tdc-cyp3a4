# A Tsetlin machine for CYP3A4 substrate classification on the TDC scaffold split

Vojtech Halenka · 13 December 2026 · Research note

## Abstract

A GPU Tsetlin machine achieved a mean area under the receiver operating characteristic curve (AUROC) of 0.662 with a standard deviation of 0.014 on the Therapeutics Data Commons CYP3A4 substrate benchmark. It scored above three tree models in this experiment. The paired intervals for all three differences included zero.

## Study design

The [TDC benchmark](https://tdcommons.ai/benchmark/admet_group/15cyp3a4s/) supplies a fixed scaffold test set with 135 rows, 79 positive and 56 negative. We used the five default training and validation splits with seeds 1 through 5. Each seed produced a separate model. The same test set was scored five times.

Each training example was represented by a binary Morgan fingerprint of radius 2 or 3 with 1,024 or 2,048 bits. The three input options were the fingerprint alone, the fingerprint with 217 RDKit descriptors encoded using ten training quantiles each, and the combined representation after removing constant descriptor indicators. This representation draws on the [TM-QSAR benchmark](https://github.com/PaulC61/TM-QSAR-Benchmark). We used the supplied structures without an additional standardization step.

The TMU Tensor classifier used fuzzy matching with two allowed literal failures and at most 32 included literals per clause. The grid combined 100 or 400 clauses per class, thresholds of 50 or 200, and specificity of 3 or 10. Each fit ran for 15 epochs. Within each split we selected the highest validation AUROC and fitted the selected configuration again on the training portion alone. We ranked test rows by the difference between the positive and negative class sums.

Training used one NVIDIA H100 80 GB per job. The median configuration had an estimated 1,277,600 literal automata across two classes, counting both polarities of each input and excluding clause weights. The [run records](results/cyp3a4_substrate_carbonmangels_tm_runs.json) give settings and timings.

## Results

| Seed | Test AUROC |
|---|---:|
| 1 | 0.6675 |
| 2 | 0.6462 |
| 3 | 0.6618 |
| 4 | 0.6490 |
| 5 | 0.6864 |

PyTDC 1.1.15 rounded individual scores to three decimals before aggregation. The standard deviation across splits measures variation conditional on the fixed test set.

| Model | Mean AUROC ± SD | TM minus control, paired 95% interval |
|---|---:|---:|
| Tsetlin machine | 0.662 ± 0.014 | — |
| Random forest | 0.636 ± 0.023 | −0.012 to +0.066 |
| XGBoost | 0.635 ± 0.034 | −0.015 to +0.070 |
| LightGBM | 0.627 ± 0.018 | −0.007 to +0.077 |

Tree controls used the same candidate inputs with two settings per model and 300 trees. The TM had a larger search budget. A stratified bootstrap of 20,000 test samples gave a 95% percentile interval of 0.578 to 0.744 for the mean TM AUROC. Each draw used the same resampled rows across models and splits.

## Limitations

We highlighted this task after examining 11 ADMET tasks. A subsequent search including MACCS keys gave 0.661 ± 0.012. Omitting both occurrences of one repeated test string gave 0.659 for the original model. These checks are exploratory. Dependence between related compounds and selection across tasks are outside the bootstrap calculation. The observed advantage requires independent confirmation.
