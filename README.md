# Tsetlin machine on TDC CYP3A4 substrate

[Research note](MANUSCRIPT.md) · [TDC benchmark](https://tdcommons.ai/benchmark/admet_group/15cyp3a4s/)

The five archived prediction vectors reproduce **0.662 ± 0.014 AUROC**. No test labels or raw TDC datasets are distributed here. Run commands from the repository root.

## Verify the archived scores

Use a clean Python 3.13 environment. PyTDC is installed separately because its published dependency pins differ from this environment. The first evaluation uses TDC's own data loader.

```sh
python -m pip install -r admet_benchmark/requirements.txt
python -m pip install --no-deps PyTDC==1.1.15
python admet_benchmark/evaluate_gpu.py --datasets cyp3a4_substrate_carbonmangels --predictions results
python admet_benchmark/check_scores.py
```

## Repeat the experiment

Generate the inputs on the evaluation host. The exporter stores training and validation labels with numeric matrices for each split. Test labels stay on the evaluation host.

```sh
python admet_benchmark/export_gpu.py --datasets cyp3a4_substrate_carbonmangels --output input
```

Use the input directory and scripts on a Linux CUDA host with Python 3.10, an NVIDIA H100 80 GB, CUDA toolkit, compiler and PyCUDA. The original runs used one GPU each. GPU scheduling and library versions can affect retraining.

```sh
python -m pip install numpy scipy scikit-learn pycuda
python -m pip install -e ./runtime
python admet_benchmark/remote_tm.py --dataset cyp3a4_substrate_carbonmangels --input input --output repeat
```

Return the repeat directory to the evaluation host. Score the new predictions and run the reference tree models.

```sh
python admet_benchmark/evaluate_gpu.py --datasets cyp3a4_substrate_carbonmangels --predictions repeat
python admet_benchmark/run.py --datasets cyp3a4_substrate_carbonmangels --models rf xgb lgbm --output controls
```

The TMU implementation derives from [CAIR TMU](https://github.com/cair/tmu). The [reduced runtime](runtime) includes the [original MIT license](runtime/LICENSE). The classifier source matches the study snapshot. A local CPU smoke test passed. The packaged CUDA training path has not been retested on an H100. The archived scores can be verified independently of the runtime.
