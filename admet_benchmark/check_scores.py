"""Independent numerical check of the published five-seed AUROC and interval."""
from pathlib import Path
import csv
import json

import numpy as np
from sklearn.metrics import roc_auc_score


def main():
    name = 'cyp3a4_substrate_carbonmangels'
    root = Path(__file__).resolve().parent
    with (root / 'data' / 'admet_group' / name / 'test.csv').open() as stream:
        y = np.array([float(row['Y']) for row in csv.DictReader(stream)])
    results = root.parent / 'results'
    predictions = []
    for seed in range(1, 6):
        with np.load(results / f'{name}_{seed}_tm.npz', allow_pickle=False) as archive:
            predictions.append(archive['prediction'].astype(float))
    scores = np.array(predictions)
    if scores.shape != (5, 135) or not np.isfinite(scores).all():
        raise ValueError('Unexpected test predictions')
    auc = np.array([roc_auc_score(y, p) for p in scores])
    rounded = auc.round(3)
    summary = np.round([rounded.mean(), rounded.std()], 3).tolist()
    expected = json.loads((results / f'{name}_tm_tdc.json').read_text())[name]
    if summary != expected:
        raise ValueError((summary, expected))
    print('Per-seed AUROC', auc)
    print('TDC mean and SD', summary)
    pos, neg = scores[:, y == 1], scores[:, y == 0]
    a, b = pos.shape[1], neg.shape[1]
    differences = pos[:, :, None] - neg[:, None, :]
    concordance = ((differences > 0) + 0.5 * (differences == 0)).mean(axis=0)
    np.testing.assert_allclose(concordance.mean(), auc.mean())
    rng = np.random.default_rng(20261212)
    left = rng.multinomial(a, np.full(a, 1/a), size=20000)
    right = rng.multinomial(b, np.full(b, 1/b), size=20000)
    draws = ((left @ concordance) * right).sum(axis=1) / (a*b)
    print('Stratified percentile interval', np.quantile(draws, [0.025, 0.975]))


if __name__ == '__main__':
    main()
