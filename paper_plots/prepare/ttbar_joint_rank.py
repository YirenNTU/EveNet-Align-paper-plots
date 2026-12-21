"""Equal-weight checkpoint selection on the 30% split. No evaluation metrics."""
import numpy as np

RULE = {
    "criterion": "minimum_mean_rank",
    "rank_weights": {"fpd": 0.5, "score_pct": 0.5},
    "component_ties": "average",
    "tie": "earliest step or completed epoch",
    "step_zero": "reference only",
    "fpd_events": 16903,
    "unfolding_events": 11596,
}
RANK_COLS = ['rank_fpd', 'rank_unfold', 'mean_rank', 'joint_rank']


def rank_candidates(table):
    """Rank FPD ascending and the unfolding improvement descending within each arm."""
    if (table.empty or table.duplicated(['arm', 'step']).any() or table.arm.isna().any()
            or not (table.step > 0).all() or not (table.fpd >= 0).all()
            or not np.isfinite(table[['fpd', 'score_pct']]).all().all()):
        raise ValueError('Invalid selection grid or metrics')
    rows = table.copy()
    groups = rows.groupby('arm')
    rows['rank_fpd'] = groups.fpd.rank(method='average')
    rows['rank_unfold'] = groups.score_pct.rank(method='average', ascending=False)
    rows['mean_rank'] = (rows.rank_fpd + rows.rank_unfold) / 2
    rows['joint_rank'] = rows.groupby('arm').mean_rank.rank(method='min').astype(int)
    first = rows.loc[rows.joint_rank == 1].groupby('arm', sort=False).step.min()
    return rows, {k: int(s) for k, s in first.items()}


def checked_scan(saved, medians, lock):
    """Reconstruct both ranks and reconcile unfolded scores with the saved bin errors."""
    if any(lock.get(k) != v for k, v in RULE.items()):
        raise ValueError('Unexpected selection rule')
    saved = saved.sort_index()
    medians = medians.sort_index()
    if not saved.index.equals(medians.index):
        raise ValueError('Selection grid and bins disagree')
    np.testing.assert_allclose(saved[medians.columns], medians, atol=1e-9, rtol=0)
    ranked, winners = rank_candidates(saved.reset_index())
    np.testing.assert_array_equal(ranked[RANK_COLS], saved[RANK_COLS])
    if winners != lock['winners']:
        raise ValueError('Checkpoint does not minimize the mean rank')
    return saved
