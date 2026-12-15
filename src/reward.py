"""Reward of an action (primary, leaf) on one record.

total = R_geom + Rangle                    (use_geom=False: R_geom only logged, not added)
  R_geom : blind-zone penalty of the pair (times GEOM_SCALE = 1). q = (primary_dist - b - tdoa) / b (b = |leaf - primary|, q ~ cos of the
           angle between the pair line and the tag), th = 1 - GEOM_EPS / b:
           0 if |q| <= th (circles intersect with margin > GEOM_EPS), -(|q| - th) / (1 - th) if th < |q| <= 1,
           -1 if |q| > 1 (no intersection). 0 if the leaf has no TDoA.
  Rangle : azimuth error e of the estimate (rangle): 1 - e / BETA if e <= BETA; beyond, linear 0 -> -0.25 at 10 deg
           -> -1 at 30 deg (settings.ANGLE_KNEES), -1 beyond 30 deg
primary fail -> PRIMARY_FAIL (-2.5)
leaf fail (no TDoA of the leaf, so no R_geom):
  some other leaf of the primary works -> LEAF_FAIL (-2.0, = the worst success)
  no leaf works                        -> PRIMARY_FAIL (-2.5)       (the primary itself was a bad choice)

use_best=True (paper version, ablation: train.py --best) adds Rbest:
  Rbest  : -(1 - best / BETA) if the action is not within BETA but the best leaf (same primary) is, else 0
           (best = azimuth error of the best leaf of the same primary on the same record)
  leaf fail: best <= BETA -> Rbest; best > BETA -> Rangle(best); no leaf works -> -1
Rbest is off by default: with --all-leaves every leaf of the primary is learned on the same record anyway, Rbest depends
on which leaf happened to work on the drawn record (unknown when acting), and C vs C_nobest (10 seeds) showed no
difference (docs/training_changes_vs_paper.md).
"""
import numpy as np

from settings import ANCHOR_POSITIONS, ANCHORS, ANGLE_KNEES, BETA, GEOM_EPS, GEOM_SCALE, LEAF_FAIL, PRIMARY_FAIL
from utils import azimuth_error, estimate_position_for_action, extract_ranging


def rangle(err):
    """Rangle of an azimuth error (deg): 1 - err / BETA up to BETA, then piecewise linear through ANGLE_KNEES, -1 beyond."""
    if err <= BETA:
        return 1.0 - err / BETA
    x0, y0 = BETA, 0.0
    for x1, y1 in ANGLE_KNEES:
        if err <= x1:
            return y0 + (y1 - y0) * (err - x0) / (x1 - x0)
        x0, y0 = x1, y1
    return -1.0


def calc_geom(record, primary, leaf):
    ranging = extract_ranging(record, primary, leaf)
    if ranging is None:
        return 0.0
    primary_dist, tdoa = ranging
    b = float(np.linalg.norm(np.subtract(ANCHOR_POSITIONS[leaf], ANCHOR_POSITIONS[primary])))
    q = abs((primary_dist - b - tdoa) / b)
    th = 1.0 - GEOM_EPS / b
    if q <= th:
        return 0.0
    return -GEOM_SCALE * min(1.0, (q - th) / (1.0 - th))


def leaf_estimates(record, primary, start=None):
    """{leaf: (pos, fail)} for every leaf of this primary on this record (start: fallback of the solver start)."""
    return {leaf: estimate_position_for_action(record, primary, leaf, start) for leaf in ANCHORS if leaf != primary}


def best_leaf_error(record, estimates):
    """Smallest azimuth error over the leaf estimates of one primary (inf if none works)."""
    errs = [azimuth_error(pos, record['position']) for pos, _ in estimates.values() if pos is not None]
    return min(errs, default=float('inf'))


def get_reward(record, action, estimates, use_geom=True, use_best=False):
    """estimates: leaf_estimates(record, primary, start) of the env; the action's own
    estimate is estimates[leaf], the others tell whether any leaf works (and give Rbest if use_best)."""
    primary, leaf = action
    est_pos, fail = estimates[leaf]
    true_pos = record['position']
    R_geom = calc_geom(record, primary, leaf)
    g = R_geom if use_geom else 0.0
    best = None

    def out(total, case, Rangle=0.0, Rbest=0.0):
        return total, {'case': case, 'Rangle': Rangle, 'Rbest': Rbest, 'R_geom': R_geom, 'best_leaf_err': best}

    if fail == 'primary':
        return out(PRIMARY_FAIL, 'primary_fail')

    best = best_leaf_error(record, estimates)
    Rbest_if_missed = -(1.0 - best / BETA) if best <= BETA and use_best else 0.0

    if est_pos is None:                                   # leaf fail (no TDoA of this leaf -> R_geom = 0)
        if best == float('inf'):
            return out(PRIMARY_FAIL, 'leaf_no_best')
        if not use_best:
            return out(LEAF_FAIL, 'leaf_fail')
        if best <= BETA:                                  # a leaf within BETA was missed
            return out(Rbest_if_missed, 'leaf_fail', Rbest=Rbest_if_missed)
        r = rangle(best)                                  # no leaf within BETA: the Rangle of the best leaf (<= 0)
        return out(r, 'leaf_fail', Rbest=r)

    err = azimuth_error(est_pos, true_pos)
    if err <= BETA:
        Rangle, Rbest = 1.0 - err / BETA, 0.0
    else:
        Rangle, Rbest = rangle(err), Rbest_if_missed
    return out(g + Rangle + Rbest, 'success', Rangle, Rbest)
