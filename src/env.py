import math
import random

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from data_loader import load_locations
from reward import get_reward, leaf_estimates
from settings import ANCHOR_DROP_PROB, ANCHOR_POSITIONS, ANCHORS, C, DATA_DIR, DWT_TIME_UNIT, FAIL_MEMORY, LOCATIONS, PRIMARY_FAIL, UINT32
from utils import calc_azimuth, estimate_position_for_action, tdoa

# state = scalars (9) + 6 anchors x 4 slots (24) = 33
#   scalars: [sin az, cos az, distance_m / POS_SCALE (none -> -1), one-hot primary (6, last)]
#     az: azimuth of the previous estimate (unknown -> sin = cos = 0); distance_m of the record (DS-TWR distance of the primary)
#   primary slots: [1, Ra, Ra + Da, Ra + Da + Rb] / TS_SCALE (+ 1 except the first)
#   leaf slots: t2, t5, t8, t11 relative to the first non-zero, / TS_SCALE + 1   (t5 - t2 ~ Ra, t8 - t5 ~ Da)
#   empty slot -> -1
#   fail_memory=True: 5th slot per anchor (state 9 + 6 x 5 = 39) = recent primary failure of that anchor,
#     max(0, 1 - (t - t_fail) / FAIL_MEMORY) (t: step of the episode, t_fail: last step it failed as primary; never: 0)
#   fail_mode='all' (--fail-memory-all): the 5th slot = recent failure of the anchor as primary OR as leaf,
#     -max(0, 1 - (t - t_fail) / FAIL_MEMORY) (-1 at the failure, back to 0 over FAIL_MEMORY steps; never: 0).
#     Primary failed: only the primary is marked (its leaves could not work). Primary worked: the primary is cleared
#     (0) and every other anchor is marked if it gave no TDoA in the record (missing, or [t2, 0, t8, 0]), cleared if
#     it gave one.
N_ONEHOT = 6
N_SCALAR = 3 + N_ONEHOT
N_SLOT = 4
STATE_DIM = N_SCALAR + N_SLOT * len(ANCHORS)
EMPTY = -1.0
TS_SCALE = 1e7
# resid_state=True (--resid-state): 7 slots per anchor instead of 4 (state 9 + 6 x 7 = 51, 57 with fail memory)
#   leaf: residuals of the overheard intervals vs the reply delays reported by the primary [Ra, Da, Rb, Db, D2b],
#     r1 = (t5 - t2) - Db, r2 = (t8 - t5) - Da, r3 = (t11 - t8) - D2b   (ticks -> m, / RESID_SCALE; missing -> 0)
#     ideal: r1 = r3 = (d_PT + d_TL - d_PL) / c, r2 = (d_PT + d_PL - d_TL) / c  ->  (r1 - r2) / 2 = TDoA
#   + 4 reception flags (t2, t5, t8, t11 received: 1, else 0)
#   primary: residuals 0, flags 1 if its DS-TWR report is present, else all 0
N_SLOT_RESID = 7
# tdoa_state=True (--tdoa-state): 4 slots per anchor (state 33, 39 with fail memory)
#   leaf: [TDoA (m) / RESID_SCALE (utils.tdoa = d_Tj - d_Pj; none -> -1), t2 received, t5 received, t8 received]
#     d_Tj >= 0 -> TDoA >= -d_Pj >= -2.23 m (largest anchor spacing): -1 (= -10 m) never occurs
#   primary: same definition with j = P: d_TP - 0 = DS-TWR distance / RESID_SCALE, [1, 1, 1]; failed: [-1, 0, 0, 0]
N_SLOT_TDOA = 4
# rel_tdoa=True (--rel-tdoa, with --tdoa-state): first slot of a leaf = (D_t - TDoA_j) / d_Pj = (d_TP + d_Pj - d_Tj) / d_Pj,
#   in [0, 2] by the triangle inequality whatever the tag distance (none -> -1); primary: 0 (d_PP = 0)
# dist_clip=True (--dist-clip): distance scalar = min(distance_m, DIST_CLIP_M) / POS_SCALE in [0, 1] (none -> -1);
#   with --tdoa-state also the TDoA / distance slots: min(value, DIST_CLIP_M) / RESID_SCALE (none -> -1)
DIST_CLIP_M = 10.0
# rd_state=True (--rd-state, with --tdoa-state): first slot of a leaf = range difference d_Tj - d_TP = TDoA_j + d_Pj - D_t
#   divided by RD_SCALE (2.5 m ~ largest anchor spacing 2.23 m; ideally |d_Tj - d_TP| <= d_Pj whatever the tag distance);
#   no TDoA -> 0 (the t5-received slot is then 0). primary: log10(DS-TWR distance in m) (no clip; training 0.10 - 0.96),
#   [1, 1, 1]; failed: [-1, 0, 0, 0]
RD_SCALE = 2.5
# log_dist=True (--log-dist-scalar, with --rd-state, without --no-dist): the distance scalar (before the one-hot) is
#   log10(DS-TWR distance in m) (failed -> -1), and the primary slot's first value is 0 (its own range difference
#   d_TP - d_TP); success / failure of the primary is in its t2 / t5 / t8 slots
# no_dist=True (--no-dist, with --tdoa-state): the distance scalar is dropped (8 scalars): the primary slot already holds
#   the same value (DS-TWR distance / 10, -1 if failed)
RESID_SCALE = 10.0
M_PER_TICK = DWT_TIME_UNIT * C
POS_SCALE = 10.0

class CustomEnv(gym.Env):
    """Episode = one location (cycled 1..12); step = choose (primary, leaf), draw a record of that primary."""

    def __init__(self, data_dir=DATA_DIR, locations=LOCATIONS, use_geom=True, all_leaves=False, use_best=False,
                 real_drop=False, fail_memory=False, fail_mode='primary', resid_state=False, tdoa_state=False,
                 fail_aug=False, rel_tdoa=False, dist_clip=False, no_dist=False, rd_state=False, log_dist=False,
                 fail_zero=False):
        super().__init__()
        data = load_locations(data_dir, locations)
        self.locations = [loc for loc in locations if loc in data]
        # all records, by (location, primary): failed sessions (no messages / no primary report) included -> primary fail
        self.records = {(loc, p): [r for r in data[loc] if r.get('primary_anchor') == p]
                        for loc in self.locations for p in ANCHORS}
        empty = [k for k, v in self.records.items() if not v]
        if empty:
            raise ValueError(f"no records for (location, primary) {empty} in {data_dir}")
        self.use_geom = use_geom
        self.use_best = use_best              # True: paper Rbest added (ablation); False: leaf fail -0.5 (reward.get_reward)
        self.all_leaves = all_leaves          # step() also returns the other leaves of the chosen primary (training)
        # real_drop: when anchor drop is on, the number of dropped anchors is uniform 0-4 per episode and a dropped leaf
        # keeps the primary's Poll / Final ([t2, 0, t8, 0], as a rear anchor that does not hear the tag)
        self.real_drop = real_drop
        self.fail_memory = fail_memory or fail_mode == 'all'
        self.fail_mode = fail_mode
        # fail_zero (--fail-memory-zero, ablation w/o failure history): the 5th slot is kept (same input size) but always 0
        self.fail_zero = fail_zero
        self.resid_state, self.tdoa_state = resid_state, tdoa_state
        # fail_aug (--fail-aug): every step, each anchor other than the chosen primary that failed in the previous step
        # (fail-memory slot -1 in the input state) also gets its 5 actions (as primary) with PRIMARY_FAIL, next state =
        # a failed session of that primary (no messages, no distance, its failure marked); info['fail_aug']
        self.fail_aug = fail_aug
        self.rel_tdoa, self.dist_clip = rel_tdoa, dist_clip
        self.rd_state = rd_state
        self.log_dist = log_dist
        self.no_dist = no_dist
        self.n_scalar = N_SCALAR - (1 if no_dist else 0)
        self.n_base = N_SLOT_RESID if resid_state else N_SLOT_TDOA if tdoa_state else N_SLOT
        self.n_slot = self.n_base + (1 if self.fail_memory else 0)
        self.t, self.fail_last = 0, {}        # step index of the episode, {anchor: last step it failed as primary}

        self.action_list = [[p, l] for p in ANCHORS for l in ANCHORS if l != p]
        self.action_space = spaces.Discrete(len(self.action_list))
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(self.n_scalar + self.n_slot * len(ANCHORS),), dtype=np.float32)

        self.anchor_drop_prob = ANCHOR_DROP_PROB
        self.episode_count = 0
        self.location = self.locations[0]
        self.current_record = self.prev_est = None
        self.prev_azimuth = None
        self.prev_primary = ANCHORS[0]
        self.unavailable_anchors = set()

    def _get_record(self, primary):
        """Random record of this primary at the current location, with the episode's anchor drop applied."""
        return self._mask_dropped(random.choice(self.records[(self.location, primary)]))

    def _mask_dropped(self, record):
        """Copy of the record with the episode's anchor drop applied.
        Dropped primary: no session -> no messages at all, no distance = same as a failed session record (primary fail).
        Dropped leaf: t2, t5, t8 removed, t11 kept -> [0, 0, 0, t11] (slots [-1, -1, -1, t11]), leaf fail (no TDoA).
        real_drop: dropped leaf = tag frames removed, primary frames kept -> [t2, 0, t8, 0] (no t2 / t8: no message)."""
        if not self.unavailable_anchors:
            return record
        masked = dict(record)
        if record.get('primary_anchor') in self.unavailable_anchors:
            masked['messages'], masked['distance_m'] = {}, None
            return masked
        messages = {}
        for k, v in record.get('messages', {}).items():
            if int(k) not in self.unavailable_anchors:
                messages[k] = v
            elif self.real_drop:                     # dropped leaf: primary frames only
                if len(v) >= 4 and v[0] != 0 and v[2] != 0:
                    messages[k] = [v[0], 0, v[2], 0]
            elif len(v) >= 4 and v[3] != 0:          # dropped leaf: keep t11 only
                messages[k] = [0, 0, 0, v[3]]
        masked['messages'] = messages
        return masked

    def _build_state(self, record, primary, azimuth):
        messages = record.get('messages', {})
        if self.resid_state:
            return self._build_state_resid(record, primary, azimuth)
        if self.tdoa_state:
            return self._build_state_tdoa(record, primary, azimuth)
        slots = []
        for a in ANCHORS:
            msg = [float(v) for v in messages.get(str(a), [])]
            if a == primary:
                if len(msg) < 2 or msg[0] == 0 or msg[1] == 0:
                    slots += [EMPTY] * N_SLOT
                else:
                    Ra, Da = msg[0], msg[1]
                    Rb = msg[2] if len(msg) > 2 and msg[2] != 0 else None
                    slots += [1.0, Ra / TS_SCALE + 1, (Ra + Da) / TS_SCALE + 1,
                              EMPTY if Rb is None else (Ra + Da + Rb) / TS_SCALE + 1]
                continue
            ts = (msg + [0.0] * N_SLOT)[:N_SLOT]
            if all(v == 0 for v in ts):
                slots += [EMPTY] * N_SLOT
                continue
            base = next(v for v in ts if v != 0)
            slots += [EMPTY if v == 0 else ((v - base) % UINT32) / TS_SCALE + 1.0 for v in ts]
        if self.fail_memory:                          # 5th slot per anchor: recent primary failure
            slots = [v for i, a in enumerate(ANCHORS) for v in slots[i * N_SLOT:(i + 1) * N_SLOT] + [self._fail_slot(a)]]
        return np.array(self._scalars_c(azimuth, record.get('distance_m'), primary) + slots, dtype=np.float32)

    def _build_state_resid(self, record, primary, azimuth):
        messages = record.get('messages', {})
        pm = [float(v) for v in messages.get(str(primary), [])]
        ok = len(pm) >= 5 and all(v > 0 for v in pm[:5])
        slots = []
        for a in ANCHORS:
            if a == primary:
                slots += [0.0, 0.0, 0.0] + [1.0 if ok else 0.0] * 4
            else:
                ts = ([float(v) for v in messages.get(str(a), [])] + [0.0] * 4)[:4]
                flags = [1.0 if v != 0 else 0.0 for v in ts]
                res = [0.0, 0.0, 0.0]
                if ok:
                    _, Da, _, Db, D2b = pm[:5]
                    for k, delay in enumerate((Db, Da, D2b)):
                        if ts[k] != 0 and ts[k + 1] != 0:
                            res[k] = (((ts[k + 1] - ts[k]) % UINT32) - delay) * M_PER_TICK / RESID_SCALE
                slots += res + flags
            if self.fail_memory:
                slots.append(self._fail_slot(a))
        return np.array(self._scalars_c(azimuth, record.get('distance_m'), primary) + slots, dtype=np.float32)

    def _build_state_tdoa(self, record, primary, azimuth):
        messages = record.get('messages', {})
        pm = [float(v) for v in messages.get(str(primary), [])]
        ok = len(pm) >= 5 and all(v > 0 for v in pm[:5])
        slots = []
        for a in ANCHORS:
            if a == primary:
                d = record.get('distance_m')
                if self.rd_state and self.log_dist:
                    slots += [0.0] + [1.0 if ok else 0.0] * 3
                elif self.rd_state:
                    slots += [EMPTY if d is None or not ok else math.log10(max(d, 0.01))] + [1.0 if ok else 0.0] * 3
                elif self.rel_tdoa:
                    slots += [0.0 if ok else EMPTY] + [1.0 if ok else 0.0] * 3
                else:
                    if d is not None and self.dist_clip:
                        d = min(d, DIST_CLIP_M)
                    slots += [EMPTY if d is None or not ok else d / RESID_SCALE] + [1.0 if ok else 0.0] * 3
            else:
                ts = ([float(v) for v in messages.get(str(a), [])] + [0.0] * 3)[:3]
                td = tdoa(messages, primary, a) if ok else None
                if self.rd_state:
                    d_tp = record.get('distance_m')
                    (xp, yp), (xj, yj) = ANCHOR_POSITIONS[primary], ANCHOR_POSITIONS[a]
                    rd = None if td is None or d_tp is None else (td + math.hypot(xj - xp, yj - yp) - d_tp) / RD_SCALE
                    slots += [0.0 if rd is None else rd] + [1.0 if v != 0 else 0.0 for v in ts]
                elif td is not None and self.rel_tdoa:
                    d_tp = record.get('distance_m')
                    (xp, yp), (xj, yj) = ANCHOR_POSITIONS[primary], ANCHOR_POSITIONS[a]
                    d_pj = math.hypot(xj - xp, yj - yp)
                    td = None if d_tp is None else (d_tp - td) / d_pj
                    slots += [EMPTY if td is None else td] + [1.0 if v != 0 else 0.0 for v in ts]
                else:
                    if td is not None and self.dist_clip:
                        td = min(td, DIST_CLIP_M)
                    slots += [EMPTY if td is None else td / RESID_SCALE] + [1.0 if v != 0 else 0.0 for v in ts]
            if self.fail_memory:
                slots.append(self._fail_slot(a))
        return np.array(self._scalars_c(azimuth, record.get('distance_m'), primary) + slots, dtype=np.float32)

    def _fail_slot(self, anchor):
        t = self.fail_last.get(anchor)
        if self.fail_zero:
            return 0.0
        v = 0.0 if t is None else max(0.0, 1.0 - (self.t - t) / FAIL_MEMORY)
        return -v if self.fail_mode == 'all' else v

    def note_primary(self, record, primary):
        """Remember the failures of this step's session (see fail_mode at the top)."""
        if record.get('distance_m') is None:
            self.fail_last[primary] = self.t
            return
        if self.fail_mode != 'all':
            return
        self.fail_last.pop(primary, None)
        messages = record.get('messages', {})
        for k in ANCHORS:
            if k == primary:
                continue
            if tdoa(messages, primary, k) is None:
                self.fail_last[k] = self.t
            else:
                self.fail_last.pop(k, None)

    def _scalars_c(self, azimuth, dist, primary):
        if self.dist_clip and dist is not None:
            dist = min(dist, DIST_CLIP_M)
        sc = self._scalars(azimuth, dist, primary)
        if self.log_dist:
            sc[2] = EMPTY if dist is None else math.log10(max(dist, 0.01))
        return sc[:2] + sc[3:] if self.no_dist else sc

    @staticmethod
    def _scalars(azimuth, dist, primary):
        az = [0.0, 0.0] if azimuth is None else [math.sin(math.radians(azimuth)), math.cos(math.radians(azimuth))]
        d = [EMPTY if dist is None else dist / POS_SCALE]
        return az + d + [1.0 if a == primary else 0.0 for a in ANCHORS]
    def reset(self, seed=None, options=None):
        fixed = (options or {}).get('location')           # test: fixed location
        if fixed is not None:
            self.location = fixed
        else:
            self.location = self.locations[self.episode_count % len(self.locations)]
            self.episode_count += 1

        if self.real_drop and self.anchor_drop_prob > 0:
            self.unavailable_anchors = set(random.sample(list(ANCHORS), random.randint(0, 4)))
        else:
            self.unavailable_anchors = {a for a in ANCHORS if random.random() < self.anchor_drop_prob}
        available = [a for a in ANCHORS if a not in self.unavailable_anchors]
        if not available:
            self.unavailable_anchors = set()
            available = list(ANCHORS)

        self.prev_primary = random.choice(available)
        self.current_record = self._get_record(self.prev_primary)
        self.t, self.fail_last = 0, {}
        self.note_primary(self.current_record, self.prev_primary)
        leaf = random.choice([a for a in ANCHORS if a != self.prev_primary])
        est, _ = estimate_position_for_action(self.current_record, self.prev_primary, leaf)
        self.prev_azimuth = calc_azimuth(est[0], est[1]) if est is not None else None
        self.prev_est = tuple(est) if est is not None else None
        return self._build_state(self.current_record, self.prev_primary, self.prev_azimuth), {}

    def step(self, action_idx):
        """info['other_leaves'] (all_leaves=True): [(action_idx, next_state, reward)] of the other 4 leaves of the same
        primary on the same record, as if that leaf had been chosen. They are for training only: the tracking
        (prev_est, prev_azimuth) follows the chosen action."""
        primary, leaf = self.action_list[action_idx]
        t0, fail_before = self.t, dict(self.fail_last)    # fail memory of the input state

        self.t += 1
        self.current_record = self._get_record(primary)
        self.note_primary(self.current_record, primary)
        start = self.prev_est                         # only a fallback of the solver start (utils.intersection_start)
        estimates = leaf_estimates(self.current_record, primary, start)
        reward, info = get_reward(self.current_record, (primary, leaf), estimates, self.use_geom, self.use_best)
        prev_az = self.prev_azimuth

        def next_az(est):                             # failed estimate -> azimuth unchanged
            return prev_az if est is None else calc_azimuth(est[0], est[1])

        if self.all_leaves:
            info['other_leaves'] = [
                (self.action_list.index([primary, l]),
                 self._build_state(self.current_record, primary, next_az(estimates[l][0])),
                 get_reward(self.current_record, (primary, l), estimates, self.use_geom, self.use_best)[0])
                for l in estimates if l != leaf]

        if self.fail_aug:
            after, aug = self.fail_last, []
            for a in ANCHORS:
                if a == primary or fail_before.get(a) != t0:
                    continue
                self.fail_last = dict(fail_before)
                self.fail_last[a] = self.t                 # a failed as primary in this step
                s_fail = self._build_state({'messages': {}, 'distance_m': None}, a, prev_az)
                aug += [(self.action_list.index([a, l]), s_fail, PRIMARY_FAIL) for l in ANCHORS if l != a]
            self.fail_last = after
            info['fail_aug'] = aug

        est = estimates[leaf][0]
        self.prev_azimuth = next_az(est)
        if est is not None:
            self.prev_est = tuple(est)
        self.prev_primary = primary

        state = self._build_state(self.current_record, primary, self.prev_azimuth)
        info['record'] = self.current_record
        info['est'] = None if est is None else [float(est[0]), float(est[1])]   # the estimate the reward is computed on
        return state, reward, False, False, info

    def get_action_array(self, action_idx):
        return self.action_list[action_idx]
