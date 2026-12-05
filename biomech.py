"""Per-pitch delivery biomechanics from the 60 fps center-field track.

The center-field camera sits behind the pitcher. Until his hips turn, he is
side-on to it, so it sees his legs in profile (knee bend at the leg lift and
load is measured well). By release he faces home, so it sees his back (arm
slot and side-to-side trunk tilt are measured well). Anything that moves
toward or away from home plate is foreshortened; those values are labelled
estimates on the page.

All positions use a frame where +x points to the throwing-arm side and +y
points up, scaled to inches from his torso length (shoulders to hips ~20 in).

`measure` runs per pitch in the tracking shards. The pitcher-level report
(biomech_report.py) turns side-on widths into rotation angles (it needs his
full shoulder/hip width from many pitches) and removes each game's camera
offset, measured from where the catcher sits relative to the pitcher.
"""
from __future__ import annotations

import math

import numpy as np

NOSE, LSH, RSH, LEL, REL, LWR, RWR, LHIP, RHIP, LKN, RKN, LAN, RAN = 0, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16
TORSO_IN = 20.0
PLATE_FT = 62.0          # rubber to the catcher's glove, roughly
PLATE_SCALE = 0.86       # the plate is farther from the camera, so an inch there is fewer pixels
CURVE_PRE, CURVE_POST = 60, 18   # frames (60 fps) kept before/after foot plant for curves
BIO_VERSION = 7                  # bump when measure() changes; reports re-measure from saved tracks
FP_MERGE = 0.15                  # front/back ankle gap (torso units, ~3 in) under which the front foot is hidden behind the back leg
# Foot plant = the whole front foot on the ground. Checked frame by frame (2026-12, 11 pitches, visible and hidden
# landings): the foot is flat about one frame before the hips stop dropping. The ankle reaching its final spot on
# screen comes earlier, sometimes with the foot still in the air, because the foot travels away from the camera.
HIP_LAG = 1.0

# every interval between delivery moments, in seconds
EVENTS = ('first_move', 'lift_off', 'peak', 'foot_plant', 'release')
INTERVALS = [(a, b) for i, a in enumerate(EVENTS) for b in EVENTS[i + 1:]]


def smooth(x: np.ndarray, k: int) -> np.ndarray:
    if len(x) < k or k <= 1:
        return x
    ker = np.ones(k) / k
    pad = np.pad(x, [(k // 2, k // 2)] + [(0, 0)] * (x.ndim - 1), mode='edge')
    if x.ndim == 1:
        return np.convolve(pad, ker, mode='valid')
    return np.stack([np.convolve(pad[:, i], ker, mode='valid') for i in range(x.shape[1])], 1)


def joint_angle(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Interior angle at b (degrees) for (T, 2) point arrays."""
    v1, v2 = a - b, c - b
    cos = np.sum(v1 * v2, -1) / (np.linalg.norm(v1, axis=-1) * np.linalg.norm(v2, axis=-1) + 1e-9)
    return np.degrees(np.arccos(np.clip(cos, -1, 1)))


def crossing(sig: np.ndarray, t: int, thr: float) -> float:
    """Sub-frame time between t and t+1 where sig crosses thr (linear)."""
    if t + 1 >= len(sig):
        return float(t)
    a, b = sig[t], sig[t + 1]
    if a == b:
        return float(t)
    return float(t + np.clip((thr - a) / (b - a), 0, 1))


def peak_refine(sig: np.ndarray, t: int) -> float:
    """Parabolic sub-frame refinement of a maximum at t."""
    if t <= 0 or t >= len(sig) - 1:
        return float(t)
    a, b, c = sig[t - 1], sig[t], sig[t + 1]
    den = a - 2 * b + c
    return float(t + (0.5 * (a - c) / den if den < 0 else 0.0))


def at(sig: np.ndarray, t: float):
    """Linear read of a (T,) or (T, k) signal at fractional frame t."""
    t = float(np.clip(t, 0, len(sig) - 1))
    i = int(math.floor(t)); f = t - i
    if i + 1 >= len(sig):
        return sig[i]
    return sig[i] * (1 - f) + sig[i + 1] * f


def measure(kp: np.ndarray, sc: np.ndarray, throws: str, ev30: dict, step: int, fps: int,
            catcher_x: float | None) -> dict:
    try:
        out = _measure(kp, sc, throws, ev30, step, fps, catcher_x)
    except Exception as e:  # noqa: BLE001 - one odd clip shouldn't stop the shard
        out = {'ok': False, 'why': f'error: {e}'}
    out['v'] = BIO_VERSION
    out.setdefault('cal', {'catcher_x': None if catcher_x is None else round(float(catcher_x), 1)})
    return out


def _measure(kp, sc, throws, ev30, step, fps, catcher_x):
    T = len(kp)
    righty = str(throws or 'R').upper().startswith('R')
    arm = 1.0 if righty else -1.0
    A_SH, A_EL, A_WR, A_HIP = (RSH, REL, RWR, RHIP) if righty else (LSH, LEL, LWR, LHIP)
    G_SH, G_EL, G_WR, G_HIP = (LSH, LEL, LWR, LHIP) if righty else (RSH, REL, RWR, RHIP)
    B_HIP, B_KN, B_AN = (RHIP, RKN, RAN) if righty else (LHIP, LKN, LAN)   # back (pivot) leg
    S_HIP, S_KN, S_AN = (LHIP, LKN, LAN) if righty else (RHIP, RKN, RAN)   # stride leg

    mid_sh = (kp[:, LSH] + kp[:, RSH]) / 2
    mid_hip = (kp[:, LHIP] + kp[:, RHIP]) / 2
    torso = np.linalg.norm(mid_sh - mid_hip, axis=1)
    fm = min(T - 1, ev30['first_move'] * step)
    set_a = max(0, fm - 20)
    ts = float(np.median(torso[set_a:fm + 1])) if fm > set_a else float(np.median(torso[: max(10, T // 3)]))
    if not np.isfinite(ts) or ts < 25:
        return {'ok': False, 'why': 'pitcher too small'}
    u = TORSO_IN / ts                      # inches per pixel
    X = lambda p: p[..., 0] * arm          # noqa: E731  image x toward the arm side
    Y = lambda p: -p[..., 1]               # noqa: E731  up

    # leg-lift peak: highest stride knee (relative to the hips)
    sk_lift = smooth((mid_hip[:, 1] - kp[:, S_KN, 1]) / ts, 5)
    pk30 = ev30['peak'] * step
    lo, hi = max(fm, pk30 - 14), min(T, pk30 + 15)
    if hi - lo < 3:
        return {'ok': False, 'why': 'no leg lift'}
    pk_i = lo + int(np.argmax(sk_lift[lo:hi]))
    peak = peak_refine(sk_lift, pk_i)

    # The fastest hand movement on screen (the tipping "release") is the
    # follow-through sweeping across the body; the front foot is planted by then.
    r30 = min(T - 1, ev30['release'] * step)

    # foot plant: the first moment the stride foot reaches the spot where it
    # stays through the follow-through
    an = smooth(kp[:, S_AN].astype(float), 3)
    a0, a1 = max(pk_i + 1, r30 - 4), min(T, r30 + 10)
    if a1 - a0 < 3:
        return {'ok': False, 'why': 'foot plant not found'}
    planted = np.median(an[a0:a1], axis=0)
    dist = np.linalg.norm(an - planted, axis=1) / ts
    FP_TOL, FP_STAY = 0.12, 0.22
    stay_end = min(a1, r30 + 4)
    fp_i = None
    for t in range(pk_i + 1, stay_end):
        # stays put from here on (a stray frame or two of tracking noise is allowed)
        if dist[t] <= FP_TOL and np.mean(dist[t:stay_end] <= FP_STAY) >= 0.85:
            fp_i = t
            break
    if fp_i is None or fp_i <= pk_i + 1:
        return {'ok': False, 'why': 'foot plant not found'}
    foot_plant = crossing(-dist, fp_i - 1, -FP_TOL)

    # release: seen from behind, the ball leaves the hand when the throwing hand
    # is farthest out to the arm side (relative to the shoulders); right after,
    # it whips down and across the body.
    reach = smooth((X(kp[:, A_WR]) - X(mid_sh)) / ts, 3)
    lo, hi = fp_i + 2, min(T, fp_i + int(0.4 * fps) + 1)
    if hi - lo < 3:
        return {'ok': False, 'why': 'release not found'}
    r_i = lo + int(np.argmax(reach[lo:hi]))
    release = peak_refine(reach, r_i)

    # Full foot plant. From center field the front foot strides away from the
    # camera, so on screen it reaches its landing spot while still descending
    # (or slips behind the back leg, and the pose model parks its ankle point on
    # the back foot). The whole foot is down when the front leg takes his weight,
    # which is when the hips stop dropping: foot plant is one frame before the
    # bottom of the hip drop, never before the ankle reaches its spot.
    bn = smooth(kp[:, B_AN].astype(float), 3)
    gap = np.linalg.norm(an - bn, axis=1) / ts
    merge = float(np.min(gap[fp_i:min(T, fp_i + 4)]))
    hy = smooth(mid_hip[:, 1].astype(float), 5)
    h0, h1 = max(pk_i + 1, fp_i - 4), max(fp_i - 3, r_i - 2)
    hb_i = h0 + int(np.argmax(hy[h0:h1]))
    hip_bottom = peak_refine(hy, hb_i)
    fp_seen = foot_plant
    hidden = merge < FP_MERGE   # kept as a diagnostic: the rule below is the same either way
    foot_plant = min(max(foot_plant, hip_bottom - HIP_LAG), release - 0.06 * fps)

    # front foot leaves the ground: find where the foot last sat still before
    # the leg lift (after any windup rocker step), then when it rose off it
    ya = an[:, 1]
    asp = smooth(np.r_[0, np.linalg.norm(np.diff(an, axis=0), axis=1)] / ts, 5)
    g0 = max(0, pk_i - int(2.0 * fps))
    t_g = None
    for t in range(pk_i, g0 + 6, -1):
        if np.all(asp[t - 6:t + 1] < 0.012):
            t_g = t
            break
    # None when the clip opens after the leg lift has started; the rest of the
    # pitch is still measured
    lift_off = None
    if t_g is not None:
        ground = float(np.median(ya[t_g - 6:t_g + 1]))
        h = (ground - ya) / ts
        for t in range(t_g, pk_i):
            if h[t] <= 0.05 < h[t + 1] and np.all(h[t + 1:pk_i + 1] > 0.03):
                lift_off = crossing(h, t, 0.05)
                break
        if lift_off is not None and not (0.12 <= (peak - lift_off) / fps <= 1.6):
            lift_off = None

    # first move: end of the last still moment before the leg lift. (The
    # tipping "first move" can land at a pause at the top of the leg lift.)
    joints = [LWR, RWR, LEL, REL, LKN, RKN, LAN, RAN, NOSE]
    mv = smooth(np.r_[0, np.mean(np.linalg.norm(np.diff(kp[:, joints], axis=0), axis=2), axis=1)] / ts, 9)
    anchor = int(lift_off) if lift_off is not None else pk_i - int(0.3 * fps)
    first_move = None
    still = mv < 0.025
    run_end = None
    for t in range(min(anchor + 3, T - 1), 9, -1):
        if still[t - 10:t].all():
            run_end = t
            break
    if run_end is not None and run_end > 10:
        first_move = float(run_end)
    ev = {'set_start': float(ev30['set_start'] * step), 'first_move': first_move, 'lift_off': lift_off,
          'peak': peak, 'foot_plant': foot_plant, 'release': release}

    # sanity: order and plausible phase lengths (seconds)
    def dt(a, b):
        return None if ev.get(a) is None or ev.get(b) is None else (ev[b] - ev[a]) / fps
    why = None
    if not (peak < foot_plant < release):
        why = 'events out of order'
    elif not (0.15 <= dt('peak', 'foot_plant') <= 1.0):
        why = 'peak to foot plant out of range'
    elif not (0.06 <= dt('foot_plant', 'release') <= 0.4):
        why = 'foot plant to release out of range'

    # back-leg knee bend (0 = straight). The "load" is the deepest bend in the
    # sit after the leg lift; closer to foot plant the knee drives toward home,
    # which the center-field view foreshortens into a fake extra bend.
    flex = smooth(180 - joint_angle(kp[:, B_HIP], kp[:, B_KN], kp[:, B_AN]), 5)
    w0 = int(math.floor(peak))
    w1 = max(w0 + 1, int(math.ceil(peak + 0.6 * (foot_plant - peak))))
    load_i = w0 + int(np.argmax(flex[w0:w1 + 1]))
    ev['max_load'] = float(load_i)

    # side-on widths (torso units), kept for future use: the pose model often
    # swaps left/right while he is side-on, so rotation can't be read from these
    sw_sh = smooth((X(kp[:, A_SH]) - X(kp[:, G_SH])) / ts, 3)
    sw_hip = smooth((X(kp[:, A_HIP]) - X(kp[:, G_HIP])) / ts, 3)

    fp, rl = foot_plant, release

    def avg(sig, t, half=1):
        i = int(round(t))
        return float(np.mean(sig[max(0, i - half): min(len(sig), i + half + 1)], axis=0))

    # arm at foot plant. He is still side-on, facing the arm side of the
    # screen, with the upper arm pointing back toward the camera, so the
    # forearm swings in the screen plane: 0 = pointing where he faces, 90 =
    # straight up, 180 = laid back toward second base. That is close to shoulder
    # external rotation, and only means something once the hand is above the elbow.
    fa = smooth((kp[:, A_WR] - kp[:, A_EL]).astype(float), 3)
    fa_up = -fa[:, 1]                      # + = hand above the elbow
    fa_x = fa[:, 0] * arm                  # + = toward where he faces
    fa_ang = np.degrees(np.arctan2(fa_up, fa_x))
    hand_over_elbow = fa_up * u            # inches the hand is above the elbow
    upper_arm = np.linalg.norm(kp[:, A_EL] - kp[:, A_SH], axis=1) / ts
    elbow_h = (Y(kp[:, A_EL]) - Y(kp[:, A_SH])) * u
    f_vec = at(fa, fp)
    # (near hand-level-with-elbow the direction is ill-defined, so require 2 in)
    er_fp = float(np.degrees(np.arctan2(-f_vec[1], f_vec[0] * arm))) if -f_vec[1] * u >= 2.0 else None
    # arm timing: after the arm swings down (hand below the elbow), when the
    # hand comes back up above the elbow, vs foot plant
    arm_up = None
    hoe = smooth(hand_over_elbow, 3)
    r_end = min(T - 3, int(release) + 1)
    p0 = int(peak)
    if r_end - 2 > p0:
        lo_t = p0 + int(np.argmin(hoe[p0:r_end - 2]))   # bottom of the arm swing
        if hoe[lo_t] < -1.0:                              # (a short arm that never drops: not defined)
            for t in range(lo_t, r_end):
                if (hoe[t:t + 3] > 1.0).all():
                    arm_up = (t - foot_plant) / fps * 1000
                    break

    # release: arm slot (0 = sidearm, 90 = straight over the top), trunk tilt
    aw = kp[:, A_WR] - kp[:, A_SH]
    slot = np.degrees(np.arctan2(-aw[:, 1], aw[:, 0] * arm))
    tv = mid_sh - mid_hip
    tilt = np.degrees(np.arctan2(-tv[:, 0] * arm, -tv[:, 1]))      # + = shoulders toward the glove side
    fwd = np.degrees(np.arccos(np.clip(torso / ts, 0, 1)))       # trunk bent toward home (estimate)
    glove_out = (X(mid_sh) - X(kp[:, G_WR])) * u                  # + = glove away from the body, glove side
    glove_h = (Y(kp[:, G_WR]) - Y(mid_sh)) * u
    wrist_h = (Y(kp[:, A_WR]) - Y(mid_hip)) / ts

    head0 = avg(X(kp[:, NOSE]), (lift_off if lift_off is not None else peak) - 3, 3)
    stride_raw = (avg(X(kp[:, S_AN]), fp) - avg(X(kp[:, B_AN]), peak, 2)) * u
    stance_peak = abs(avg(Y(kp[:, B_AN]), peak, 2) - avg(Y(mid_hip), peak, 2)) * u

    plate_dx = None
    if catcher_x is not None:
        plate_dx = (catcher_x - avg(kp[:, B_AN, 0], peak, 2)) * arm * u / PLATE_SCALE

    m = {
        'leg_lift_height': float(at(sk_lift, peak)) * TORSO_IN,      # stride knee above the hip line, in
        'back_knee_peak': avg(flex, peak, 2),
        'back_knee_max': float(flex[load_i]),
        'stride_raw': stride_raw,
        'er_fp': er_fp,
        'hand_over_elbow_fp': avg(hand_over_elbow, fp),
        'arm_up_t': arm_up,
        'upper_arm_fp': avg(upper_arm, fp),
        'elbow_height_fp': avg(elbow_h, fp),
        'arm_slot': avg(slot, rl),
        'trunk_tilt_rel': avg(tilt, rl),
        'trunk_fwd_rel': avg(fwd, rl),
        'glove_out_rel': avg(glove_out, rl),
        'glove_height_rel': avg(glove_h, rl),
        'head_raw_rel': (avg(X(kp[:, NOSE]), rl) - head0) * u,
        'stance_height_peak': stance_peak,
    }
    for a, b in INTERVALS:
        m[f't_{a}__{b}'] = dt(a, b)
    m['t_load__foot_plant'] = (foot_plant - load_i) / fps

    # curves around foot plant (60 fps) for the delivery chart
    ks = np.arange(-CURVE_PRE, CURVE_POST + 1)
    tt = foot_plant + ks
    inside = (tt >= 0) & (tt <= T - 1)

    def curve(sig, nd=3):
        vals = np.interp(np.clip(tt, 0, T - 1), np.arange(T), sig)
        return [round(float(v), nd) if ok else None for v, ok in zip(vals, inside)]

    curves = {
        'bk': curve(flex, 1), 'lift': curve(sk_lift), 'wrist': curve(smooth(wrist_h, 3)),
        'tilt': curve(smooth(tilt, 3), 1), 'hand': curve(smooth(hand_over_elbow, 3), 1),
        'slot': curve(smooth(slot, 3), 1),
    }
    widths = {e: {'sh': round(float(at(sw_sh, ev[e])), 4), 'hip': round(float(at(sw_hip, ev[e])), 4)}
              for e in ('peak', 'foot_plant', 'release')}

    key = [A_SH, A_EL, A_WR, G_SH, LHIP, RHIP, B_KN, B_AN, S_KN, S_AN]
    q = []
    for t in (peak, foot_plant, release):
        i = int(round(t))
        s = sc[max(0, i - 2): i + 3][:, key]
        s = s[s.sum(1) > 0]
        q.append(float(s.mean()) if len(s) else 0.0)

    return {
        'ok': why is None, 'why': why,
        'ev': {k: (None if v is None else round(v, 2)) for k, v in ev.items()},
        'fp': {'seen': round(fp_seen, 2), 'hidden': bool(hidden), 'merge': round(merge, 3), 'hip_bottom': round(hip_bottom, 2)},
        'm': {k: (None if v is None or not np.isfinite(v) else round(float(v), 4)) for k, v in m.items()},
        'v': BIO_VERSION, 'widths': widths, 'curves': curves,
        'cal': {'plate_dx_in': None if plate_dx is None else round(float(plate_dx), 2), 'torso_px': round(ts, 2),
                'catcher_x': None if catcher_x is None else round(float(catcher_x), 1)},
        'q': [round(v, 3) for v in q],
    }
