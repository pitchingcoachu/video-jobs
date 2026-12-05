"""Per-pitch pose extraction from MLB broadcast (center-field) clips.

For one clip we:
  1. stream frames straight from the sporty-clips URL with ffmpeg (nothing is
     written to disk), sampled to 30 fps,
  2. find the pitcher (lowest tall person in the center-field shot) and track
     him with RTMPose on a crop that follows his body,
  3. locate the delivery's key moments (set, first move, hand break, leg-lift
     peak, release) from the keypoint time series,
  4. measure body position features at those moments, normalized by torso
     length so camera zoom doesn't matter,
  5. keep small image crops (hands at the set, whole pitcher at the set and
     at the hand break) for the report's still images.

Only features a hitter can see BEFORE the hands separate are labelled
"early" (true tips). Delivery-timing and release features are kept too but
flagged as late.
"""
from __future__ import annotations

import math
import subprocess
import sys
from dataclasses import dataclass, field

import cv2
import numpy as np

UA = 'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/130.0.0.0 Safari/537.36'
FPS = 30
W, H = 1280, 720
MAX_SECONDS = 9.0

DET_URL = 'https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/yolox_tiny_8xb8-300e_humanart-6f3252f9.zip'
POSE_URL = 'https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/rtmpose-m_simcc-body7_pt-body7_420e-256x192-e48f03d0_20230504.zip'

# COCO-17 indices
NOSE, LSH, RSH, LEL, REL, LWR, RWR, LHIP, RHIP, LKN, RKN, LAN, RAN = 0, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16

_models = None


def models():
    global _models
    if _models is None:
        from rtmlib import YOLOX, RTMPose
        det = YOLOX(DET_URL, model_input_size=(416, 416), backend='onnxruntime', device='cpu')
        # On a Mac, device='mps' runs on CoreML (about 3.5x faster than CPU on an M2);
        # GitHub Actions runners are plain Linux CPUs.
        device = 'mps' if sys.platform == 'darwin' else 'cpu'
        pose = RTMPose(POSE_URL, model_input_size=(192, 256), backend='onnxruntime', device=device)
        _models = (det, pose)
    return _models


def stream_frames(url: str, fps: int = FPS):
    """Yield BGR frames at `fps` from a remote mp4 without saving it."""
    cmd = ['ffmpeg', '-loglevel', 'error', '-user_agent', UA, '-headers', 'Referer: https://baseballsavant.mlb.com/\r\n',
           '-t', str(MAX_SECONDS), '-i', url, '-vf', f'fps={fps},scale={W}:{H}', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-']
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=W * H * 3 * 4)
    n = W * H * 3
    try:
        while True:
            buf = proc.stdout.read(n)
            if len(buf) < n:
                break
            yield np.frombuffer(buf, np.uint8).reshape(H, W, 3)
    finally:
        proc.kill()
        proc.wait()


def pick_pitcher(boxes) -> np.ndarray | None:
    """Center-field shot: the pitcher is the tall person standing lowest in frame."""
    if boxes is None or len(boxes) == 0:
        return None
    best = None
    for b in boxes:
        h = b[3] - b[1]
        cx = (b[0] + b[2]) / 2
        if not (0.2 * H <= h <= 0.62 * H):
            continue
        if not (0.6 * H <= b[3] <= 0.98 * H):
            continue
        if not (0.15 * W <= cx <= 0.85 * W):
            continue
        if best is None or b[3] > best[3]:
            best = b
    return None if best is None else np.array(best, float)


@dataclass
class Track:
    kp: np.ndarray            # (T, 17, 2) at FPS (30): what the tipping analysis uses
    sc: np.ndarray            # (T, 17)
    kp60: np.ndarray | None = None   # (T60, 17, 2) at DECODE_FPS, gaps interpolated
    sc60: np.ndarray | None = None   # (T60, 17), 0 where a frame was interpolated
    start: int = 0            # clip frame (at DECODE_FPS) of kp60[0] / kp[0]
    frames_keep: dict = field(default_factory=dict)


# Broadcast clips are ~60 fps. The tipping analysis works on every other frame
# (30 fps); during the leg lift, stride and release every frame is tracked so
# delivery timing for the biomechanics page is good to ~1/60 s.
DECODE_FPS = 60
STEP = DECODE_FPS // FPS
DENSE_LIFT = 0.06        # knee rise (torso units) that switches on every-frame tracking
DENSE_AFTER_PEAK = 1.0   # seconds of every-frame tracking after the leg-lift peak


def track_clip(url: str) -> tuple[Track | None, list]:
    """Run pose through the clip. Returns the track and, for every 30 fps
    frame, the encoded full frame plus crop box (used for stills)."""
    det, pose = models()
    fis, kps, scs, crops_src = [], [], [], []  # crops_src: one per 30 fps frame
    box = None
    lost = 0
    waited = 0
    prev_small = None
    base_lift, best_lift, best_fi = None, -9.0, 0
    start = None
    fi = -1

    def reset():
        nonlocal box, lost, base_lift, best_lift, best_fi, start
        fis.clear(); kps.clear(); scs.clear(); crops_src.clear()
        box, lost, base_lift, best_lift, best_fi, start = None, 0, None, -9.0, 0, None

    for f in stream_frames(url, DECODE_FPS):
        fi += 1
        grid = fi % STEP == 0
        # shot-cut detector: a big jump in the downscaled image between frames
        small = cv2.resize(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), (64, 36)).astype(np.float32)
        cut = prev_small is not None and float(np.mean(np.abs(small - prev_small))) > 28
        prev_small = small
        delivered = base_lift is not None and best_lift - base_lift > 0.45
        if cut:
            if delivered:
                break  # broadcast cut away after the pitch
            reset()
        if box is None:
            if not grid:
                continue
            # wait for the center-field shot (clips can open on another camera)
            waited += 1
            if waited % 2 == 0:
                box = pick_pitcher(det(f))
            if box is None:
                if waited > FPS * 5:
                    return None, []
                continue
            start = fi
        dense = base_lift is not None and best_lift - base_lift > DENSE_LIFT and (
            fi - best_fi <= DENSE_AFTER_PEAK * DECODE_FPS)
        if not grid and not dense:
            continue
        kp, sc = pose(f, bboxes=[box.tolist()])
        kp, sc = kp[0], sc[0]
        good = sc > 0.35
        if good.sum() < 8:
            lost += 1
            if lost > 4 * (1 if not dense else STEP):
                if delivered:
                    break
                reset(); continue
            fis.append(fi); kps.append(kps[-1] if kps else kp); scs.append(np.zeros(17))
            if grid:
                crops_src.append(None)
            continue
        x0, y0 = kp[good].min(0); x1, y1 = kp[good].max(0)
        w, h = x1 - x0, y1 - y0
        nb = np.array([x0 - 0.45 * w - 12, y0 - 0.22 * h - 12, x1 + 0.45 * w + 12, y1 + 0.12 * h + 12])
        # a sudden jump means the tracker grabbed someone else
        if abs((nb[1] + nb[3]) / 2 - (box[1] + box[3]) / 2) > 0.2 * H:
            if delivered:
                break
            reset(); continue
        lost = 0
        fis.append(fi); kps.append(kp); scs.append(sc)
        box = nb
        if grid:
            cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
            half = max(h * 0.75, 60)
            crops_src.append((cv2.imencode('.jpg', f, [cv2.IMWRITE_JPEG_QUALITY, 92])[1], (cx, cy, half)))
        # online leg-lift peak so we can stop decoding shortly after release
        torso = np.linalg.norm((kp[LSH] + kp[RSH]) / 2 - (kp[LHIP] + kp[RHIP]) / 2) or 1.0
        hip_y = (kp[LHIP, 1] + kp[RHIP, 1]) / 2
        lift = (hip_y - min(kp[LKN, 1], kp[RKN, 1])) / torso
        n_grid = len(crops_src)
        if base_lift is None and n_grid >= 3:
            base_lift = lift
        if base_lift is not None:
            base_lift = min(base_lift, lift) if fi - start < DECODE_FPS else base_lift
            if lift > best_lift:
                best_lift, best_fi = lift, fi
            if best_lift - base_lift > 0.45 and fi - best_fi > DECODE_FPS * 1.2:
                break
    if start is None or not fis or (fis[-1] - start) < DECODE_FPS * 1.2:
        return None, []
    # 60 fps arrays with interpolated gaps; the 30 fps track is every other frame
    fis_a = np.array(fis) - start
    T60 = int(fis_a[-1]) + 1
    kp_a, sc_a = np.array(kps, float), np.array(scs, float)
    t = np.arange(T60)
    kp60 = np.empty((T60, 17, 2))
    for j in range(17):
        for d in range(2):
            kp60[:, j, d] = np.interp(t, fis_a, kp_a[:, j, d])
    sc60 = np.zeros((T60, 17))
    sc60[fis_a] = sc_a
    grid_rows = [i for i, f_ in enumerate(fis_a) if f_ % STEP == 0]
    kp30, sc30 = kp_a[grid_rows], sc_a[grid_rows]
    n = min(len(kp30), len(crops_src))
    return Track(kp30[:n], sc30[:n], kp60, sc60, int(start)), crops_src[:n]


def smooth(x: np.ndarray, k: int = 5) -> np.ndarray:
    if len(x) < k:
        return x
    ker = np.ones(k) / k
    pad = np.pad(x, (k // 2, k // 2), mode='edge')
    return np.convolve(pad, ker, mode='valid')


def runs(mask: np.ndarray):
    out, start = [], None
    for i, m in enumerate(mask):
        if m and start is None:
            start = i
        if not m and start is not None:
            out.append((start, i)); start = None
    if start is not None:
        out.append((start, len(mask)))
    return out


def analyze_track(tr: Track, throws: str) -> dict | None:
    kp, sc = tr.kp, tr.sc
    T = len(kp)
    mid_sh = (kp[:, LSH] + kp[:, RSH]) / 2
    mid_hip = (kp[:, LHIP] + kp[:, RHIP]) / 2
    torso = np.linalg.norm(mid_sh - mid_hip, axis=1)
    torso_s = np.median(torso[: max(10, T // 3)])
    if not np.isfinite(torso_s) or torso_s < 25:
        return None
    arm = 1.0 if throws.upper().startswith('R') else -1.0  # image x toward throwing-arm side

    def n(v):  # pixel distance -> torso units
        return v / torso_s

    hands = (kp[:, LWR] + kp[:, RWR]) / 2
    wsep = n(np.linalg.norm(kp[:, LWR] - kp[:, RWR], axis=1))

    # leg-lift: lead knee rises toward the hip
    lift_l = smooth(n(mid_hip[:, 1] - kp[:, LKN, 1]))
    lift_r = smooth(n(mid_hip[:, 1] - kp[:, RKN, 1]))
    lift = np.maximum(lift_l, lift_r)
    peak = int(np.argmax(lift))
    base_lift = np.median(lift[: max(5, peak // 2)]) if peak > 4 else lift[0]
    peak_lift = float(lift[peak] - base_lift)

    # release: fastest wrist movement in the ~1 s after the leg peak
    sp = np.zeros(T)
    for w_ in (LWR, RWR):
        d = np.r_[0, np.linalg.norm(np.diff(kp[:, w_], axis=0), axis=1)]
        sp = np.maximum(sp, n(d))
    sp = smooth(sp, 3)
    lo, hi = peak + 3, min(T, peak + int(FPS * 1.1))
    if hi - lo < 3:
        return None
    release = lo + int(np.argmax(sp[lo:hi]))

    # whole-body motion per frame (torso units / frame)
    joints = [LWR, RWR, LEL, REL, LKN, RKN, LAN, RAN, NOSE]
    mv = np.r_[0, np.mean(np.linalg.norm(np.diff(kp[:, joints], axis=0), axis=2), axis=1)] / torso_s
    mv = smooth(mv, 5)

    # set window: the still, hands-together stretch that ends right before the
    # leg lift starts.
    still = (mv < 0.05) & (smooth(wsep, 3) < 0.55)
    cand = [r for r in runs(still) if r[1] <= peak and (r[1] - r[0]) >= 4]
    if not cand:
        return None
    s0, s1 = cand[-1]
    first_move = s1
    if peak - first_move > FPS * 2.0:
        return None  # the still window isn't part of this delivery
    set_censored = s0 == 0

    # hand break: hands separate after the first move
    hb = None
    for i in range(first_move, min(T - 2, release)):
        if wsep[i] > 0.6 and wsep[i + 1] > 0.6 and wsep[i + 2] > 0.6:
            hb = i; break
    if hb is None:
        return None

    a = max(s0, s1 - 10)
    seg = slice(a, s1)

    def rel(j, sl=seg):
        p = kp[sl, j].mean(0) - mid_hip[sl].mean(0)
        return n(p[0]) * arm, n(-p[1])  # x toward arm side, y up

    hx, hy = n((hands[seg] - mid_hip[seg]).mean(0)[0]) * arm, n(-(hands[seg] - mid_hip[seg]).mean(0)[1])
    nx, ny = rel(NOSE)
    lel, rel_ = kp[seg, LEL].mean(0), kp[seg, REL].mean(0)
    sh_w = n(np.linalg.norm(kp[seg, LSH] - kp[seg, RSH], axis=1).mean())
    hip_w = n(np.linalg.norm(kp[seg, LHIP] - kp[seg, RHIP], axis=1).mean())
    stance = n(np.linalg.norm(kp[seg, LAN] - kp[seg, RAN], axis=1).mean())
    lean = n((mid_sh[seg] - mid_hip[seg]).mean(0)[0]) * arm
    # glove-side vs arm-side wrist: in image x, the throwing wrist sits on the arm side
    wr = kp[seg][:, [LWR, RWR]].mean(0)
    arm_w = wr[np.argmax(wr[:, 0] * arm)]
    glv_w = wr[np.argmin(wr[:, 0] * arm)]
    hip_c = mid_hip[seg].mean(0)

    hb_seg = slice(max(0, hb - 1), hb + 2)
    hbx = n((hands[hb_seg] - mid_hip[hb_seg]).mean(0)[0]) * arm
    hby = n(-(hands[hb_seg] - mid_hip[hb_seg]).mean(0)[1])
    pk = slice(max(0, peak - 1), peak + 2)
    pkx = n((hands[pk] - mid_hip[pk]).mean(0)[0]) * arm
    pky = n(-(hands[pk] - mid_hip[pk]).mean(0)[1])

    # windup vs stretch: a windup starts square to home before the pivot; the
    # set itself looks the same either way from center field
    from analyze import delivery_from_kp
    delivery = delivery_from_kp(kp, {'set_start': s0, 'first_move': first_move})

    feats = {
        # early: visible while the pitcher is set
        'set_hands_height': hy,
        'set_hands_armside': hx,
        'set_hands_gap': float(wsep[seg].mean()),
        'set_elbow_width': n(np.linalg.norm(lel - rel_)),
        'set_glove_wrist_height': n(hip_c[1] - glv_w[1]),
        'set_arm_wrist_height': n(hip_c[1] - arm_w[1]),
        'set_head_armside': nx,
        'set_head_height': ny,
        'set_shoulder_width': sh_w,
        'set_hip_width': hip_w,
        'set_stance_width': stance,
        'set_torso_lean': lean,
        'set_duration': None if set_censored else (s1 - s0) / FPS,
        # early: first move up to the hand break
        'move_to_handbreak': (hb - first_move) / FPS,
        'handbreak_hands_height': hby,
        'handbreak_hands_armside': hbx,
        # late: leg lift and delivery tempo
        'peak_leg_lift': peak_lift,
        'peak_hands_height': pky,
        'peak_hands_armside': pkx,
        'move_to_peak': (peak - first_move) / FPS,
        'peak_to_release': (release - peak) / FPS,
        'move_to_release': (release - first_move) / FPS,
        'handbreak_vs_peak': (hb - peak) / FPS,
    }
    return {
        'features': {k: (None if v is None else round(float(v), 4)) for k, v in feats.items()},
        'events': {'set_start': int(s0), 'first_move': int(first_move), 'hand_break': int(hb),
                   'peak': int(peak), 'release': int(release)},
        'delivery_raw': delivery,
        'stretch': delivery == 'stretch',
        'torso_px': float(torso_s),
    }


def crop(frame, cx, cy, half, size):
    x0, y0 = int(cx - half), int(cy - half)
    x1, y1 = int(cx + half), int(cy + half)
    pad = int(half) + 2
    f = cv2.copyMakeBorder(frame, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
    c = f[y0 + pad:y1 + pad, x0 + pad:x1 + pad]
    return cv2.resize(c, (size, size), interpolation=cv2.INTER_AREA)


def make_crops(tr: Track, src: list, res: dict) -> dict:
    """Small images for the report: full pitcher at the set and hand break, and a
    tight hands crop at the set (used for pixel-level glove comparisons)."""
    ev = res['events']
    out = {}
    ts = res['torso_px']
    s1 = ev['first_move'] - 1
    for name, t in (('set', s1), ('handbreak', ev['hand_break']), ('peak', ev['peak'])):
        if 0 <= t < len(src) and src[t] is not None:
            f, (cx, cy, half) = src[t]
            f = cv2.imdecode(f, cv2.IMREAD_COLOR)
            hip = (tr.kp[t, LHIP] + tr.kp[t, RHIP]) / 2
            # anchor on the hip, fixed scale in torso units, so stills line up
            out[name] = crop(f, hip[0], hip[1] - 0.55 * ts, 1.7 * ts, 256)
            if name == 'set':
                hands = (tr.kp[t, LWR] + tr.kp[t, RWR]) / 2
                out['hands'] = crop(f, hands[0], hands[1], 0.85 * ts, 96)
                out['kp_set'] = tr.kp[t].tolist()
    return out


def find_catcher(frame, pitcher_kp: np.ndarray) -> float | None:
    """Image x of the catcher (a stand-in for home plate) in the center-field
    shot. He is the crouched person beyond the pitcher, nearest the camera of
    the people back there (the umpire crouches behind him)."""
    det, _ = models()
    boxes = det(frame)
    if boxes is None or len(boxes) == 0:
        return None
    good = pitcher_kp[:, 1] > 0
    p_top, p_bot = pitcher_kp[good, 1].min(), pitcher_kp[good, 1].max()
    p_h = p_bot - p_top
    p_x = float(np.median(pitcher_kp[good, 0]))
    best = None
    for b in boxes:
        w, h = b[2] - b[0], b[3] - b[1]
        cx = (b[0] + b[2]) / 2
        if h <= 0 or w <= 0:
            continue
        # home plate is ~60 ft past the mound: on screen the catcher's feet sit
        # around the pitcher's chest-to-hip height (fans are far higher)
        if not (p_top + 0.05 * p_h <= b[3] <= p_top + 0.6 * p_h):
            continue
        if not (0.25 * p_h <= h <= 0.75 * p_h):
            continue
        if h / w > 1.65:                     # standing (batter, umpire); catcher is crouched
            continue
        if abs(cx - p_x) > 0.35 * W:
            continue
        if best is None or b[3] > best[3]:
            best = b
    return None if best is None else float((best[0] + best[2]) / 2)


def process_clip(url: str, throws: str) -> dict | None:
    tr, src = track_clip(url)
    if tr is None:
        return None
    res = analyze_track(tr, throws)
    if res is None:
        return None
    res['crops'] = make_crops(tr, src, res)
    res['kp'] = np.round(tr.kp, 1).tolist()
    res['kp_score'] = np.round(tr.sc, 2).tolist()
    # biomechanics (60 fps track)
    import biomech
    ev = res['events']
    catcher_x = None
    s = ev['first_move'] - 1
    if 0 <= s < len(src) and src[s] is not None:
        try:
            catcher_x = find_catcher(cv2.imdecode(src[s][0], cv2.IMREAD_COLOR), tr.kp[s])
        except Exception:  # noqa: BLE001 - calibration is optional
            catcher_x = None
    res['bio'] = biomech.measure(tr.kp60, tr.sc60, throws, ev, STEP, DECODE_FPS, catcher_x)
    res['kp60'] = np.round(tr.kp60, 1)
    res['sc60'] = np.round(tr.sc60, 2)
    res['start60'] = tr.start
    return res
