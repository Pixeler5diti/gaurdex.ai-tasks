"""Conveyor-belt monitor: object count, per-object speed, belt speed. Classical CV, CPU only."""
import argparse, collections, time
import cv2, numpy as np

class Track:
    def __init__(s, tid, pos, t, edge, idx=0):
        s.id, s.pos, s.vel = tid, np.array(pos, float), None
        s.hist = collections.deque(maxlen=8)
        if not edge: s.hist.append((t, s.pos.copy()))
        s.missed, s.hits, s.counted, s.speed, s.log, s.sp = 0, 1, False, 0.0, None, []
        s.gsf = set()                                          
        s.path = {idx: s.pos.copy()}                         

def distinct_objects(tracks, r, ax, min_hits=20):
    """How many different physical objects have been seen? Merge track IDs that are the same object:
    (a) two tracks that stay within ~0.7 object-widths of each other for several frames = pieces of one object
    (b) a track that ends and another that starts at the same spot up to ~3 s later = a short loss."""
    T = [t for t in tracks if t.hits >= min_hits]
    par = list(range(len(T)))
    def find(i):
        while par[i] != i: par[i] = par[par[i]]; i = par[i]
        return i
    for i in range(len(T)):
        for j in range(i + 1, len(T)):
            A, B = T[i], T[j]
            common = (A.path.keys() & B.path.keys()) - (A.gsf & B.gsf)   # frames where they were split on purpose don't count
            if len(common) >= 8:
                if max(abs(A.path[f][ax] - B.path[f][ax]) for f in common) < 1.4 * r: par[find(i)] = find(j)
            else:
                if min(A.path) > min(B.path): A, B = B, A
                gap = min(B.path) - max(A.path)
                if 0 < gap <= 90 and abs(A.path[max(A.path)][ax] - B.path[min(B.path)][ax]) < 1.8 * r:
                    par[find(i)] = find(j)
    return len({find(i) for i in range(len(T))})

def detect_strip(crop, state):
    """Side-view mode (--roi): objects sit on the belt, separated by gaps along the belt axis.
    Occupied columns -> runs -> one object per run; a run far wider than typical is split evenly."""
    lab = cv2.cvtColor(cv2.GaussianBlur(crop, (5, 5), 0), cv2.COLOR_BGR2LAB).astype(np.float32)
    med = np.median(lab[::2, ::2].reshape(-1, 3), axis=0)
    diff = lab - med; diff[..., 0] *= 0.25
    d = np.linalg.norm(diff, axis=2)
    thr = max(12.0, 5.0 * float(np.median(d[::2, ::2])))
    m = (d > thr).astype(np.uint8) * 255
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    # bridge thin / low-contrast parts of multi-coloured objects so one object stays one blob
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17)))
    h, W = m.shape
    occ = (m > 0).sum(0) >= max(2, int(0.04 * h))
    xs = np.flatnonzero(occ)
    if len(xs) == 0: return [], m
    cut = np.flatnonzero(np.diff(xs) > state.get('gap', 12))
    runs = list(zip(xs[np.r_[0, cut + 1]], xs[np.r_[cut, len(xs) - 1]]))
    runs = [(a, b) for a, b in runs if b - a + 1 >= 10]
    wq = state.setdefault('wq', collections.deque(maxlen=60))
    wmed = float(np.median(wq)) if len(wq) >= 5 else (float(np.median([b - a + 1 for a, b in runs])) if runs else 30)
    dets = []
    for a, b in runs:
        w = b - a + 1
        edge = a <= 1 or b >= W - 2
        n = max(1, int(round(w / wmed))) if w > 1.9 * wmed else 1
        if n == 1 and not edge: wq.append(w)
        for i in range(n):
            xa, xb = a + i * w // n, a + (i + 1) * w // n
            ys, _ = np.nonzero(m[:, xa:xb])
            cy = ys.mean() if len(ys) else h / 2
            dets.append(dict(c=np.array([(xa + xb) / 2.0, cy]), area=int(len(ys)), edge=edge))
    state['r'] = wmed / 2
    return dets, m

def split_grey_metal(lab, x, y, shape, min_grey=2000, min_rest=1500):
    """Touching objects with no pinch between them (e.g. a steel bottle against a coloured pack) are still
    easy to tell apart by colour: metal is grey (almost no chroma), most products are coloured.
    Split a blob only if it holds one large, compact grey region AND a large coloured remainder."""
    L = lab[y, x, 0]; ch = np.hypot(lab[y, x, 1] - 128, lab[y, x, 2] - 128)
    if int(((ch < 14) & (L < 175)).sum()) < min_grey: return [(x, y)]
    g = np.zeros(shape, np.uint8); g[y, x] = ((ch < 14) & (L < 175))
    g = cv2.morphologyEx(g, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
    n, cc, st, _ = cv2.connectedComponentsWithStats(g)
    if n < 2: return [(x, y)]
    j = 1 + int(st[1:, 4].argmax())
    bw, bh, ga = st[j, 2], st[j, 3], st[j, 4]
    if ga < min_grey or ga / float(bw * bh) < 0.5 or len(x) - ga < min_rest or ga / len(x) < 0.25:
        return [(x, y)]
    ing = cc[y, x] == j
    return [(x[ing], y[ing]), (x[~ing], y[~ing])]

def detect(frame, state):
    lab = cv2.cvtColor(cv2.GaussianBlur(frame, (5, 5), 0), cv2.COLOR_BGR2LAB).astype(np.float32)
    med = np.median(lab[::4, ::4].reshape(-1, 3), axis=0)       # belt colour right now
    diff = lab - med; diff[..., 0] *= 0.25
    d = np.linalg.norm(diff, axis=2)
    thr = max(10.0, 5.0 * float(np.median(d[::4, ::4])))
    m = (d > thr).astype(np.uint8) * 255
    ko = state.get('open', 5)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((ko, ko), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    mask = np.zeros_like(m); cv2.drawContours(mask, cnts, -1, 255, -1)

    dist = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
    if state['r'] is None:                                    # learn typical object radius
        n, cc = cv2.connectedComponents(mask)
        mx = [dist[cc == i].max() for i in range(1, n)]
        if not mx: return [], mask
        state['r'] = float(np.median(mx))
    r = state['r']
    # one core per object: the part of each blob deeper than 60% of its own maximum depth.
    # A long object (banana) has one connected core; two touching objects have two (a pinch between them).
    n, cc = cv2.connectedComponents(mask)
    cmax = np.zeros(n, np.float32)
    np.maximum.at(cmax, cc.ravel(), dist.ravel())
    pk = ((dist > 0.6 * cmax[cc]) & (cc > 0))
    npk, pl = cv2.connectedComponents(pk.astype(np.uint8))
    if npk <= 1: return [], mask
    ys, xs = np.nonzero(mask)
    cs, rs = [], []
    for i in range(1, npk):
        py, px = np.nonzero((pl == i) & pk)
        if len(px) == 0: py, px = np.nonzero(pl == i)
        cs.append((px.mean(), py.mean())); rs.append(dist[py, px].max())
    cs, rs = np.array(cs), np.array(rs)
    idx = (np.hypot(xs[:, None] - cs[None, :, 0], ys[:, None] - cs[None, :, 1]) / rs[None]).argmin(1)
    H, W = mask.shape; dets = []
    for i in range(len(cs)):
        sel = idx == i
        if int(sel.sum()) < 0.3 * np.pi * r * r: continue
        parts = split_grey_metal(lab, xs[sel], ys[sel], mask.shape)
        for x, y in parts:
            area = len(x)
            edge = (x.min() <= 1 or x.max() >= W - 2) if state['ax'] == 0 else (y.min() <= 1 or y.max() >= H - 2)
            if not edge and area / (np.pi * rs[i] ** 2) < 1.4:   # compact blob -> refine radius estimate
                state['r'] = 0.95 * state['r'] + 0.05 * rs[i]
            dets.append(dict(c=np.array([x.mean(), y.mean()]), area=area, edge=edge, px=(x, y), gs=len(parts) > 1))
    return dets, mask

def belt_motion(gray, mask, prev, win):
    g = gray.copy()
    bg = mask == 0
    g[~bg | (cv2.dilate(mask, np.ones((15, 15), np.uint8)) > 0)] = g[bg].mean() if bg.any() else 0
    if prev is None: return g, None, 0.0
    (dx, dy), resp = cv2.phaseCorrelate(prev, g, win)
    return g, np.array([dx, dy]), resp

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", default="0"); ap.add_argument("--out", default="annotated.mp4")
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--axis", choices=["x", "y"], default="x", help="direction the belt moves in the image")
    ap.add_argument("--line", type=float, default=0.5, help="counting line position (0-1) along the axis")
    ap.add_argument("--px_per_cm", type=float, default=None, help="pixels per cm at --width (calibration)")
    ap.add_argument("--stop_thr", type=float, default=3.0, help="belt speed (px/s) under which it counts as stopped")
    ap.add_argument("--roi", default=None, help="y0,y1 as fractions of height: band of the belt to analyse, e.g. 0.68,0.86")
    ap.add_argument("--stab", type=float, default=0.0, help="use the top fraction of the frame (static scene) to cancel camera shake, e.g. 0.25")
    ap.add_argument("--gap", type=int, default=7, help="strip mode: max gap (px) inside one object")
    ap.add_argument("--keep", type=int, default=30, help="frames a lost track is remembered")
    ap.add_argument("--debug", action="store_true")
    ap.add_argument("--blob", action="store_true", help="top-down footage: use blob detection (with --roi to crop) instead of side-view strip mode")
    ap.add_argument("--open", type=int, default=5, help="blob mode: opening kernel (px) removing thin belt stripes")
    ap.add_argument("--show", action="store_true")
    a = ap.parse_args()
    ax = 0 if a.axis == "x" else 1
    src = int(a.video) if a.video.isdigit() else a.video
    cap = cv2.VideoCapture(src); live = isinstance(src, int)
    if not cap.isOpened():
        raise SystemExit(f"Could not open video '{a.video}'. Check the file name and that it is in this folder "
                         f"(run: ls). Current folder: {__import__('os').getcwd()}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    unit, k = ("cm/s", 1 / a.px_per_cm) if a.px_per_cm else ("px/s", 1.0)

    state = dict(r=None, ax=ax, gap=a.gap); tracks, nid, count = [], 0, 0
    prev_g, win, bq = None, None, collections.deque(maxlen=5)
    writer, idx, t0, t_prev, fps_s = None, 0, time.time(), None, 0.0
    C, prev_band, bwin = np.zeros(2), None, None
    events, alltracks, belts, seen = [], {}, [], 0

    while True:
        ok, raw = cap.read()
        if not ok: break
        tic = time.time()
        s = a.width / raw.shape[1]
        frame = cv2.resize(raw, None, fx=s, fy=s) if s < 1 else raw
        H, W = frame.shape[:2]
        t = (time.time() - t0) if live else idx / fps
        dt = (t - t_prev) if t_prev is not None else 1 / fps
        dt = max(dt, 1e-3)
        y0, y1 = (int(float(v) * H) for v in a.roi.split(",")) if a.roi else (0, H)
        crop = frame[y0:y1]
        gfull = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float32)
        cam = np.zeros(2)                                     # camera shake: shift of the static scene this frame
        if a.stab > 0:
            band = gfull[:max(8, int(a.stab * H))]
            if bwin is None: bwin = cv2.createHanningWindow((band.shape[1], band.shape[0]), cv2.CV_32F)
            if prev_band is not None:
                (cx, cy), cr = cv2.phaseCorrelate(prev_band, band, bwin)
                if cr > 0.1: cam = np.array([cx, cy])
            prev_band = band
        C += cam                                              # tracking is done in scene (stabilised) coordinates

        state['open'] = a.open
        dets, mask = (detect_strip if (a.roi and not a.blob) else detect)(crop, state)
        for d in dets: d['c'] = d['c'] + np.array([0, y0]) - C
        if win is None: win = cv2.createHanningWindow((W, y1 - y0), cv2.CV_32F)
        prev_g, shift, resp = belt_motion(gfull[y0:y1], mask, prev_g, win)
        belt_vec = None
        if shift is not None and resp > 0.03:                 # textured belt -> trust surface motion
            bq.append((shift[ax] - cam[ax]) / dt); belt_vec = np.zeros(2); belt_vec[ax] = float(np.median(bq))

        # ---- tracking ----
        r = state['r'] or 20
        for tr in tracks:
            v = tr.vel if tr.vel is not None else (belt_vec if belt_vec is not None else np.zeros(2))
            tr.pred = tr.pos + v * dt
        pairs = sorted((np.linalg.norm(tr.pred - d['c']), ti, di)
                       for ti, tr in enumerate(tracks) for di, d in enumerate(dets))
        used_t, used_d = set(), set()
        for dist_, ti, di in pairs:
            tr = tracks[ti]
            gate = 2.0 * r + (np.linalg.norm(tr.vel) * dt if tr.vel is not None else 0)
            if ti in used_t or di in used_d or dist_ > gate: continue
            used_t.add(ti); used_d.add(di)
            d = dets[di]; old = tr.pos[ax]
            tr.pos = d['c'].copy(); tr.missed = 0; tr.hits += 1; tr.path[idx] = tr.pos.copy()
            if d.get('gs'): tr.gsf.add(idx)
            if not d['edge']:
                tr.hist.append((t, tr.pos.copy()))
                if len(tr.hist) >= 3:
                    t0_, p0 = tr.hist[max(0, len(tr.hist) - 6)]
                    tr.vel = (tr.pos - p0) / max(t - t0_, 1e-3)
                    tr.speed = float(np.linalg.norm(tr.vel)); tr.sp.append(tr.speed)
            L = a.line * (W if ax == 0 else H)
            if not tr.counted and tr.hits >= 3 and (old - L) * (tr.pos[ax] - L) < 0:
                tr.counted = True; count += 1; tr.log = (round(t, 1), tr.id)
        for ti, tr in enumerate(tracks):
            if ti not in used_t:
                tr.missed += 1
                if tr.vel is not None: tr.pos = tr.pred
        for di, d in enumerate(dets):
            if di not in used_d:
                tracks.append(Track(nid, d['c'], t, d['edge'], idx)); nid += 1
        tracks = [tr for tr in tracks if tr.missed <= a.keep and -r < tr.pos[0] + C[0] < W + r and -r < tr.pos[1] + C[1] < H + r]

        # ---- belt speed (fallback: median speed of tracked objects) ----
        if belt_vec is not None: belt = abs(belt_vec[ax])
        else:
            sp = [tr.speed for tr in tracks if tr.missed == 0 and tr.vel is not None]
            belt = float(np.median(sp)) if sp else None
        stopped = belt is not None and belt < a.stop_thr
        if belt is not None: belts.append(belt)
        for tr in tracks:
            alltracks[tr.id] = tr
            if tr.log and tr.log not in events: events.append(tr.log)

        if idx % 10 == 0: seen = distinct_objects(alltracks.values(), r, ax)

        # ---- draw ----
        Lp = int(a.line * (W if ax == 0 else H) + C[ax])
        if ax == 0: cv2.line(frame, (Lp, 0), (Lp, H), (255, 255, 0), 1)
        else: cv2.line(frame, (0, Lp), (W, Lp), (255, 255, 0), 1)
        for tr in tracks:
            if tr.missed: continue
            c = (int(tr.pos[0] + C[0]), int(tr.pos[1] + C[1]))
            cv2.circle(frame, c, int(r), (0, 255, 0) if tr.counted else (0, 200, 255), 2)
            cv2.putText(frame, f"#{tr.id} {tr.speed * k:.1f}", (c[0] - 22, c[1] - int(r) - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        bs = "n/a" if belt is None else ("STOPPED" if stopped else f"{belt * k:.1f} {unit}")
        for i, txt in enumerate([f"Passed line: {count}", f"Seen: {seen}", f"Belt: {bs}", f"FPS: {fps_s:.0f}"]):
            cv2.putText(frame, txt, (10, 24 + 24 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4, cv2.LINE_AA)
            cv2.putText(frame, txt, (10, 24 + 24 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2, cv2.LINE_AA)
        if writer is None and a.out:
            writer = cv2.VideoWriter(a.out, cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
        if writer: writer.write(frame)
        if a.show:
            cv2.imshow("belt", frame)
            if cv2.waitKey(1) & 0xFF == ord('q'): break
        t_prev = t; idx += 1
        fps_s = 0.9 * fps_s + 0.1 / max(time.time() - tic, 1e-4) if fps_s else 1 / max(time.time() - tic, 1e-4)
        if idx % 30 == 0:
            print(f"t={t:5.1f}s count={count} belt={bs}")
    seen = distinct_objects(alltracks.values(), state["r"] or 20, ax)
    if a.debug:
        for i, tr in sorted(alltracks.items()):
            if tr.hits >= 20: print(f"  #{i}: frames {min(tr.path)}-{max(tr.path)} hits {tr.hits} x {tr.path[min(tr.path)][0]:.0f}->{tr.path[max(tr.path)][0]:.0f} y {tr.path[min(tr.path)][1]:.0f} split={tr.nomerge}")
    print(f"track IDs created: {nid}  ->  distinct objects seen (duplicates merged): {seen}")
    print("counted at (time s, track id):", events)
    mv = [b for b in belts if b >= a.stop_thr]
    if belts:
        print(f"belt: stopped {100 * (1 - len(mv) / len(belts)):.0f}% of the time; while moving median {np.median(mv) * k:.1f} {unit}, max {max(mv) * k:.1f} {unit}")
    print("per-object median speed while moving:")
    for i, tr in sorted(alltracks.items()):
        v = [x for x in tr.sp if x >= a.stop_thr]
        if len(v) > 15: print(f"  #{i}: {np.median(v) * k:.1f} {unit}{'  (counted)' if tr.counted else ''}")
    print(f"FINAL COUNT: {count}   (avg processing {fps_s:.0f} FPS)")
    if writer: writer.release()

if __name__ == "__main__":
    main()
