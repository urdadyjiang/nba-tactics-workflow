import cv2 as cv, numpy as np
from scipy.optimize import least_squares
from scipy.ndimage import gaussian_filter1d
# world feet, x=0 left baseline, y=0 far sideline. Only unambiguous keypoint classes used.
K = {0: (0, 0), 1: (0, 3), 2: (0, 17), 3: (0, 33), 6: (5.25, 25), 7: (14.2, 3), 8: (14.2, 47), 9: (19, 17), 10: (19, 25), 11: (19, 33), 12: (28, 0), 13: (29, 25), 15: (47, 0), 16: (47, 25), 18: (66, 0), 19: (65, 25), 21: (75, 17), 22: (75, 25), 23: (75, 33), 24: (79.8, 3), 25: (79.8, 47), 26: (88.75, 25), 27: (94, 0), 28: (94, 3), 29: (94, 17), 30: (94, 33)}

def Hcam(p, z=0):
    x, y, h, a, b, f = p
    u, v = (np.sin(a), np.cos(a))
    s, c = (np.sin(b), np.cos(b))
    T = np.array([[1, 0, -x], [0, 1, -y], [0, 0, z - h]])
    R = np.array([[v, u, 0], [-s * u, s * v, -c], [c * u, -c * v, -s]])
    return np.array([[f, 0, 480], [0, f, 270], [0, 0, 1]]) @ R @ T

def proj(H, points):
    return cv.perspectiveTransform(np.float64(points).reshape(-1, 1, 2), H).reshape(-1, 2)

def obs(r):
    c, q = r['pose']
    ids = [i for i in K if q[i][2] > 0.37]
    return (np.float64([K[i] for i in ids]), np.float64([q[i][:2] for i in ids]), next(([x + w / 2, y + h / 2] for k, p, x, y, w, h in r['det'] if k == 9 and p > 0.55), None))

def fit(row, prior=None):
    X, U, rim = obs(row)
    if len(X) < 4 or row['pose'][0] < 0.27:
        return
    start = np.array([47, 108, 31]) if prior is None else prior
    angle = np.arctan2(np.median(X[:, 0] + (480 - U[:, 0]) / 16) - start[0], start[1] - 25)
    pitch = np.arctan2(start[2], np.hypot(start[1] - 25, np.median(X[:, 0]) - start[0]))
    lo = [34, 73, 13, -0.85, 0.08, 450]
    hi = [60, 175, 69, 0.85, 0.72, 4000]

    def res(p):
        r = (proj(Hcam(p), X) - U).ravel()
        if rim is not None:
            r = np.r_[r, (proj(Hcam(p, 10), [(5.25 if rim[0] < 480 else 88.75, 25)])[0] - rim) * 1.4]
        return np.r_[r, (p[:3] - start) / ([3, 10, 4] if prior is None else [0.35, 1.3, 0.5]) * 6]
    t = least_squares(res, [*start, angle, pitch, 1480], loss='soft_l1', f_scale=12, bounds=(lo, hi), max_nfev=40).x
    e = np.linalg.norm(proj(Hcam(t), X) - U, axis=1)
    if np.median(e) < 21 and sum(e < 24) >= 4:
        return t

def calibrate(rows):
    key = [r for r in rows if r['pose']]
    ini = [fit(r) for r in key]
    good = [p[:3] for p in ini if p is not None]
    if not good:
        return [None] * len(rows)
    prior = np.median(good, axis=0)
    ref = [fit(r, prior) for r in key]
    ids = np.array([i * 2 for i, p in enumerate(ref) if p is not None])
    if not len(ids):
        return [None] * len(rows)
    P = np.array([p for p in ref if p is not None])
    P = gaussian_filter1d(P, 0.59, axis=0, mode='nearest')
    out = []
    for i, r in enumerate(rows):
        if min(abs(ids - i)) > 3:
            out.append(None)
            continue
        p = [np.interp(i, ids, x) for x in P.T]
        H = Hcam(p)
        d = dict(H=H.tolist(), kind='fit' if i in ids else 'interp')
        if i in ids:
            X, U, rim = obs(r)
            e = np.linalg.norm(proj(H, X) - U, axis=1)
            d.update(medpx=float(np.median(e)), n=len(e), inliers=int(sum(e < 20)))
        out.append(d)
    return out
if __name__ == '__main__':
    import json, sys
    for root in sys.argv[1:]:
        rows = json.load(open(root + '/raw.json'))['rows']
        C = calibrate(rows)
        print(root, len(C), sum((x != None for x in C)), np.median([x['medpx'] for x in C if x and 'medpx' in x]))
        for c, r in zip(C[::10], rows[::10]):
            if not c:
                print(r['i'], '?')
                continue
            H = np.array(c['H'])
            print(r['i'], round(c.get('medpx', -1)), proj(H, [(0, 0), (19, 17), (19, 33), (47, 25), (75, 17), (75, 33)]).round().astype(int).tolist())
