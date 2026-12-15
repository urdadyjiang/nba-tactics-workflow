"""Appearance and inter-frame camera motion. No labels or case-specific anchors."""
from detect import *

def motion(im, nxt, men):
    mask = np.zeros_like(im)
    mask[82:425, 20:-20] = 255
    for m, u, v in men:
        x, y, w, h = map(int, m['box'])
        cv.rectangle(mask, (x - 4, y - 4), (x + w + 4, y + h + 4), 0, -1)
    a = cv.goodFeaturesToTrack(im, 600, 0.007, 10, mask=mask)
    if a is None or len(a) < 20:
        return None

    def flow(I, J, P):
        return cv.calcOpticalFlowPyrLK(I, J, P, None, winSize=(25, 25), maxLevel=3)
    b, q, e = flow(im, nxt, a)
    c, t, _ = flow(nxt, im, b)
    ok = (q[:, 0] > 0) & (t[:, 0] > 0) & (np.linalg.norm(a - c, axis=2)[:, 0] < 1.8) & (e[:, 0] < 34)
    if sum(ok) < 22:
        return None
    M, ix = cv.estimateAffinePartial2D(a[ok], b[ok], ransacReprojThreshold=2.8, maxIters=1000)
    if M is None or int(ix.sum()) < 20 or ix.mean() < 0.44 or (not 0.85 < np.linalg.det(M[:, :2]) < 1.18):
        return None
    return dict(H=np.vstack([M, [0, 0, 1]]).tolist(), n=int(ix.sum()), ratio=round(float(ix.mean()), 3))

def process(root, s):
    D = json.load(open(root + '/features.json'))
    assert hashlib.sha256(Path(D['source']).read_bytes()).hexdigest() == D['sha']
    v = cv.VideoCapture(D['source'])
    B = []
    vectors = []
    prev = None
    shifts = []
    colors = []

    def compute():
        a = np.zeros((16, 3, 256, 128), 'f')
        for i, x in enumerate(B):
            a[i] = ((x[:, :, ::-1] / 255.0 - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]).transpose(2, 0, 1)
        z = s.run(None, {s.get_inputs()[0].name: a})[0][:len(B)]
        vectors.extend(z / np.maximum(np.linalg.norm(z, axis=1, keepdims=True), 1e-06))
        B.clear()
    for r in D['rows']:
        if r['i']:
            for _ in range(D['step'] - 1):
                v.grab()
        im = v.read()[1]
        g = cv.cvtColor(cv.resize(im, (960, 540)), cv.COLOR_BGR2GRAY)
        shifts.append(motion(prev, g, last) if prev is not None else None)
        prev = g
        last = r['men']
        for m, u, yc in last:
            x, y, w, h = np.array(m['box']) * im.shape[1] / 960
            patch = cv.resize(im[max(0, int(y)):int(y + h), max(0, int(x)):int(x + w)], (128, 256))
            B.append(patch)
            # A brightness contrast with independent blue chroma, restrict to centre of the torso.
            torso = patch[50:136, 43:85].astype(float)
            col = np.mean(torso, axis=2)
            C = torso[:, :, 0] - torso[:, :, 2]
            colors.append([float((col > 155).mean() - (col < 92).mean()), float((C > 42).mean()), float(np.median(col))])
            if len(B) == 16:
                compute()
    if B:
        compute()
    np.savez_compressed(root + '/obs.npz', vectors=np.array(vectors), colors=colors, sha=D['sha'])
    json.dump(shifts, open(root + '/motion.json', 'w'))
    print(root, len(vectors), sum((bool(j) for j in shifts)), flush=True)
if __name__ == '__main__':
    s = sess('reid.onnx')
    for root in sys.argv[1:]:
        process(root, s)
