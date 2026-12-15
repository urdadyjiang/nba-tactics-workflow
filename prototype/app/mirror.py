from detect import *
from cal import obs, fit

def run(k):
    D = json.load(open(k + '/features.json'))
    v = cv.VideoCapture(D['source'])
    out = {}
    s = None
    pairs = [(0, 27), (1, 28), (2, 29), (3, 30), (6, 26), (7, 24), (8, 25), (9, 21), (10, 22), (11, 23), (12, 18), (13, 19), (15, 15), (16, 16)]
    for j, r in enumerate(D['rows']):
        if j:
            for _ in range(D['step'] - 1):
                v.grab()
        v.grab()
        if not r['pose'] or (len(obs(r)[0]) >= 6 and fit(r) is not None):
            continue
        if not s:
            s = sess('weights.onnx')
        c, p = pose(s, cv.flip(v.retrieve()[1], 1))
        q = np.zeros((33, 3))
        for a, b in pairs:
            q[a] = p[b]
            q[b] = p[a]
        q[:, 0] = 960 - q[:, 0]
        z = dict(r, pose=[c, q.tolist()])
        if fit(z) is not None and len(obs(z)[0]) >= len(obs(r)[0]):
            out[j] = z['pose']
    json.dump(out, open(k + '/mirror.json', 'w'))
    print(k, len(out), flush=True)
if __name__ == '__main__':
    for k in sys.argv[1:]:
        run(k)
