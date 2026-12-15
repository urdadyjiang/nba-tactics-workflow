"""NBA jersey decoder. Exact CTC likelihoods for one- and two-character roster strings, including repeated digits."""
from detect import *
from p0 import roster

def decode(logits, words, keys):
    # batch CTC forward algorithm, real blank index is zero.
    logits = logits.astype('d')
    result = []
    for word in words:
        ids = [0]
        for c in word:
            ids.extend([keys.index(c), 0])
        f = np.zeros((len(logits), len(ids)))
        f[:, 0] = 1
        jumps = np.array([j > 1 and ids[j] != 0 and (ids[j] != ids[j - 2]) for j in range(len(ids))])
        for step in logits.transpose(1, 0, 2):
            g = f.copy()
            g[:, 1:] += f[:, :-1]
            g[:, 2:] += f[:, :-2] * jumps[2:]
            f = g * step[:, ids]
        result.append(f[:, -2:].sum(1))
    return np.array(result).T

def run(k, book):
    D = json.load(open(k + '/features.json'))
    V = cv.VideoCapture(D['source'])
    words = sorted(set((n for tm in roster(book).values() for n in tm)))
    s = sess('rec.onnx')
    keys = [''] + s.get_modelmeta().custom_metadata_map['character'].split('\n')
    batch = []
    samples = []
    out = {}
    for j, r in enumerate(D['rows']):
        if j:
            for _ in range(D['step'] - 1):
                V.grab()
        im = V.read()[1]
        scale = im.shape[1] / 960
        for c, p, x, y, w, h in r['det']:
            if c != 2 or p < 0.3 or min(w, h) < 4 or (not r['men']):
                continue
            costs = []
            for m, u, v in r['men']:
                l, t, b, a = m['box']
                costs.append(np.hypot((x + w / 2 - u) / (0.18 * a), (y + h / 2 - v) / (0.125 * a)))
            id = int(np.argmin(costs))
            if costs[id] > 1.28 or (len(costs) > 1 and sorted(costs)[1] - costs[id] < 0.11):
                continue
            a, b, X, Y = np.rint(np.array([x - 0.23 * h, y - 0.16 * h, x + w + 0.23 * h, y + 1.16 * h]) * scale).astype(int)
            crop = im[max(b, 0):Y, max(a, 0):X]
            if not crop.size:
                continue
            crop = cv.cvtColor(crop, cv.COLOR_BGR2GRAY)
            if np.median(crop) < 127:
                crop = 255 - crop
            crop = cv.normalize(crop, None, 0, 255, cv.NORM_MINMAX)
            aa = np.zeros((3, 48, 96), 'f')
            W = min(90, max(46, round(57 * crop.shape[1] / crop.shape[0])))
            aa[:, :, :W] = cv.resize(crop, (W, 48), interpolation=cv.INTER_CUBIC).astype('f') / 127.5 - 1
            batch.append(aa)
            samples.append((str(j) + '/' + str(id), p))
    for j in range(0, len(batch), 32):
        z = s.run(None, {s.get_inputs()[0].name: np.stack(batch[j:j + 32])})[0]
        for (key, p), q in zip(samples[j:j + 32], decode(z, words, keys)):
            best = q.argsort()[::-1]
            i = best[0]
            if q[i] > 0.28 and q[i] > 3 * q[best[1]]:
                out[key] = [words[i], round(float(q[i] * p), 4)]
    json.dump(out, open(k + '/digits.json', 'w'))
    print(k, len(out), flush=True)
if __name__ == '__main__':
    run(*sys.argv[1:])
