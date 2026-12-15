from detect import *

def recognize(s, imgs):
    keys = [''] + s.get_modelmeta().custom_metadata_map['character'].split('\n') + [' ']
    for j in range(0, len(imgs), 24):
        a = np.zeros((len(imgs[j:j + 24]), 48, 96, 3), 'f')
        for ix, img in enumerate(imgs[j:j + 24]):
            w = min(96, max(32, round(img.shape[1] * 48 / img.shape[0])))
            a[ix, :, :w] = cv.resize(img, (w, 48), interpolation=cv.INTER_CUBIC).astype('f') / 127.5 - 1
        p = s.run(None, {s.get_inputs()[0].name: a.transpose(0, 3, 1, 2)})[0]
        for z in p:
            ix = z.argmax(1)
            ix = np.where((ix != 0) & (ix != np.roll(ix, 1)) | (ix != 0) & (np.arange(len(ix)) == 0))[0]
            word = ''.join((keys[z[i].argmax()] for i in ix))
            yield ([word, round(float(z[ix].max(1).mean()), 3)] if len(ix) else ['', 0])

def features(root):
    D = json.load(open(root + '/raw.json'))
    assert 'seconds' in D
    v = cv.VideoCapture(D['source'])
    s = sess('rec.onnx')
    assert hashlib.sha256(Path(D['source']).read_bytes()).hexdigest() == D['sha']
    batch = []
    targets = []
    old = None
    for r in D['rows']:
        if r['i']:
            for _ in range(D['step'] - 1):
                v.grab()
        im = v.read()[1]
        scale = im.shape[1] / 960
        thumb = cv.resize(im, (960, 540))
        g = cv.cvtColor(thumb, cv.COLOR_BGR2GRAY)
        if old is not None:
            q, valid, err = cv.calcOpticalFlowPyrLK(old, g, pts, None, winSize=(21, 21), maxLevel=3)
            for (u, _, _), vel, ok in zip(prev['men'], (q - pts).reshape(-1, 9, 2), valid.reshape(-1, 9)):
                if ok.sum() >= 4:
                    u['motion'] = np.median(vel[ok > 0], axis=0).tolist()
        r['men'] = []
        ps = []
        for c, p, x, y, w, h in r['det']:
            if not (3 <= c <= 7 and p >= 0.21 and (40 < h < 260) and (x + w / 2 > 0) and (x + w / 2 < 960)):
                continue
            fg = thumb[max(0, int(y + 0.2 * h)):int(y + 0.56 * h), max(0, int(x + 0.3 * w)):int(x + 0.7 * w)]
            if not fg.size:
                continue
            l = cv.cvtColor(fg, cv.COLOR_BGR2GRAY)
            white = float((l > 166).mean() - (l < 95).mean())
            u = dict(box=[x, y, w, h], conf=p, class_id=c, color=white, readings=[])
            r['men'].append([u, x + w * 0.5, y + h * 0.335])
            ps.extend([(x + w * i, y + h * j) for i in [0.36, 0.5, 0.64] for j in [0.23, 0.36, 0.52]])
        pts = np.float32(ps).reshape(-1, 1, 2) if ps else None
        old = g if ps else None
        prev = r
        for c, p, x, y, w, h in r['det']:
            if c != 2 or p < 0.28 or min(w, h) < 4 or (not ps):
                continue

            def dist(m):
                return np.hypot(m[1] - x - w / 2, m[2] - y - h / 2) / m[0]['box'][3]
            m = min(r['men'], key=dist)
            if dist(m) > 0.24:
                continue
            readings = []
            m[0]['readings'].append([p, readings])
            for pad in [0.1, 0.24]:
                x1, y1, x2, y2 = np.rint(np.array([x - pad * h, y - pad * h, x + w + pad * h, y + h + pad * h]) * scale).astype(int)
                crop = im[max(0, y1):y2, max(x1, 0):x2]
                if not crop.size:
                    continue
                batch.append(crop.copy())
                targets.append(readings)
                if pad == 0.24:
                    mono = cv.cvtColor(crop, cv.COLOR_BGR2GRAY)
                    if np.median(mono) < 128:
                        mono = 255 - mono
                    batch.append(cv.cvtColor(cv.normalize(mono, None, 0, 255, cv.NORM_MINMAX), cv.COLOR_GRAY2BGR))
                    targets.append(readings)
    for dest, val in zip(targets, recognize(s, batch)):
        dest.append(val)
    json.dump(D, open(root + '/features.json', 'w'))
if __name__ == '__main__':
    features(sys.argv[1])
