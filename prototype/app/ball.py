from detect import *

def extra(root, s):
    D = json.load(open(root + '/raw.json'))
    v = cv.VideoCapture(D['source'])
    extra = {}
    for r in D['rows']:
        if r['i']:
            for _ in range(D['step'] - 1):
                v.grab()
        if not v.grab():
            break
        if any((c == 0 and p > 0.4 for c, p, *_ in r['det'])):
            continue
        im = cv.resize(v.retrieve()[1], (1440, 810))
        a = np.stack([im[:800, x:x + 800] for x in (0, 640)])
        out = []
        for x0, crop in zip((0, 640), a):
            z = s.run(None, {s.get_inputs()[0].name: crop.transpose(2, 0, 1)[None].astype('f')})[0][0]
            scores = z[:, 4] * z[:, 5]
            b = z[:, :4].copy()
            b[:, :2] -= b[:, 2:] / 2
            for k in cv.dnn.NMSBoxes(b, scores, 0.085, 0.47):
                x, y, w, h = map(float, b[k])
                if 7 < w < 45 and 7 < h < 45:
                    out.append([0, float(scores[k]), (x + x0) / 1.5, y / 1.5, w / 1.5, h / 1.5])
        extra[r['i']] = out
    json.dump(extra, open(root + '/extra.json', 'w'))
if __name__ == '__main__':
    s = sess('m.onnx')
    for root in sys.argv[1:]:
        extra(root, s)
