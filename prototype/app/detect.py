import numpy as np, cv2 as cv, onnxruntime as ort, sys, json, os, glob, time, hashlib
from pathlib import Path
cv.setNumThreads(1)

def sess(n):
    o = ort.SessionOptions()
    o.intra_op_num_threads = 4
    o.log_severity_level = 3
    return ort.InferenceSession(n, o, providers=['CPUExecutionProvider'])

def pose(s, im):
    a = np.full((640, 640, 3), 114, np.uint8)
    a[140:500] = cv.resize(im, (640, 360))[:, :, ::-1]
    p = s.run(None, {s.get_inputs()[0].name: a.transpose(2, 0, 1)[None].astype('f') / 255})[0][0].T
    r = p[p[:, 4].argmax()]
    x = r[5:].reshape(-1, 3).copy()
    x[:, 1] -= 140
    x[:, :2] *= 1.5
    return [float(r[4]), x.tolist()]

def detect(s, im):
    a = np.full((800, 800, 3), 114, np.uint8)
    a[:450] = cv.resize(im, (800, 450), interpolation=cv.INTER_AREA)
    r = s.run(None, {s.get_inputs()[0].name: a.transpose(2, 0, 1)[None].astype('f')})[0][0]
    cls = r[:, 5:].argmax(1)
    conf = r[:, 4] * r[:, 5:].max(1)
    b = r[:, :4] * 1.2
    b[:, :2] -= b[:, 2:] / 2
    return [[int(cls[k]), round(float(conf[k]), 4)] + b[k].round(2).tolist() for ids, th in [([3, 4, 5, 6, 7], 0.12), ([0, 1], 0.035), ([2], 0.15), ([9], 0.15)] for k in cv.dnn.NMSBoxes(b, (conf * np.isin(cls, ids)).astype('f'), th, 0.48)]
if __name__ == '__main__':
    f, root = sys.argv[1:3]
    os.makedirs(root, exist_ok=True)
    s = sess('m.onnx')
    k = sess('weights.onnx')
    v = cv.VideoCapture(f)
    fps = v.get(5)
    step = round(fps / 10)
    n = int(v.get(7))
    assert abs(v.get(3) / v.get(4) - 16 / 9) < 0.01
    t = time.time()
    D = dict(source=Path(f).name, sha=hashlib.sha256(Path(f).read_bytes()).hexdigest(), n=n, fps=fps, step=step, rows=[])
    for i in range(n):
        assert v.grab()
        if i % step:
            continue
        im = v.retrieve()[1]
        row = dict(i=i, det=detect(s, im), pose=pose(k, im) if i % (2 * step) == 0 else None)
        D['rows'].append(row)
        if i % (step * 10) == 0:
            print(i, round(time.time() - t, 2), flush=True)
            json.dump(D, open(root + '/raw.json', 'w'))
    D['seconds'] = time.time() - t
    json.dump(D, open(root + '/raw.json', 'w'))
