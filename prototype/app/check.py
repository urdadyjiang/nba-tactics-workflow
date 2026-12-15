from pathlib import Path
import json, sys, cv2 as cv, numpy as np, subprocess
cv.setNumThreads(1)

def check(k, asr):
    root = Path(k)
    D = json.load(open(root / 'pred.json'))
    edit = json.load(open(root / 'edit.json'))
    timeline = json.load(open(root / 'timeline.json'))
    indexes = {'e': [0, 24, 55, 112, 171, 189, 231, 250, 266, 308, 369, 515] + [z['start'] + z['n'] // 2 for z in edit[2:]], 'a': [0, 42, 100, 137, 177, 204, 245, 259, 665, 932, 1260, 1520, 1960], 'b': [0, 40, 75, 146, 158, 210, 247, 330], 'c': [0, 50, 104, 130, 153, 175, 195, 225]}[k]
    v = cv.VideoCapture(k + '.mp4')
    src = cv.VideoCapture(D['source'])
    s = []
    checks = []
    n = 0
    while v.grab():
        if n in indexes:
            im = v.retrieve()[1]
            i = timeline[n]
            src.set(1, i)
            raw = cv.resize(src.read()[1], (960, 540), interpolation=cv.INTER_AREA)
            err = float(cv.absdiff(raw, im[102:642, 30:990]).mean())
            assert err < 12, (i, err)
            cv.imwrite(k + str(n) + '.jpg', im, [1, 94])
            f = D['frames'][round(i / 6)]
            checks.append(dict(frame=n, source=i, mae=round(err, 3), owner=f['owner'], on_court=sum((x['xy'] != None for x in f['players'])), est=[x['id'] for x in f['players'] if x['kind'] == 'gap']))
            s.append(cv.resize(im, (464, 261), interpolation=cv.INTER_AREA))
        n += 1
    assert n == len(timeline)
    if len(s) % 2:
        s.append(np.zeros_like(s[0]))
    for a in range(0, len(s), 8):
        cv.imwrite('sheet' + k + str(a) + '.jpg', np.vstack([np.hstack(s[j:j + 2]) for j in range(a, min(len(s), a + 8), 2)]))
    w = np.frombuffer(subprocess.check_output(['ffmpeg', '-v', 'error', '-i', k + '.mp4', '-f', 'f32le', '-ar', '16000', '-ac', '1', '-']), np.float32)
    assert abs(len(w) / 16000 - n / 30) < 0.08
    logs = []
    for e in edit:
        z = w[round(e['start'] / 30 * 16000):round((e['start'] + e['n']) / 30 * 16000)]
        db = round(10 * np.log10(float(np.mean(z * z))), 2)
        assert -36 < db < -5
        rec = dict(db=db)
        if asr:
            stream = asr.create_stream()
            stream.accept_waveform(16000, np.pad(z, (3000, 5000)))
            asr.decode_stream(stream)
            rec.update(asr=stream.result.text)
        logs.append(rec)
    out = dict(count=n, seconds=n / 30, audio=logs, checked=checks)
    print(k, logs, flush=True)
    json.dump(out, open(root / 'check.json', 'w'), ensure_ascii=False, indent=2)
if __name__ == '__main__':
    asr = None
    if len(sys.argv) > 1:
        import sherpa_onnx as so
        d = Path(sys.argv[1])
        asr = so.OfflineRecognizer.from_sense_voice(model=str(d / 'model.int8.onnx'), tokens=str(d / 'tokens.txt'), num_threads=3, language='zh', use_itn=False)
    for k in 'e':
        check(k, asr)
