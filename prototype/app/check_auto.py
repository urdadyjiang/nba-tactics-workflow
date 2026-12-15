from check import *
import importlib

def verify(k, model=None):
    root = Path(k)
    D = json.load(open(root / 'pred.json'))
    edit = json.load(open(root / 'edit.json'))
    timeline = json.load(open(root / 'timeline.json'))
    indexes = [0] + [edit[1]['start'] + int((i + 1) / 2) for i in (4, 88, 210, 282, 380, 498, 534, 618, 654) if i < D['n']] + [z['start'] + z['n'] // 2 for z in edit[2:]]
    v = cv.VideoCapture(k + '.mp4')
    src = cv.VideoCapture(D['source'])
    checks = []
    n = 0
    sheet = []
    s = []
    while v.grab():
        if n in indexes:
            im = v.retrieve()[1]
            i = timeline[n]
            src.set(1, i)
            raw = cv.resize(src.read()[1], (960, 540), interpolation=cv.INTER_AREA)
            err = float(cv.absdiff(raw, im[102:642, 30:990]).mean())
            assert err < 12, (i, err)
            cv.imwrite(k + '/img' + str(i) + '.jpg', im, [1, 93])
            f = D['frames'][round(i / 6)]
            checks.append(dict(frame=n, source=i, mae=round(err, 3), owner=f['owner'], on_court=sum((x['xy'] != None for x in f['players'])), est=[x['id'] for x in f['players'] if x['kind'] == 'gap']))
            s.append(cv.resize(im, (464, 261), interpolation=cv.INTER_AREA))
        n += 1
    assert n == len(timeline)
    if len(s) % 2:
        s.append(np.zeros_like(s[0]))
    for a in range(0, len(s), 8):
        cv.imwrite(k + '/sheet' + str(a) + '.jpg', np.vstack([np.hstack(s[j:j + 2]) for j in range(a, min(len(s), a + 8), 2)]))
    w = np.frombuffer(subprocess.check_output(['ffmpeg', '-v', 'error', '-i', k + '.mp4', '-f', 'f32le', '-ar', '16000', '-ac', '1', '-']), np.float32)
    assert abs(len(w) / 16000 - n / 30) < 0.08
    logs = []
    if model:
        import sherpa_onnx as so
        d = Path(model)
        asr = so.OfflineRecognizer.from_sense_voice(model=str(d / 'model.int8.onnx'), tokens=str(d / 'tokens.txt'), num_threads=3, language='zh', use_itn=False)
    for e in edit:
        z = w[round(e['start'] / 30 * 16000):round((e['start'] + e['n']) / 30 * 16000)]
        db = round(10 * np.log10(float(np.mean(z * z))), 2)
        assert -36 < db < -5
        rec = dict(db=db)
        if model:
            stream = asr.create_stream()
            stream.accept_waveform(16000, np.pad(z, (3000, 5000)))
            asr.decode_stream(stream)
            rec.update(asr=stream.result.text)
        logs.append(rec)
    out = dict(count=n, seconds=n / 30, audio=logs, checked=checks)
    print(k, logs, flush=True)
    json.dump(out, open(root / 'check.json', 'w'), ensure_ascii=False, indent=2)
if __name__ == '__main__':
    verify(*sys.argv[1:])
