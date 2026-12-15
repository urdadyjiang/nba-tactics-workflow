"""Generate a review cut from saved predictions without hand-picked times or a playbook."""
import sys, json, hashlib, math, re
from pathlib import Path
import numpy as np, sherpa_onnx as so
from scipy.io import wavfile
from scipy.signal import sosfilt, butter
import video
from audit import audit, load

def number(x):
    return str(x.get('number') or '') + '号' if x.get('number') else '一名球员'

def spoken(text):

    def number(m):
        a, _, b = m[0].partition('.')
        digits = '零一二三四五六七八九'
        n = int(a)
        x = ('' if n < 20 else digits[n // 10]) + '十' + (digits[n % 10] if n % 10 else '') if 10 <= n < 100 else ''.join((digits[int(c)] for c in a))
        return x + ('点' + ''.join((digits[int(c)] for c in b)) if b else '')
    return re.sub('\\d+(?:\\.\\d+)?', number, text)

def build(root, model):
    audit(root)
    k = Path(root)
    D = load(k / 'pred.json')
    F = D['frames']
    points = load(k / 'p1.json')['points']
    r = load(k / 'review.json')
    if not points:
        raise ValueError('没有足够的证据生成回放')
    assert D['fps'] == 60 and 240 <= D['n'] < 2400
    assert hashlib.sha256(Path(D['source']).read_bytes()).hexdigest() == D['sha']

    def player(i, t):
        return next((p for p in F[i]['players'] if p['id'] == t), {})
    shot = next((e for e in D['events'] if e['type'] == 'shot'))
    # Require sustained transition across the center line toward the shooting end.
    s = player(shot['start'], shot['actor'])
    side = -1 if s.get('xy') and s['xy'][0] < 47 else 1
    x = []
    for i in range(shot['start']):
        u = player(i, F[i]['owner'])
        if u.get('xy') and u.get('team') == s.get('team'):
            x.append((i, side * (u['xy'][0] - 47)))
    cross = next((F[x[j][0]]['i'] for j in range(1, len(x) - 2) if x[j - 1][1] < 0 and x[j][0] - x[j - 1][0] <= 3 and (min((b for _, b in x[j:j + 3])) >= 0)), 0)
    chapters = []

    def add(lo, hi, title, cap, text, focus=[]):
        chapters.append(dict(lo=max(0, lo), hi=min(D['n'] - 1, hi), title=title, cap=cap, voice=text, auto=True, focus=focus))
    add(cross if D['n'] - cross >= 240 else 0, D['n'] - 1, '自动初剪   /   看出手前的空间', '过线按持球人坐标估算。橙点标记球权，出手后请看左图。', '先看一遍，球是怎么到出手人手里的？')
    add(0, D['n'] - 1, '连续回看   /   从片头开始', '未使用人工起止点。首次观察到的球权可能晚于真正的发起。', '倒回片头，注意持球人身边，还有远端的队友。')
    byref = {p['id']: p for p in points}
    for p in points:
        a, b = p['frames']
        detail = p['detail']
        tag = p['id'] + '   /   '
        nums = re.findall('(?<![T\\d])(\\d+)号', detail)

        def show(title, cap, voice):
            add(a - 24, b + 24, tag + title, cap, voice, nums[:4])
        if '与队友' in detail and '接近' in detail and (len(nums) >= 3):
            h, u, d = nums[:3]
            show('起手候选', h + ' 号持球，' + u + ' 号进入附近。是否接触需要复核。', f'先看{h}号和{u}号靠近的这一刻。看防守的{d}号，接下来是怎么走的。')
        if '第二名防守人' in detail and len(nums) >= 3:
            show('防守变化', nums[1] + ' 号和 ' + nums[2] + ' 号都在持球人附近。仅凭距离无法确认包夹。', f'注意{nums[2]}号和球的距离。两个人都在附近，能不能算包夹？还得看他们接下来跟谁。')
        if '球权变化' in detail and 'T' not in detail.split('。')[0] and (len(nums) >= 2):
            show('传球候选', detail.split('。')[0], f'这里，球权可能从{nums[0]}号转到了{nums[1]}号。')
        if detail.startswith('无球') and nums:
            show('无球移动', detail.split('，')[0] + '。防守人是否跟随需要看左图。', f'再看无球的{nums[0]}号。他从一侧移动到另一侧，附近的防守人有没有被带走？')
        if detail.startswith('终结者'):
            obs = next((q['text'] for q in r['observations'] if q['ref'] == p['id']), None)
            if obs:
                speech = obs.replace('→', '变到').replace('从本段控球开始至出手', '从接球到出手')
                show('出手空间', obs, speech)
    add(shot['frames'][0] - 12, shot['frames'][1] + 60, '出手回看', '自动分析不判进球，也不推断教练意图。', '最后，看看出手时的干扰，再看球的结果。')
    out = Path(str(k) + '_auto')
    out.mkdir(exist_ok=True)
    (out / 'pred.json').write_bytes((k / 'pred.json').read_bytes())
    d = str(model).rstrip('/') + '/'
    m = so.OfflineTtsKokoroModelConfig(model=d + 'model.onnx', voices=d + 'voices.bin', tokens=d + 'tokens.txt', lexicon=d + 'lexicon-zh.txt', data_dir=d + 'espeak-ng-data', dict_dir=d + 'dict', lang='zh')
    t = so.OfflineTts(so.OfflineTtsConfig(model=so.OfflineTtsModelConfig(kokoro=m, num_threads=3)))
    audio = []
    at = 0
    for i, e in enumerate(chapters):
        e['voice'] = spoken(e['voice'])
        sig = np.array(t.generate(e['voice'], sid=59, speed=1.075).samples, dtype=float)
        sig = sosfilt(butter(2, 70, 'highpass', fs=24000, output='sos'), sig)
        sig = 0.93 * np.tanh(sig * 0.16 / max(np.sqrt(np.mean(sig * sig)), 1e-06))
        n = (e['hi'] - e['lo'] + 2) // 2 if i < 2 else max(math.ceil(len(sig) / 800) + 15, math.ceil((e['hi'] - e['lo']) / 1.3))
        if len(sig) + 2400 > n * 800:
            raise ValueError('配音长于原速片段')
        audio.append(np.pad(sig, (2400, n * 800 - len(sig) - 2400)))
        e.update(start=at, n=n)
        at += n
    wavfile.write(out / 'audio.wav', 24000, np.int16(np.concatenate(audio) * 32767))
    (out / 'edit.json').write_text(json.dumps(chapters, ensure_ascii=False, indent=2))
    video.run(str(out))
if __name__ == '__main__':
    build(*sys.argv[1:])
