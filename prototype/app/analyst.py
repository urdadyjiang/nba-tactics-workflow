"""Tactics evidence derived exclusively from pred.json. No script, box score or video edits are read."""
from possession import *
import hashlib

def collect(D):
    F = D['frames']
    events = D['events']
    shot = next((e for e in events if e['type'] == 'shot'), None)
    if not shot:
        return []
    end = shot['start']
    s = shot['actor']
    off = get(F[end], s).get('team')
    if off is None:
        return []
    pts = []
    stride = D['step']
    sec = D['fps']

    def name(p):
        return str(p['number'] or p['id'])

    def add(a, b, text):
        a = max(a, 0)
        b = min(len(F) - 1, b)
        pts.append(dict(id='E' + str(len(pts) + 1), frames=[F[a]['i'], F[b]['i']], seconds=[round(F[i]['i'] / sec, 3) for i in [a, b]], detail=text))

    def xy(i, p):
        return get(F[i], p).get('xy')

    def near(i, p):
        q = xy(i, p)
        if not q:
            return []
        return sorted(((round(math.dist(q, v['xy']), 1), name(v), v['id']) for v in F[i]['players'] if v['team'] and v['team'] != off and v['xy']))

    def label(i, p):
        return name(get(F[i], p)) if get(F[i], p) else p

    def gap(i, p):
        z = near(i, p)
        return '、'.join((str(n) + '号距' + str(d) for d, n, _ in z[:2])) if z else '未知'
    segs = [(a, b, o) for a, b, o in groups(F[:end]) if F[a]['possession'] == off]
    if not segs:
        return []
    a, b, h = segs[0]
    hname = label(a, h)
    last = segs[-1][0]
    add(a, b, '首次控球候选为' + hname + '号。起初最近防守人 ' + gap(a, h))
    # Find a moving on-ball path through a teammate's vicinity with a trailing defender.
    candidates = []
    for i in range(a + 2, min(b + 1, end)):
        if not xy(i, h) or not near(i, h):
            continue
        for z in F[i]['players']:
            if z['team'] != off or not z['xy'] or z['id'] == h:
                continue
            d = math.dist(z['xy'], xy(i, h))
            g = near(i, z['id'])
            if g and d < 6 and (g[0][0] < 5) and (g[0][2] in [p[2] for p in near(max(a, i - 4), h)[:1]]):
                candidates.append((d + g[0][0], i, z['id'], g[0]))
    if candidates:
        _, i, z, (dist, no, defid) = min(candidates)
        a0 = max(a, i - 6)
        b0 = min(end, i + 6)
        add(a0, b0, f'持球{hname}号与队友{label(i, z)}号接近。防守{no}号离该队友约{dist}英尺。持球人前后位置 {xy(a0, h)}→{xy(b0, h)}，该防守人 {xy(a0, defid)}→{xy(b0, defid)}。接触未知。')
    windows = []
    for i in range(a, min(b + 1, end)):
        arr = near(i, h)
        if len(arr) > 1 and xy(i, h):
            windows.append((arr[1][0], i))
    if windows:
        _, i = min(windows)
        add(max(0, i - 4), i, f'{hname}号持球段内第二名防守人最近时，' + gap(i, h) + '。靠近不证明包夹。')
    for e in events:
        if e['type'] == 'pass_candidate' and e['start'] < end:
            i = e['start']
            j = e['end']
            v = e['target']
            add(i, j, '球权变化候选 ' + label(i, e['actor']) + '号→' + label(j, v) + '号。接球附近防守 ' + gap(j, v))
    # Largest transverse displacement away from the ball. Give one near defender before and after.
    runs = []
    for u in D['tracks']:
        o = u['id']
        if u['team'] != off or o in {p[2] for p in segs}:
            continue
        path = [i for i in range(a, end) if xy(i, o)]
        if len(path) < 10:
            continue
        lo = min(path, key=lambda i: xy(i, o)[1])
        hi = max(path, key=lambda i: xy(i, o)[1])
        i, j = sorted((lo, hi))
        runs.append((abs(xy(i, o)[1] - xy(j, o)[1]), i, j, o))
    if runs:
        d, i, j, o = max(runs)
        if d >= 9:
            add(i, j, f'无球队友{label(i, o)}号横向移动{d:.0f}英尺，{xy(i, o)}→{xy(j, o)}。附近防守从{gap(i, o)}变为{gap(j, o)}。')
    if s == segs[-1][2] and last > 0:
        add(last, end, f'终结者{label(end, s)}号，接球时{gap(last, s)}，出手时{gap(end, s)}。出手采样画面中防守坐标数{len(near(end, s))}。')
    else:
        add(end, shot['end'], f'出手候选{label(end, s)}号，附近防守 ' + gap(end, s))
    add(shot['start'], shot['end'], '出手候选到篮圈附近。命中结果未输入。')
    return pts

def infer(k, llm):
    path = Path(k)
    raw = (path / 'pred.json').read_bytes()
    D = json.loads(raw)
    P = collect(D)
    audit = dict(sha256=hashlib.sha256(raw).hexdigest(), points=P, model='Qwen3-4B-Instruct-2507 Q4_K_M', status='insufficient')
    if P:
        ids = [p['id'] for p in P]
        properties = {}
        for name in ('起手', '防守变化', '机会与代价'):
            properties[name] = dict(type='object', properties=dict(证据=dict(type='array', items=dict(type='string', enum=ids), minItems=1, maxItems=3), 判断=dict(type='string')), required=['证据', '判断'], additionalProperties=False)
        schema = dict(type='object', properties=properties, required=list(properties), additionalProperties=False)
        prompt = '你是中文篮球分析员。左底线x=0，右底线x=94，坐标和距离单位英尺。T开头表示匿名。只依据观测作保守推断，起手区分有球或无球，防守变化说清实际移动，机会说明进攻获益和防守代价。位置接近不能证明掩护接触、换防或预设包夹。未知就说未知，勿猜比分、结果或教练意图。每项用一句不超过五十字，引用最相关的一到三条E编号，严格输出JSON，格式为起手、防守变化、机会与代价，每项含证据数组和判断。\n' + '\n'.join((p['id'] + ' ' + p['detail'] for p in P))
        ans = llm.create_chat_completion(messages=[dict(role='user', content=prompt)], response_format={'type': 'json_object', 'schema': schema}, temperature=0, seed=42, max_tokens=410)
        text = ans['choices'][0]['message']['content']
        audit.update(prompt=prompt, schema=schema, raw=text, usage=ans['usage'])
        try:
            z = json.loads(text)
            assert set(z) == set(properties)
            for field, val in z.items():
                assert val['判断'] and val['证据'] and (set(val['证据']) <= set(ids))
                val['定位'] = [P[ids.index(u)]['frames'] for u in val['证据']]
            audit.update(status='references_valid_need_review', analysis=z)
        except (AssertionError, ValueError, KeyError, TypeError):
            audit['status'] = 'reject'
    (path / 'p1.json').write_text(json.dumps(audit, ensure_ascii=False, indent=2))
    print(k, audit.get('raw'), flush=True)
if __name__ == '__main__':
    import llama_cpp as lc
    llm = lc.Llama(model_path='qwen.gguf', n_ctx=3072, n_threads=4, n_threads_batch=4, n_batch=512, n_gpu_layers=0, verbose=False)
    for root in sys.argv[1:]:
        infer(root, llm)
