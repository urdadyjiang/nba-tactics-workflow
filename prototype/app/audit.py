"""Evidence validation. Structural checks do not establish tactical truth."""
from pathlib import Path
import json, re, sys, hashlib, collections, itertools, csv

def load(p):
    return json.loads(Path(p).read_text())

def audit(k):
    r = Path(k)
    D = load(r / 'p1.json')
    F = load(r / 'pred.json')['frames']
    if hashlib.sha256((r / 'pred.json').read_bytes()).hexdigest() != D['sha256']:
        raise ValueError('证据与源预测不匹配')
    ids = {p['id']: p for p in D['points']}
    ticks = {f['i'] for f in F}
    for p in ids.values():
        assert set(p['frames']) <= ticks and p['frames'][1] >= p['frames'][0]
    out = []
    for key, v in D.get('analysis', {}).items():
        refs = v['证据']
        text = v['判断']
        bad = []
        if not refs or not set(refs) <= set(ids):
            raise ValueError('引用缺失')
        evidence = ' '.join((ids[q]['detail'] for q in refs))
        numbers = lambda s: set(re.findall('T?\\d+号', s))
        if not numbers(text) <= numbers(evidence):
            bad.append('提到的号码不在引用内')
        if re.search('命中|投进|投丢|打铁|没进|得分', text):
            bad.append('结果不在输入内')
        if re.search('传球|接球|→', text) and '球权变化' not in evidence:
            bad.append('缺少传球证据')
        if '接球时' in evidence:
            match = re.search('接球时[^，]*?距([0-9.]+).*?出手时[^，]*?距([0-9.]+)', evidence)
            if match:
                x, y = map(float, match.groups())
                if y < x - 1 and re.search('减轻|变远|后撤|拉大|扩大', text):
                    bad.append('最近防守距离实际缩短，不能用另一位防守者的距离替代')
                if len(re.findall('接球时', evidence)) and '接球时' in text and ('球权变化' not in evidence):
                    bad.append('接球缺少独立传球证据')
        if re.search('防守.*(?:随|跟|靠近)', text) and '持球人' in text and (not any(('第二名防守人' in ids[x]['detail'] for x in refs))):
            bad.append('需复核第二防守人，未引用其靠近记录')
        if re.search('包夹|换防|掩护|意图', text):
            bad.append('接触、分工与意图需要看原片')
        out.append(dict(topic=key, text=text, refs=refs, source_frames=[ids[x]['frames'] for x in refs], warnings=bad, decision='hold' if bad else 'review'))
    # Separate conservative quantitative recaps from the free-form draft.
    facts = []
    for p in ids.values():
        match = re.search('终结者(T?\\d+)号，接球时[^，]*?距([0-9.]+).*?出手时[^，]*?距([0-9.]+).*?坐标数(\\d+)', p['detail'])
        if match:
            who, a, b, n = match.groups()
            fact = '防守人数不足，放弃空位分级' if int(n) != 5 else '从本段控球开始至出手，最近防守人约 ' + a + ' → ' + b + ' 英尺。' + ('出手有空间' if float(b) >= 6 else '防守已近身' if float(b) < 4 else '出手空间有限') + '，手部干扰未知'
            facts.append(dict(ref=p['id'], text=fact))
        elif '球权变化' in p['detail']:
            facts.append(dict(ref=p['id'], text=p['detail']))
    (r / 'review.json').write_text(json.dumps(dict(analysis=out, observations=facts, publish=False), ensure_ascii=False, indent=2))

def measure(D):
    F = D['frames']
    N = len(F)

    def balanced(f):
        return len(f['players']) == 10 and sum((int(u['light']) for u in f['players'])) == 5 and all((u['xy'] for u in f['players']))
    return dict(n=N, balanced=sum((balanced(f) for f in F)), balanced_direct=sum((balanced(f) and all((u['kind'] == 'det' for u in f['players'])) for f in F)), balanced_named=sum((balanced(f) and len(set((u['name'] for u in f['players'] if u['name']))) == 10 for f in F)), calibrated=sum((bool(f['court']) for f in F)), fit=sum(((f['court'] or {}).get('kind') == 'fit' for f in F)), ten=sum((sum((bool(p['xy']) for p in f['players'])) == 10 for f in F)), ten_direct=sum((sum((bool(p['xy']) and p['kind'] == 'det' for p in f['players'])) == 10 for f in F)), ten_named=sum((len(set((p['name'] for p in f['players'] if p['xy'] and p['name']))) == 10 for f in F)), ball=sum((bool(f['ball']) for f in F)), owner=sum((bool(f['owner']) for f in F)), named_owner=sum((bool(f['carrier']) for f in F)), links=sum((len(t.get('merges', [])) for t in D['tracks'])), fragments=len(D['tracks']), extra=sum((len(f['players']) > 10 for f in F)))
if __name__ == '__main__':
    results = {}
    with open('samples.csv', 'w', encoding='utf-8-sig') as file:
        w = csv.writer(file)
        w.writerow(['片段', '源帧', '秒', '相机', '有坐标', '补点', '姓名数', '球x', '球y', '状态', '轨迹', '姓名', '依据'])
        for k in sys.argv[1:]:
            r = Path(k)
            D = load(r / 'pred.json')
            audit(k)
            results[k] = {name: measure(load(r / (name + '.json'))) for name in ['old', 'first', 'pred'] if (r / (name + '.json')).exists()}
            for f in D['frames']:
                P = f['players']
                w.writerow([k, f['i'], round(f['i'] / D['fps'], 3), (f['court'] or {}).get('kind'), sum((bool(p['xy']) for p in P)), sum((p['kind'] == 'gap' for p in P)), sum((bool(p['name']) for p in P)), *(f['ball'] or ['', ''])[:2], f['state'], f['owner'], f['carrier'], f['evidence']])
    Path('results.json').write_text(json.dumps(results, indent=2))
