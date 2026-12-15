import json, numpy as np, math, sys, itertools, collections
from pathlib import Path
from recover import propagate, proj

def get(f, who):
    return next((p for p in f['players'] if p['id'] == who), {})

def update(f, o, how):
    p = get(f, o)
    f.update(owner=p.get('id'), carrier=p.get('name'), possession=p.get('team'), evidence=how, state='control' if p else 'unknown')

def groups(F):
    t = 0
    for k, g in itertools.groupby(F, lambda x: x['owner']):
        L = list(g)
        if k:
            yield (t, t + len(L) - 1, k)
        t += len(L)

def infer(F, M):
    # Reject false positives on static signage transported by camera flow.
    remove = set()
    for i, f in enumerate(F):
        if not f['ball'] or f['ball'][1] > 200:
            continue
        hits = 0
        for j in range(max(0, i - 4), min(len(F), i + 5)):
            if j == i or not F[j]['ball']:
                continue
            H = propagate(np.eye(3), M, i, j)
            if H is not None and math.dist(proj(H, [f['ball'][:2]])[0], F[j]['ball'][:2]) < 5:
                hits += 1
        if hits >= 3:
            remove.add(i)
    # Isolated 1-2 frame excursions cannot be passes to another player and back at impossible speed.
    for i in range(1, len(F) - 2):
        if not F[i]['ball']:
            continue
        for n in (1, 2):
            a = next((j for j in range(i - 1, max(-1, i - 6), -1) if F[j]['ball']), None)
            b = i + n
            if a is None or a in remove or b in remove or (not F[b]['ball']) or (not F[b - 1]['ball']):
                continue
            dist = lambda t, u: math.dist(F[t]['ball'][:2], F[u]['ball'][:2]) / (u - t)
            if dist(a, i) > 78 and dist(b - 1, b) > 100 and (dist(a, b) < 50):
                remove.update(range(i, b))
    for i, f in enumerate(F):
        if i in remove:
            f['ball'] = None
            update(f, None, 'static')
        else:
            update(f, f['owner'], f['evidence'])
    # Remove brief cross-team assignments in a continuous drive, but never bridge a shot.
    spans = list(groups(F))
    for (a, b, o), (c, d, m), (e, g, n) in zip(spans, spans[1:], spans[2:]):
        if d - c <= 2 and e - b <= 22 and F[b]['possession'] and (F[b]['possession'] == F[e]['possession'] != F[c]['possession']) and (not any((p['cls'] == 5 for f in F[b:e] for p in f['players']))):
            for f in F[c:d + 1]:
                update(f, None, 'contested')
    # A control segment must be supported by multiple detections on the same trajectory.
    for a, b, o in list(groups(F)):
        if b == a:
            update(F[a], None, 'single')
    spans = list(groups(F))
    events = []
    for (a, b, o), (c, d, n) in zip(spans, spans[1:]):
        if o == n and c - b <= 13:
            for f in F[b + 1:c]:
                p = get(f, o)
                if not p:
                    continue
                x, y, w, h = p['box']
                if f['ball'] and math.dist(f['ball'][:2], [x + w / 2, y + h * 0.4]) > 0.7 * h:
                    continue
                update(f, o, 'same_owner_gap')
    # Require both an approach to the rim and a shooter action or a rising path off the last carrier.
    impacts = []
    for i, f in enumerate(F):
        if not f['rim'] or not f['ball'] or f['ball'][2] < 0.36:
            continue
        u, v = f['ball'][:2]
        x, y = f['rim']
        if abs(u - x) > 30 or abs(v - y) > 35:
            continue
        if impacts and i - impacts[-1] < 18:
            continue
        prev = [(a, min(b, i - 1), o) for a, b, o in groups(F[:i]) if i - 19 <= b < i]
        for a, b, o in reversed(prev):
            if i - b < 2:
                continue
            marked = [z for z in range(max(a, b - 5), min(i, b + 6)) if get(F[z], o).get('cls') == 5]
            pts = [g['ball'][:2] for g in F[max(a, b - 2):i + 1] if g['ball']]
            if not marked and (len(pts) < 4 or max((y for x, y in pts)) - min((y for x, y in pts)) < 59 or pts[0][1] - pts[-1][1] < 47):
                continue
            if not marked and (i - b > 7 or len(pts) < i - b or any((math.dist(u, v) > 115 for u, v in zip(pts, pts[1:])))):
                continue
            launch = marked[0] if marked else b
            hit = min([j for j in range(i, min(len(F), i + 5)) if F[j]['rim'] and F[j]['ball']], key=lambda j: math.dist(F[j]['rim'], F[j]['ball'][:2]))
            impacts.append(hit)
            events.append(dict(type='shot', start=launch, end=hit, actor=o, method='pose+rim' if marked else 'arc+rim'))
            for j in range(launch, hit + 1):
                f = F[j]
                update(f, None, 'shot_path')
                f['state'] = 'shot'
            # Post-rim pickup is a rebound candidate only if the ball caroms away.
            post = [(j, F[j]['ball'][1] - F[j]['rim'][1]) for j in range(hit, min(hit + 8, len(F))) if F[j]['ball'] and F[j]['rim']]
            if post and min((y for _, y in post)) < -10:
                g = next(((s, t, z) for s, t, z in groups(F) if hit < s <= hit + 25 and t > s), None)
                if g:
                    s, t, z = g
                    events.append(dict(type='rebound_candidate', start=s, end=t, actor=z, method='rim_exit+control'))
                    F[s]['state'] = 'rebound_candidate'
            break
    for (a, b, o), (c, d, n) in zip(list(groups(F)), list(groups(F))[1:]):
        team = F[b]['possession']
        if not team or team != F[c]['possession'] or o == n or (c - b > 12) or any((g['state'] == 'shot' for g in F[b + 1:c])):
            continue
        if get(F[b], o).get('name') and get(F[b], o).get('name') == get(F[c], n).get('name'):
            continue
        events.append(dict(type='pass_candidate', start=b, end=c, actor=o, target=n, method='same_team_control_change'))
        for f in F[b + 1:c]:
            f['state'] = 'pass_candidate'
            f['possession'] = team
    for e in events:
        for attr in ('actor', 'target'):
            if attr in e:
                e[attr + '_name'] = next((get(f, e[attr])['name'] for f in F if get(f, e[attr]).get('name')), None)
        e.update(frames=[F[e['start']]['i'], F[e['end']]['i']])
    return sorted(events, key=lambda t: t['start'])

def run(k):
    D = json.load(open(k + '/vision.json'))
    F = D['frames']
    D['events'] = infer(F, json.load(open(k + '/motion.json')))
    Path(k + '/pred.json').write_text(json.dumps(D, ensure_ascii=False, allow_nan=False))
    print(k, D['events'])
    print([(F[a]['i'], F[b]['i'], o, F[a]['carrier']) for a, b, o in groups(F)])
if __name__ == '__main__':
    for k in sys.argv[1:]:
        run(k)
