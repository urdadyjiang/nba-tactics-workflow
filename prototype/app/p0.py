import numpy as np, json, re, sys, hashlib, collections, itertools, math
from scipy.optimize import linear_sum_assignment
from scipy.ndimage import gaussian_filter1d
from pathlib import Path
from cal import proj, calibrate

def roster(book):
    R = {}
    for line in Path(book).read_text().splitlines():
        if line.startswith(('VISITOR:', 'HOME:')):
            if len(R) == 2:
                break
            team = line.partition(':')[2].partition('(')[0].strip().upper()
            R[team] = {}
        x = re.match('^\\s*(\\d+)\\s+(.+?)\\s+[FCG]\\s+\\d+:', line)
        if x:
            R[team][x[1]] = x[2].strip()
    assert list(map(len, R.values())) == [5, 5], R
    return R

def link(rows):
    T = []
    for i, r in enumerate(rows):
        active = [t for t in T if i - max(t) <= 5]
        men = [m[0] for m in r['men']]
        for m, x, y in r['men']:
            m['center'] = np.array([x, y])
        cost = np.full((len(active), len(men) + len(active)), 0.61)
        for j, t in enumerate(active):
            last = max(t)
            m = t[last]
            dt = i - last
            delta = m.get('motion', [0, 0])
            pred = m['center'] + np.array(delta) * dt
            h = m['box'][3]
            color = np.median([u['color'] for u in list(t.values())[-8:]])
            for k, u in enumerate(men):
                spatial = np.linalg.norm((u['center'] - pred) * [1, 1.25]) / h
                cost[j, k] = spatial / math.sqrt(dt) + 0.23 * abs(u['color'] - color) + 0.25 * abs(math.log(h / u['box'][3])) + 0.06 * (dt - 1)
        done = set()
        for j, k in zip(*linear_sum_assignment(cost)):
            if k < len(men) and cost[j, k] < 0.61:
                active[j][i] = men[k]
                done.add(k)
        T.extend(({i: m} for k, m in enumerate(men) if k not in done))
    result = []
    for t in T:
        if len(t) < 3:
            continue
        ids = list(t)
        col = np.array([m['color'] for m in t.values()])
        splits = [0]
        for k in range(6, len(t) - 5):
            a = np.median(col[k - 6:k])
            b = np.median(col[k:k + 6])
            if a * b < 0 and abs(a - b) > 0.78 and (k - splits[-1] >= 6):
                splits.append(k)
        for a, b in zip(splits, splits[1:] + [len(ids)]):
            result.append({i: t[i] for i in ids[a:b]})
    return result

def identity(T, R):
    # A number can get at most one vote per sampled frame. No inference by elimination.
    infos = []
    for j, t in enumerate(T):
        col = float(np.median([m['color'] for m in t.values()]))
        V = collections.Counter()
        for m in t.values():
            votes = collections.Counter()
            for det, reads in m['readings']:
                for w, p in reads:
                    if re.fullmatch('[0-9]{1,2}', w) and p >= 0.62:
                        votes[w] += p * det
            if votes:
                winner, score = votes.most_common(1)[0]
                if score >= 0.49:
                    V[winner] += 1
        infos.append(dict(id='T' + str(j + 1), from_idx=min(t), to_idx=max(t), color=round(col, 3), light=col > 0, votes=dict(V), team=None, number=None, name=None))

    def quality(seq):
        return sum((max([0] + [min(v, 12) for n, v in I['votes'].items() if n in R[seq[int(I['light'])]]]) for I in infos))
    seqs = sorted(itertools.permutations(R), key=quality, reverse=True)
    delta = quality(seqs[0]) - quality(seqs[1])
    if delta < 4:
        return (infos, delta)
    taken = collections.defaultdict(set)
    for i in sorted(range(len(T)), key=lambda j: -max([0, *infos[j]['votes'].values()])):
        I = infos[i]
        col = I['color']
        team = seqs[0][int(I['light'])]
        V = I['votes']
        alternative = seqs[0][int(not I['light'])]
        own = max([0] + [v for n, v in V.items() if n in R[team]])
        other = max([0] + [v for n, v in V.items() if n in R[alternative]])
        if other >= 4 and other >= 3 * max(1, own) and (abs(col) < 0.38):
            I['light'] = not I['light']
            team = alternative
        elif abs(col) < 0.065 and max(own, other) < 3:
            continue
        I['team'] = team
        scores = sorted([(v, n) for n, v in V.items() if n in R[team]], reverse=True)
        if not scores:
            continue
        v, n = scores[0]
        span = set(range(min(T[i]), max(T[i]) + 1))
        if v < 2 or (v == 2 and (len(taken[team, n]) > 0 or abs(col) < 0.22)) or (len(scores) > 1 and v < 1.65 * scores[1][0]) or span & taken[team, n]:
            continue
        if max(V.values()) > v * 2.5:
            continue
        I.update(number=n, name=R[team][n])
        taken[team, n] |= span
    return (infos, delta)

def players(T, infos, rows, cal):
    frames = [dict(i=r['i'], court=c, players=[]) for r, c in zip(rows, cal)]
    for t, I in zip(T, infos):
        idx = sorted(t)
        boxes = [t[i]['box'] for i in idx]
        pts = []
        tt = []
        for i in range(idx[0], idx[-1] + 1):
            if i not in t and min((j for j in idx if j > i)) - max((j for j in idx if j < i)) > 5:
                continue
            b = [float(np.interp(i, idx, v)) for v in zip(*boxes)]
            x, y, w, h = b
            p = dict(id=I['id'], team=I['team'], number=I['number'], name=I['name'], light=I['light'], box=b, kind='det' if i in t else 'gap', cls=t[i]['class_id'] if i in t else None, xy=None)
            if cal[i]:
                foot = [x + 0.5 * w, y + 0.982 * h]
                X, Y = proj(np.linalg.inv(cal[i]['H']), [foot])[0]
                if -4 < X < 98 and -4 < Y < 54:
                    pts.append((X, Y))
                    tt.append(p)
            frames[i]['players'].append(p)
        if pts:
            for p, a in zip(tt, gaussian_filter1d(np.array(pts), 0.75, axis=0, mode='nearest')):
                p['xy'] = a.round(2).tolist()
    return frames

def ball(rows, F, extra):
    # 2D evidence only. Discard detections near top of backboard/shot clock.
    for r, f in zip(rows, F):
        rim = next(([x + w / 2, y + h / 2] for c, q, x, y, w, h in r['det'] if c == 9 and q > 0.54), None)
        f.update(ball=None, rim=rim, owner=None, evidence='unknown')
        cand = []
        for z in r['det'] + extra.get(str(r['i']), []):
            c, q, x, y, w, h = z
            if c != 0 or q < 0.15:
                continue
            u = x + w / 2
            v = y + h / 2
            if rim and abs(rim[0] - u) < 46 and (24 < rim[1] - v < 105) and (q < 0.68):
                continue
            cand.append((q, u, v))
        if cand:
            q, u, v = max(cand)
            f['ball'] = [round(u, 1), round(v, 1), round(q, 3)]
        if not cand:
            continue
        best = []
        for p in f['players']:
            x, y, w, h = p['box']
            dx = abs(u - x - w / 2) / h
            dy = (v - y) / h
            if -0.12 < dy < 1.03 and dx < 0.41:
                d = np.hypot(dx, 0.79 * abs(dy - 0.38)) - 0.14 * (p['cls'] in (4, 5)) + 0.05 * (p['kind'] == 'gap')
                if d < 0.48:
                    best.append((d, p['id']))
        best.sort()
        if best and (len(best) == 1 or best[1][0] - best[0][0] > 0.055):
            f.update(owner=best[0][1], evidence='ball+box')
    for i, f in enumerate(F):
        if f['ball'] and (not any((g['ball'] and math.dist(g['ball'][:2], f['ball'][:2]) <= 110 * abs(i - j) for j, g in enumerate(F) if 0 < abs(i - j) <= 2))) and (f['ball'][2] < 0.78):
            f.update(owner=None, evidence='unknown', ball=None)
        if f['owner'] and (not any((g['owner'] == f['owner'] for j, g in enumerate(F) if 0 < abs(j - i) <= 3))):
            f.update(owner=None, evidence='unknown')
    grouped = [i for i, f in enumerate(F) if f['owner']]
    for a, b in zip(grouped, grouped[1:]):
        if b - a > 9 or F[a]['owner'] != F[b]['owner']:
            continue
        o = F[a]['owner']
        for g in F[a + 1:b]:
            if any((p['id'] == o for p in g['players'])):
                g.update(owner=o, evidence='same_owner_gap')
    for f in F:
        p = next((p for p in f['players'] if p['id'] == f['owner']), None)
        f.update(possession=p['team'] if p else None, carrier=p['name'] if p else None)

def run(root, book):
    D = json.load(open(root + '/features.json'))
    R = roster(book)
    rows = D.pop('rows')
    extra = json.load(open(root + '/extra.json'))
    C = calibrate(rows)
    T = link(rows)
    I, margin = identity(T, R)
    F = players(T, I, rows, C)
    ball(rows, F, extra)
    D.update(starters=R, team_vote_margin=margin, tracks=I, frames=F)
    path = Path(root + '/pred.json')
    path.write_text(json.dumps(D, ensure_ascii=False, allow_nan=False))
    print(root, hashlib.sha256(path.read_bytes()).hexdigest(), 'vote margin', margin)
    for t in I:
        print(t['id'], t['from_idx'], t['to_idx'], t['color'], t['name'], t['votes'])
    for o, g in itertools.groupby(F, key=lambda f: f['owner']):
        fs = list(g)
        print(fs[0]['i'], fs[-1]['i'], o, fs[0]['carrier'])
    print('n', collections.Counter((len(f['players']) for f in F)))
if __name__ == '__main__':
    run(*sys.argv[1:])
