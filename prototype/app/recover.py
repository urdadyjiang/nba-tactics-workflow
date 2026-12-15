from p0 import *
from cal import obs

def propagate(H, M, a, b):
    H = np.array(H)
    for j in range(a + 1, b + 1) if a < b else range(a, b, -1):
        if not M[j]:
            return
        m = np.array(M[j]['H'])
        H = (m if a < b else np.linalg.inv(m)) @ H
    return H / H[2, 2]

def camera(rows, M):
    C = calibrate(rows)
    # Do not extrapolate a held camera on fast pans. Transport verified anchors with background motion.
    anchors = [j for j, c in enumerate(C) if c and c['kind'] == 'fit' and (c['medpx'] < 22)]
    for i, c in enumerate(C):
        if i in anchors:
            continue
        near = [j for j in anchors if abs(j - i) <= 12]
        pair = [max([j for j in near if j < i], default=None), min([j for j in near if j > i], default=None)]
        opts = []
        for j in pair:
            if j is None:
                continue
            h = propagate(C[j]['H'], M, j, i)
            if h is not None:
                opts.append((j, h))
        if not opts:
            if c and c['kind'] == 'fit':
                C[i] = None
            continue
        delta = None
        if len(opts) == 2:
            (a, A), (b, B) = opts
            g = [[190, 235], [480, 310], [760, 390]]
            delta = float(np.median(np.linalg.norm(proj(np.linalg.inv(A), g) - proj(np.linalg.inv(B), g), axis=1)))
            if delta < 5:
                H = (A * (b - i) + B * (i - a)) / (b - a)
            else:
                j, H = min(opts, key=lambda t: abs(t[0] - i))
                if abs(j - i) > 3:
                    C[i] = None
                    continue
        else:
            j, H = opts[0]
            if abs(j - i) > 8:
                C[i] = None
                continue
        if not np.isfinite(H).all():
            C[i] = None
            continue
        C[i] = dict(kind='flow', H=H.tolist(), anchors=[a for a, _ in opts], disagreement_ft=delta)
    return C

def vec(t, side):
    vals = list(t.values())
    k = min(8, len(vals))
    v = np.mean([m['vec'] for m in (vals[:k] if side == 'start' else vals[-k:])], axis=0)
    return v / max(1e-08, np.linalg.norm(v))

def lab(t):
    return float(np.median([m['tone'] for m in t.values()]))

def vote(t):
    votes = collections.Counter()
    for m in t.values():
        scores = collections.Counter()
        for q, ll in m['readings']:
            for w, p in ll:
                w = w.strip().strip('.')
                if p > 0.55 and re.fullmatch('[0-9]{1,2}', w):
                    scores[w] += q * p
        if m.get('digit'):
            w, z = m['digit']
            if z > 0.17:
                scores[w] += 1.7 * z
        if scores:
            n, s = scores.most_common(1)[0]
            if s >= 0.4:
                votes[n] += 1
    return votes

def merge(T, C, R):
    # Global forward path cover on disjoint tracklets with optional rejection.
    n = len(T)
    cost = np.full((n, 2 * n), 0.78)
    meta = {}
    V = [vote(t) for t in T]
    col = [lab(t) for t in T]
    U = [vec(t, 'start') for t in T]
    Z = [vec(t, 'end') for t in T]
    for a, A in enumerate(T):
        for b, B in enumerate(T):
            i, j = (max(A), min(B))
            dt = j - i
            if not 1 <= dt <= 14 or not C[i] or (not C[j]):
                continue

            def foot(t, h):
                x, y, w, z = t[h]['box']
                return proj(np.linalg.inv(C[h]['H']), [(x + 0.5 * w, y + z)])[0]
            d = np.linalg.norm(foot(A, i) - foot(B, j))
            sim = float(U[b] @ Z[a])
            dc = abs(col[a] - col[b])
            if d > 4 + 2.85 * dt or sim < 0.52 or dc > 0.96 or (col[a] * col[b] < -0.05):
                continue
            v = [l.most_common(1)[0] if l else ('', 0) for l in (V[a], V[b])]
            same = bool(v[0][0] and v[0][0] == v[1][0])
            if min((x[1] for x in v)) >= 4 and (not same):
                continue
            score = 0.37 * d / (4 + 2.85 * dt) + 0.25 * dc + 0.82 * (1 - sim) + dt * 0.014 - 0.2 * same
            cost[a, b] = score
            meta[a, b] = dict(end=i, start=j, similarity=round(sim, 3), distance_ft=round(float(d), 2), cost=round(score, 3))
    edges = {i: j for i, j in zip(*linear_sum_assignment(cost)) if j < n and cost[i, j] < 0.68}
    res = []
    audit = []
    for i in range(n):
        if i in edges.values():
            continue
        t = dict(T[i])
        q = []
        while i in edges:
            j = edges[i]
            q.append(meta[i, j])
            t.update(T[j])
            i = j
        res.append(dict(sorted(t.items())))
        audit.append(q)
    # A short conflicting colour fragment surrounded by the same track can be
    # reconciled only with continuity at BOTH boundaries and no repeated number.
    drop = set()
    for j, t in enumerate(res):
        if len(t) > 13 or max([0, *vote(t).values()]) > 1:
            continue
        a, b = (min(t), max(t))
        for i, long in enumerate(res):
            if i == j or a - 1 not in long or b + 1 not in long or any((x in long for x in range(a, b + 1))):
                continue

            def err(m, u):
                return np.linalg.norm(m['center'] + m.get('motion', [0, 0]) - u['center']) / m['box'][3]
            ds = [err(long[a - 1], t[a]), err(t[b], long[b + 1])]
            if max(ds) < 0.28:
                long.update(t)
                res[i] = dict(sorted(long.items()))
                audit[i].append(dict(recovered=[a, b], boundary_error=list(map(float, ds))))
                drop.add(j)
                break
    for i, t in enumerate(res):
        V = vote(t)
        if not V:
            continue
        no, count = V.most_common(1)[0]
        # Reject probable non-players only with an absent roster number and sideline support.
        if count >= 8 and count > 0.68 * sum(V.values()) and all((no not in tm for tm in R.values())):
            if np.median([m['box'][1] + m['box'][3] for m in t.values()]) > 450:
                drop.add(i)
    return ([r for j, r in enumerate(res) if j not in drop], [r for j, r in enumerate(audit) if j not in drop])

def recognize(T, R):
    # Per-clip uniform clustering before assigning teams by lineup evidence.
    val = np.array([lab(t) for t in T])
    weights = np.array(list(map(len, T)))
    pivots = np.array([-0.6, 0.55])
    for _ in range(8):
        light = val > pivots.mean()
        pivots = np.array([np.average(val[light == k], weights=weights[light == k]) if any(light == k) else pivots[k] for k in range(2)])
    V = [vote(t) for t in T]

    def score(teams):
        return sum((max([0] + [min(16, q) for n, q in v.items() if n in R[teams[int(k)]]]) for k, v in zip(light, V)))
    choices = sorted(itertools.permutations(R), key=score, reverse=True)
    margin = score(choices[0]) - score(choices[1])
    I = []
    for i, (t, v) in enumerate(zip(T, V)):
        side = int(light[i])
        team = choices[0][side]
        op = choices[0][1 - side]
        best = lambda tm: max([0] + [v[n] for n in R[tm]])
        if best(op) >= max(4, 3 * best(team)) and abs(val[i] - pivots.mean()) < 0.22 and (abs(val[i]) < 0.39):
            team = op
            side = 1 - side
        I.append(dict(id='T' + str(i + 1), team=team if margin >= 4 else None, light=bool(side), votes=dict(v), tone=round(val[i], 3), number=None, name=None, from_idx=min(t), to_idx=max(t), basis='unknown'))
    if margin < 4:
        return (I, margin)
    # Conflicting roster slots are allocated to strongest independent reads first.
    candidates = []
    for i, (u, v) in enumerate(zip(I, V)):
        tm = u['team']
        rank = sorted([(v[n], n) for n in R[tm]], reverse=True)
        (s, n), (s2, _) = rank[:2]
        if s >= 2 and s > 1.55 * s2 and (max(v.values()) <= s * 3):
            candidates.append((s - s2, s, i, n, 'OCR'))
        elif s == 0 and v:
            # Single repeated digit is only a weak jersey hypothesis. Never claim a name from this alone.
            w, k = v.most_common(1)[0]
            if len(w) == 1 and w + w in R[tm] and (k >= 2):
                u['candidate'] = w + w
    taken = collections.defaultdict(set)
    for _, s, i, n, source in sorted(candidates, reverse=True):
        u = I[i]
        tm = u['team']
        span = set(range(min(T[i]), max(T[i]) + 1))
        if taken[tm, n] & span:
            if len(taken[tm, n] & span) > 1:
                continue
            u['exclude'] = list(taken[tm, n] & span)
        u.update(number=n, name=R[tm][n], basis=source, vote_count=s)
        taken[tm, n] |= span
    # Unread jersey remains explicitly unverified even with unique lineup completion.
    for i, u in enumerate(I):
        if u['name']:
            continue
        tm = u['team']
        options = []
        for f in T[i]:
            others = [o for j, o in enumerate(I) if j != i and f in T[j] and (o['team'] == tm)]
            if len(others) == 4 and all((m['number'] for m in others)):
                left = set(R[tm]) - {m['number'] for m in others}
                if len(left) == 1:
                    options.extend(left)
        if len(options) >= 5 and len(set(options)) == 1:
            u.update(suggestion=options[0], suggested_name=R[tm][options[0]], basis='lineup_only')
    return (I, margin)

def run(k, book):
    D = json.load(open(k + '/features.json'))
    R = roster(book)
    rows = D.pop('rows')
    M = json.load(open(k + '/motion.json'))
    for idx, pose in json.load(open(k + '/mirror.json')).items():
        rows[int(idx)]['pose'] = pose
    C = camera(rows, M)
    data = np.load(k + '/obs.npz')
    assert D['sha'] == str(data['sha']) and len(C) == len(M)
    Z = iter(zip(data['vectors'], data['colors']))
    digits = json.load(open(k + '/digits.json'))
    for j, r in enumerate(rows):
        for id, (m, x, y) in enumerate(r['men']):
            m['digit'] = digits.get(str(j) + '/' + str(id))
            z, (l, b, med) = next(Z)
            m['vec'] = z
            m['tone'] = float(0.52 * m['color'] + 0.48 * l - 0.32 * b)
    assert next(Z, None) is None
    T = link(rows)
    T, edges = merge(T, C, R)
    I, margin = recognize(T, R)
    for u, E in zip(I, edges):
        u['merges'] = E
    F = players(T, I, rows, C)
    for i, f in enumerate(F):
        for p in f['players']:
            u = I[int(p['id'][1:]) - 1]
            p.update(basis=u['basis'], suggestion=u.get('suggestion'))
            if i in u.get('exclude', []):
                p.update(name=None, number=None, basis='conflict')
    ball(rows, F, json.load(open(k + '/extra.json')))
    D.update(starters=R, tracks=I, team_vote_margin=margin, frames=F)
    Path(k + '/vision.json').write_text(json.dumps(D, ensure_ascii=False, allow_nan=False))
    print(k, margin, collections.Counter((f['court']['kind'] if f['court'] else '-' for f in F)), flush=True)
    for u in I:
        print(u['id'], u['from_idx'], u['to_idx'], u['tone'], u['name'] or '?' + u.get('suggestion', '-'), u['votes'], len(u['merges']))
if __name__ == '__main__':
    run(*sys.argv[1:])
