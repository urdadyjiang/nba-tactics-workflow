from PIL import Image, ImageFont, ImageDraw
from functools import lru_cache
import cv2 as cv, numpy as np, json, sys, subprocess, os, hashlib
from pathlib import Path
cv.setNumThreads(1)
bg = '#091421'
paper = '#EFF5FA'
dim = '#9DB0C6'
mint = '#6EE3C2'
orange = '#FFAB51'
ink = '#101F31'

@lru_cache(None)
def font(size, bold):
    return ImageFont.truetype('/usr/share/fonts/opentype/noto/NotoSansCJK-' + ('Bold' if bold else 'Regular') + '.ttc', size, index=2)

def txt(x, y, t, s, col=paper, anchor='lm', bold=True):
    dr.text((x, y), t, font=font(s, bold), fill=col, anchor=anchor)

def dot(x, y, r, fill=None, edge=None, w=2):
    dr.ellipse((x - r, y - r, x + r, y + r), fill, edge, w)

def court(shift):
    # Board viewport follows the same camera. Ball has no ground-plane projection in flight.
    dr.rectangle((1010, 102, 1570, 642), '#152D40')

    def M(x, y):
        return (1290 + (x - shift) * 10, 122 + y * 10)

    def line(a, b, c='#7E9CAF', t=2):
        dr.line([M(*a), M(*b)], c, t)

    def arc(x, y, r, l, h, c='#7E9CAF', t=2):
        dr.arc((*M(x - r, y - r), *M(x + r, y + r)), l, h, c, t)
    for i in range(10):
        if i % 2 == 0:
            dr.rectangle((*M(0, i * 5), *M(94, i * 5 + 5)), fill='#173247')
    for b, m in [(0, 1), (94, -1)]:
        x = b + m * 19
        rim = b + 5.25 * m
        dr.rectangle((*M(min(x, b), 17), *M(max(x, b), 33)), fill='#1E4056', outline='#81A0B4', width=2)
        arc(x, 25, 6, 0, 360)
        arc(rim, 25, 4, -90 if m == 1 else 90, 90 if m == 1 else 270)
        arc(rim, 25, 23.75, -68 if m == 1 else 112, 68 if m == 1 else 248, '#A1BCCD')
        for y in (3, 47):
            line((b, y), (b + m * 14.21, y), '#A1BCCD')
        line((b + m * 4, 22), (b + m * 4, 28), orange, 3)
        dot(*M(rim, 25), 8, None, orange, 3)
    for x in (0, 47, 94):
        line((x, 0), (x, 50))
    for y in (0, 50):
        line((0, y), (94, y))
    arc(47, 25, 6, 0, 360)
    return M

def frame(k, D, E, src, ix, mode):
    global dr
    im = Image.new('RGB', (1600, 900), bg)
    dr = ImageDraw.Draw(im)
    F = D['frames']
    j = min(len(F) - 1, round(ix / D['step']))
    f = F[j]
    l = min(len(F) - 1, ix // D['step'])
    n = min(len(F) - 1, l + 1)
    mix = ix / D['step'] - l
    title, date, light, dark = {'e': ('尼克斯  ×  马刺', '2026.06.08', '尼克斯', '马刺'), 'a': ('尼克斯  ×  老鹰', '2026.04.18', '尼克斯', '老鹰'), 'b': ('尼克斯  ×  马刺', '2026.06.03', '尼克斯', '马刺'), 'c': ('尼克斯  ×  马刺', '2026.06.05', '马刺', '尼克斯')}.get(k, ('单回合复核', '自动估位', '浅色', '深色'))
    highlight = '#2356AE' if k == 'c' else '#1D1825'
    edge = '#A5C9FF' if k == 'c' else '#FFB270'

    def tween(p, field):
        a, b = [next((z[field] for z in F[i]['players'] if z['id'] == p['id']), None) for i in (l, n)]
        return np.array(a) * (1 - mix) + np.array(b) * mix if a and b else p[field]
    shift = 26 if k == 'a' else 68
    if f['court']:
        origin = cv.perspectiveTransform(np.float64([[[480, 330]]]), np.linalg.inv(f['court']['H']))[0, 0, 0]
        shift = min(68, max(26, float(origin)))
    M = court(shift)
    shown = []
    missing = 0
    gap = 0
    anon = 0
    # Excess unverified candidates are quarantined for display only. Preserve raw data.
    excluded = []
    for side in (False, True):
        team = [p for p in f['players'] if p['light'] == side and p['xy']]
        for p in sorted(team, key=lambda z: (bool(z['name']), bool(z.get('suggestion')), -abs(z['xy'][1] - 25)))[:max(0, len(team) - 5)]:
            if p['name'] is None:
                excluded.append(p['id'])
    focus = E.get('focus', []) if E.get('auto') else [[], [], ['11', '32', '5'], ['5', '30', '11'], ['30', '32'], ['25', '4'], ['3', '4', '25'], ['3', '1']][mode]
    for p in f['players']:
        if p['id'] in excluded:
            continue
        if not p['xy']:
            continue
        x, y = M(*tween(p, 'xy'))
        if not 1025 < x < 1555 or not 115 < y < 630:
            missing += 1
            continue
        shown.append([p, x, y, x, y])
        gap += p['kind'] == 'gap'
        anon += not p['number']
    for _ in range(6):
        for i, a in enumerate(shown):
            for b in shown[:i]:
                dx, dy = (a[3] - b[3], a[4] - b[4])
                d = max(0.1, np.hypot(dx, dy))
                if d < 39:
                    for z, sign in [(a, 1), (b, -1)]:
                        z[3] += sign * 0.51 * (39 - d) * dx / d
                        z[4] += sign * 0.51 * (39 - d) * dy / d
    for p, ox, oy, x, y in shown:
        if abs(ox - x) + abs(oy - y) > 4:
            dr.line((ox, oy, x, y), paper, 2)
            dot(ox, oy, 3, paper)
        a = p['light']
        c = paper if a else highlight
        if p['number'] in focus:
            dot(x, y, 24, None, '#F9D26D', 3)
        dot(x, y, 19, c, '#75BFFF' if a else edge, 2)
        label = p['number'] or p['id']
        txt(x, y - 1, label, 19 if p['number'] else 14, ink if a else paper, 'mm')
        if p['kind'] == 'gap':
            dot(x, y, 22, None, mint, 2)
        if p['id'] == f['owner']:
            dot(x + 17, y - 15, 9, orange, ink, 2)
    # mask lines that extend beyond the viewport
    dr.rectangle((1570, 0, 1599, 899), fill=bg)
    dr.rectangle((0, 0, 1009, 899), fill=bg)
    im.paste(Image.fromarray(src), (30, 102))
    for p, ox, oy, _, _ in shown:
        if p['number'] not in focus or p['kind'] == 'gap':
            continue
        x, y, w, h = tween(p, 'box')
        xx = 30 + x + w * 0.5
        yy = 102 + y - 12
        if 50 < xx < 972 and 121 < yy < 590:
            dot(xx, yy, 13, paper if p['light'] else highlight, '#F9D26D', 2)
            txt(xx, yy - 1, p['number'], 14, ink if p['light'] else paper, 'mm')
    # Optical position only. Candidate detection is shown on the video, not plotted as a floor point.
    if f['ball']:
        a, b = (F[l]['ball'], F[n]['ball'])
        x, y = f['ball'][:2]
        if a and b and (np.hypot(a[0] - b[0], a[1] - b[1]) < 120):
            x, y = np.array(a[:2]) * (1 - mix) + np.array(b[:2]) * mix
        if 15 < y < 525:
            dot(30 + x, 102 + y, 14, None, ink, 4)
            dot(30 + x, 102 + y, 13, None, orange, 2)
    if not f['court']:
        dr.rectangle((1010, 102, 1570, 642), fill='#122438')
        txt(1290, 371, '标定中断   /   暂停投影', 26, dim, 'mm')
    dr.rounded_rectangle((30, 29, 168, 77), 10, mint)
    txt(99, 52, '自动化实测', 22, ink, 'mm')
    txt(191, 50, title, 32)
    txt(520, 52, date + ('    /    Q1' if k in ('a', 'b', 'c', 'e') else ''), 21, dim)
    txt(985, 52, '原速  1×' if mode == 0 else '回看  1×' if mode == 1 else '慢放  ' + str(mode - 1).zfill(2), 24, mint, 'rm')
    txt(1010, 54, '同步战术板', 26)
    for t, x, color, outline in [(light, 1244, paper, '#75BFFF'), (dark, 1435, highlight, edge)]:
        dot(x, 54, 10, color, outline)
        txt(x + 21, 53, t, 21)
    who = next((z for z in f['players'] if z['id'] == f['owner']), None)
    label = {'pass_candidate': '传球候选', 'shot': '出手至篮圈', 'rebound_candidate': '篮板候选'}.get(f['state'], '未知')
    if who:
        label = (light if who['light'] else dark) + ' ' + ('#' + who['number'] if who['number'] else who['id']) + (' · 推断' if f['evidence'] == 'same_owner_gap' else '')
    txt(30, 678, '源帧  ' + str(ix).zfill(3), 20, dim)
    txt(207, 678, '球候选  ' + ('有' if f['ball'] else '未检出'), 20, orange if f['ball'] else dim)
    txt(425, 678, '球权  ' + label, 21, paper if who else dim)
    txt(985, 678, '相机  ' + ({'fit': '拟合', 'interp': '插值', 'flow': '光流恢复'}[f['court']['kind']] if f['court'] else '未知'), 19, dim, 'rm')
    txt(1010, 678, '上板 ' + str(len(shown)) + ' 人    未认出 ' + str(anon) + '    补点 ' + str(gap), 20, mint if len(shown) == 10 else orange)
    if excluded or missing:
        txt(1565, 678, '板外 ' + str(missing) + '  存疑 ' + str(len(excluded)), 17, orange, 'rm')
    dr.line((30, 711, 1570, 711), '#293D52', 2)
    txt(30, 759, E['title'], 33)
    txt(30, 822, E['cap'], 24, paper, 'lm', False)
    txt(30, 871, '自动估位    /    仅供复核，未经人工校正' if E.get('auto') else 'NBA Advanced Stats    /    自动估位    ·    Qwen 分析经看图复核    ·    合成配音', 17, dim)
    txt(1010, 751, '数字为预测球衣号，T 为匿名轨迹', 21)
    txt(1010, 795, '左图橙圈是球候选，右图橙点随持球人', 19, dim)
    txt(1010, 833, '青圈标记遮挡补点，空中球不投影', 19, dim)
    txt(1010, 871, '金圈为复盘重点   ·   存疑超员候选不上板', 18, dim)
    return im.tobytes()

def run(k):
    root = Path(k)
    D = json.loads((root / 'pred.json').read_text())
    edit = json.loads((root / 'edit.json').read_text())
    assert hashlib.sha256(Path(D['source']).read_bytes()).hexdigest() == D['sha']
    v = cv.VideoCapture(D['source'])
    src = {}
    for i in range(max((e['hi'] for e in edit)) + 1):
        if not v.grab():
            break
        if i >= min((e['lo'] for e in edit)):
            src[i] = cv.cvtColor(cv.resize(v.retrieve()[1], (960, 540), interpolation=cv.INTER_AREA), cv.COLOR_BGR2RGB)
    out = subprocess.Popen(['ffmpeg', '-y', '-v', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', '1600x900', '-r', '30', '-i', '-', '-i', str(root / 'audio.wav'), '-c:v', 'libx264', '-threads', '3', '-crf', '17', '-preset', 'veryfast', '-g', '30', '-pix_fmt', 'yuv420p', '-c:a', 'aac', '-b:a', '144k', '-movflags', '+faststart', k + '.mp4'], stdin=subprocess.PIPE)
    times = []
    for mode, E in enumerate(edit):
        prev = -1
        for j in range(E['n']):
            if mode < 2:
                idx = E['lo'] + 2 * j
            else:
                u = j / (E['n'] - 1)
                idx = round(E['lo'] + (E['hi'] - E['lo']) * min(1, max(0, (u - 0.13) / 0.67)))
            if idx != prev:
                buf = frame(k, D, E, src[idx], idx, mode)
                prev = idx
            out.stdin.write(buf)
            times.append(idx)
    out.stdin.close()
    assert out.wait() == 0
    (root / 'timeline.json').write_text(json.dumps(times))
if __name__ == '__main__':
    for k in sys.argv[1:]:
        run(k)
