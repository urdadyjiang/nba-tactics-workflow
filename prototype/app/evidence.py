from pathlib import Path
import base64, json, cv2 as cv, sys
from html import escape as esc
from audit import audit, load

def build(k, movie, output):
    audit(k)
    d = Path(k)
    M = Path(movie)
    V = load(d / 'p1.json')
    A = load(d / 'review.json')
    t = load(M.with_suffix('') / 'timeline.json')
    assert V['sha256'] == load(M.with_suffix('') / 'p1.json')['sha256'] if (M.with_suffix('') / 'p1.json').exists() else (M.with_suffix('') / 'pred.json').read_bytes() == (d / 'pred.json').read_bytes()
    root = M.with_suffix('')
    ed = load(root / 'edit.json')[1]
    idx = {t[j]: j for j in range(ed['start'], ed['start'] + ed['n'])}
    keys = {v for p in V['points'] for v in p['frames']}
    positions = {v: min(idx, key=lambda a: abs(a - v)) for v in keys}
    vc = cv.VideoCapture(str(M))
    imgs = {}
    for j in range(ed['start'] + ed['n']):
        assert vc.grab()
        if t[j] in positions.values() and j >= ed['start']:
            im = cv.resize(vc.retrieve()[1], (1152, 648), interpolation=cv.INTER_AREA)
            imgs[t[j]] = base64.b64encode(cv.imencode('.jpg', im, [1, 86])[1]).decode()
    html = '<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>球权与空间 · 逐帧核查</title><style>body{margin:0 auto;background:#081420;color:#e1efff;font:17px/1.68 system-ui;max-width:1280px;padding:4vw}h1,h2{line-height:1.32}article{background:#132839;border-radius:12px;margin:20px 0;padding:18px}h2{margin:5px 0 15px}a,b{color:#78edcb}a{margin-right:1em}small,figcaption{color:#b4c8dd}strong{color:#ffbc80}figure{margin:0}img{width:100%;border-radius:8px}section{display:grid;grid-template-columns:1fr 1fr;gap:10px}summary{cursor:pointer;color:#78edcb} @media(max-width:850px){section{display:block}body{font-size:16px}}</style><body id="top"><b>球权与空间\u3000/\u3000复核工作页</b><h1>战术判断能从画面里看出来吗？</h1><p>以下三项是本地 Qwen 的原始草稿。模型只读结构化观测。点击证据编号，对照同一回合连续回看段的起止画面。坐标与距离均为估算，单位为英尺。T 开头表示未知身份。所有结论均待复核。</p>'
    for q in A['analysis']:
        html += '<article><b>' + esc(q['topic']) + '</b><p>' + esc(q['text']) + '</p>' + ''.join(('<a href="#' + esc(v) + '">' + esc(v) + ' ↘</a>' for v in q['refs'])) + '<strong>' + esc(' · '.join(q['warnings']) or '形式检查通过，仍需看原片') + '</strong></article>'
    html += '<h2>距离与球权</h2>' + ''.join(('<p><a href="#' + q['ref'] + '">' + q['ref'] + '</a>' + esc(q['text']) + '</p>' for q in A['observations']))
    for p in V['points']:
        html += '<article id="' + p['id'] + '"><b>' + p['id'] + '\u3000/\u3000源帧 ' + str(p['frames'][0]) + ' 至 ' + str(p['frames'][1]) + '</b><p>' + esc(p['detail']) + '</p><section>'
        for x in p['frames']:
            y = positions[x]
            html += f'<figure><img src="data:image/jpeg;base64,{imgs[y]}"><figcaption>源帧 {y}\u3000·\u3000成片 {idx[y] / 30:.2f} 秒</figcaption></figure>'
        html += '</section><a href="#top">返回判断 ↑</a></article>'
    html += '<details><summary>模型输入与版本</summary><p>' + esc(V['model']) + '</p><p>' + esc(V.get('prompt', '')).replace(chr(10), '<br>') + '</p></details></body></html>'
    Path(output).write_text(html)
if __name__ == '__main__':
    build(*sys.argv[1:])
