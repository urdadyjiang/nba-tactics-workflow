"""Independent CLI for full inference or a reproducibility check, run from package root."""
import json, argparse, hashlib, subprocess, sys, os
from pathlib import Path

def sha(p):
    with open(p, 'rb') as fp:
        return hashlib.file_digest(fp, 'sha256').hexdigest()

def call(script, *args):
    subprocess.run([sys.executable, 'app/' + script + '.py', *args], check=True)

def verify(m):
    if not Path(m).exists():
        raise FileNotFoundError('请按 README 准备 ' + m)
    if sha(m) != json.load(open('weights.json'))[m]['sha']:
        raise ValueError('权重不匹配 ' + m)

def main():
    arg = argparse.ArgumentParser()
    arg.add_argument('--video')
    arg.add_argument('--book')
    arg.add_argument('--out')
    arg.add_argument('--cached', nargs='+', choices=list('abcde'))
    arg.add_argument('--llm', action='store_true')
    opt = arg.parse_args()
    if opt.cached:
        keys = opt.cached
        src = json.load(open('sources.json'))
        for key in keys:
            call('recover', key, src[key]['roster'])
            call('possession', key)
            if sha(key + '/pred.json') != src[key]['pred_sha']:
                raise ValueError('复算与封存数据不一致，检查依赖和数值差异')
            print('MATCH', key, flush=True)
    else:
        if not opt.video or not opt.book or (not opt.out):
            arg.error('使用 --cached 或者指定 --video --book --out')
        if Path(opt.out).exists():
            arg.error('使用新的输出目录')
        for m in ['m.onnx', 'weights.onnx', 'rec.onnx', 'reid.onnx']:
            verify(m)
        keys = [opt.out]
        k = opt.out
        video = Path(opt.video)
        if not video.is_file():
            arg.error('未找到输入文件')
        call('detect', opt.video, k)
        raw = Path(k) / 'raw.json'
        if video.parent != Path('.'):
            data = json.loads(raw.read_text())
            data['source'] = str(video)
            raw.write_text(json.dumps(data))
        call('readnum', k)
        call('ball', k)
        call('observe', k)
        call('mirror', k)
        call('jersey', k, opt.book)
        call('recover', k, opt.book)
        call('possession', k)
    if opt.llm:
        verify('qwen.gguf')
        call('analyst', *keys)
    if opt.llm or opt.cached:
        call('audit', *keys)
if __name__ == '__main__':
    main()
