from pathlib import Path
import json, numpy as np, sherpa_onnx as so, sys
from scipy.io import wavfile
from scipy.signal import butter, sosfilt
# Editorial copy is downstream only. These are replay edit ranges in the original video.
chapters = [(157, 685, '哈特接到球时，谁还能扑出来？', '纽约攻左篮   /   先看过线后的完整进攻，再倒回去找第一次掩护。', '看近侧，戴白头带的哈特。球还没到他手里，马刺这边，谁能扑出来？'), (0, 694, '倒回后场，这一下得看全', '完整原速   /   唐斯提前迎上来，布伦森绕过他，卡斯尔开始追。', '往前倒两秒。唐斯在后场就上来挡了。别急着看传球，先看黑衣五号，怎么追上来。'), (0, 145, '起手   /   先让卡斯尔绕路', '5 号原先迎着 11 号，32 号进入防守路线。是否发生接触，单机位看不清。', '这儿，卡斯尔本来正对布伦森。唐斯一站，布伦森从旁边一绕，卡斯尔就得从后面追了。'), (145, 246, '第一处变化   /   三十号上前', '卡斯尔在后面追，尚帕尼从中路靠向球。两人靠近，不能据此认定预设包夹。', '布伦森一过线，注意黑衣三十号，尚帕尼。他往持球人这边迎了一步，卡斯尔也追到了。唐斯呢？还在后面。'), (231, 346, '唐斯接回球，防守往回赶', '布伦森把球送回中路。尚帕尼得回到唐斯面前，卡斯尔继续留在布伦森一侧。', '球往回一送。刚才还在布伦森面前的尚帕尼，现在又要回去找唐斯。再看看另外一边。'), (137, 419, '无球侧   /   谁把福克斯带走了？', '25 号布里奇斯从远端穿到近角。4 号福克斯随他移动，1 号文班亚马留在油漆区。', '看白衣二十五号。布里奇斯从远侧穿过来，往底角走。福克斯跟着他，文班亚马还留在里面。现在，哈特身边空了。'), (408, 536, '接球窗口   /   近侧一人要顾两个点', '唐斯分给哈特。福克斯处在两名接应者之间，出手时仍有明显距离。', '唐斯一分球，福克斯就难办了。往外扑哈特，底角还有布里奇斯。留在两个人中间，这一下，谁都够不着。'), (510, 682, '这次机会好在哪里？', '哈特出手前有调整时间，三分命中。若内线更早外扩，身后的切入会更难管。', '哪怕这球没进，也是好机会。哈特能从容调整。马刺如果让内线早点往外迎，篮下就得有人补。最后，三分命中。')]

def main():
    d = sys.argv[1].rstrip('/') + '/'
    conf = so.OfflineTtsKokoroModelConfig(model=d + 'model.onnx', voices=d + 'voices.bin', tokens=d + 'tokens.txt', lexicon=d + 'lexicon-zh.txt', data_dir=d + 'espeak-ng-data', dict_dir=d + 'dict', lang='zh')
    t = so.OfflineTts(so.OfflineTtsConfig(model=so.OfflineTtsModelConfig(kokoro=conf, num_threads=3)))
    track = []
    edit = []
    at = 0
    fps = 30
    for k, (lo, hi, title, cap, voice) in enumerate(chapters):
        r = t.generate(voice, sid=59, speed=1.075)
        a = np.asarray(r.samples, dtype=float)
        ix = np.flatnonzero(abs(a) > 0.006 * np.max(abs(a)))
        a = a[max(0, ix[0] - 1400):ix[-1] + 1600]
        a = sosfilt(butter(2, 70, 'highpass', fs=24000, output='sos'), a)
        a = 0.93 * np.tanh(a * 0.16 / np.sqrt(np.mean(a * a)))
        a[:240] *= np.linspace(0, 1, 240)
        a[-240:] *= np.linspace(1, 0, 240)
        n = (hi - lo) // 2 if k < 2 else int(np.ceil(len(a) / 800)) + 18
        assert len(a) + 2400 < n * 800
        track.append(np.pad(a, (2400, n * 800 - len(a) - 2400)))
        edit.append(dict(start=at, n=n, lo=lo, hi=hi, title=title, cap=cap, voice=voice))
        at += n
        print(k, len(a) / 24000, n, at / 30, flush=True)
    wavfile.write('e/audio.wav', 24000, np.int16(np.concatenate(track) * 32767))
    json.dump(edit, open('e/edit.json', 'w'), ensure_ascii=False, indent=2)
if __name__ == '__main__':
    main()
