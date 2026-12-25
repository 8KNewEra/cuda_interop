# アプリで HDR のまま書き出した動画を、元の素材と比べる
#   python check_export.py <書き出した動画> [...] [--name 素材の名前] [--tol 4]
#   見るもの: 色の印（原色・伝達特性・行列・レンジ）、明るさの情報（MaxCLL・作ったモニター）、最初のコマの色見本の値（10bit の YUV のまま）
#   素材の名前は動画の名前から探し、無ければ聞く。タイル分割の動画は並べてから比べる
import argparse, json, os, subprocess, sys
import numpy as np
from make_hdr import HERE, find_ffmpeg

GRID = {1: (1, 1), 2: (2, 1), 4: (2, 2), 8: (4, 2), 16: (4, 4)}


def probe(path):
    exe = find_ffmpeg()
    exe = os.path.join(os.path.dirname(exe), os.path.basename(exe).replace('ffmpeg', 'ffprobe'))
    r = subprocess.run([exe, '-v', 'error', '-select_streams', 'v', '-show_streams', '-show_frames', '-read_intervals', '%+#1', '-of', 'json', path],
                       capture_output=True, encoding='utf-8')
    if r.returncode: sys.exit(f'{path}: 読めません\n{r.stderr}')
    return json.loads(r.stdout)


def num(v):
    a, _, b = str(v).partition('/')
    return float(a) / float(b or 1)


def light(info):                              # (MaxCLL, MaxFALL, 作ったモニターの最大, 最小)。入れ物と映像の中のどちらかにあれば取る
    out = [0, 0, 0, 0]
    for s in info['streams'][:1] + info.get('frames', [])[:1]:
        for d in s.get('side_data_list', []):
            if 'max_content' in d: out[0], out[1] = d['max_content'], d['max_average']
            if 'max_luminance' in d: out[2], out[3] = round(num(d['max_luminance']), 4), round(num(d['min_luminance']), 4)
    return out


def planes(path, info):                       # 最初のコマの Y・U・V（10bit。タイルは並べる）
    st = info['streams']
    if len(st) not in GRID: sys.exit(f'{path}: 映像が {len(st)} 本')
    cols, rows = GRID[len(st)]
    w, h = st[0]['width'], st[0]['height']
    out = [np.zeros((rows * h, cols * w)), np.zeros((rows * h // 2, cols * w // 2)), np.zeros((rows * h // 2, cols * w // 2))]
    for i in range(len(st)):
        raw = subprocess.run([find_ffmpeg(), '-v', 'error', '-i', path, '-map', f'0:v:{i}', '-frames:v', '1', '-pix_fmt', 'yuv420p10le', '-f', 'rawvideo', '-'],
                             capture_output=True).stdout
        a = np.frombuffer(raw, '<u2')
        if a.size != w * h * 3 // 2: sys.exit(f'{path}: 最初のコマを読めません')
        x, y, n, c = i % cols, i // cols, w * h, w * h // 4
        for p, (d, pw, ph) in zip((a[:n], a[n:n + c], a[n + c:]), ((out[0], w, h), (out[1], w // 2, h // 2), (out[2], w // 2, h // 2))):
            d[y * ph:(y + 1) * ph, x * pw:(x + 1) * pw] = p.reshape(ph, pw)
    return out


def ask_name(path):
    names = sorted(f[:-5] for f in os.listdir(os.path.join(HERE, 'video')) if f.endswith('.json') and not f.startswith('sdr'))
    hit = [n for n in sorted(names, key=len, reverse=True) if n in os.path.basename(path)]
    if hit: return hit[0]
    print(f'\n{os.path.basename(path)} の元の素材は？')
    for i, n in enumerate(names, 1): print(f'  {i}: {n}')
    try: return names[int(input('番号: ')) - 1]
    except (ValueError, IndexError, EOFError): sys.exit('素材を --name で指定してください')


def check(path, name, tol):
    name = name or ask_name(path)
    info = json.load(open(os.path.join(HERE, 'video', name + '.json'), encoding='utf-8'))
    src = os.path.join(HERE, 'video', name + '.mp4')
    a, b = probe(src), probe(path)
    print(f'\n{os.path.basename(path)}  （元: {name}）')
    bad = 0

    s, t = a['streams'][0], b['streams'][0]
    print(f'  形式: {t["codec_name"]} {t.get("profile", "")} {t.get("pix_fmt", "")}、映像 {len(b["streams"])} 本')
    for k, label in (('color_primaries', '原色'), ('color_transfer', '伝達特性'), ('color_space', '行列'), ('color_range', 'レンジ')):
        want, got = s.get(k, '-'), t.get(k, '-')
        bad += want != got
        print(f'  {label}: {got}{"" if want == got else f"  << NG（元は {want}）"}')
    if s.get('color_transfer') == 'smpte2084':
        want, got = light(a), light(b)
        bad += want != got
        f = lambda v: f'MaxCLL {v[0]} / MaxFALL {v[1]}、作ったモニター {v[3]}〜{v[2]} nit' if any(v) else 'なし'
        print(f'  明るさの情報: {f(got)}{"" if want == got else f"  << NG（元は {f(want)}）"}')

    p, q = planes(src, a), planes(path, b)
    if p[0].shape != q[0].shape:
        print(f'  大きさが違います: {q[0].shape[1]}x{q[0].shape[0]}（元 {p[0].shape[1]}x{p[0].shape[0]}）  << NG')
        return False
    worst, ng = 0, []
    for c in info['patches']:
        x, y, w, h = c['rect']
        d = 0
        for i in range(3):
            k = 1 if i == 0 else 2
            r = np.s_[(y + k) // k:(y + h) // k, (x + k) // k:(x + w) // k]
            d = max(d, abs(p[i][r].mean() - q[i][r].mean()))
        worst = max(worst, d)
        if d > tol: ng.append(f'{c["label"]}（{d:.1f}）')
    bad += len(ng)
    print(f'  色見本 {len(info["patches"])} 個: 最大の差 {worst:.2f} / 1023{"" if not ng else "  << NG " + "、".join(ng)}（許す差 {tol}）')
    print(f'  → {"OK" if not bad else f"NG {bad} か所"}')
    return not bad


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('videos', nargs='+'); ap.add_argument('--name'); ap.add_argument('--tol', type=float, default=4)
    a = ap.parse_args()
    sys.exit(0 if all([check(v, a.name, a.tol) for v in a.videos]) else 1)
