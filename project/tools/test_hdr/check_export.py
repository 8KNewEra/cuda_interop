# アプリで HDR のまま書き出した動画を、元の素材と比べる
#   python check_export.py <書き出した動画> [...] [--name 素材の名前] [--tol 4]
#   見るもの: 色の印（原色・伝達特性・行列・レンジ）、明るさの情報（MaxCLL・作ったモニター）、最初のコマの色見本の値（10bit の YUV のまま）
#   画像補正・色補正をかけて書き出した動画は、かけた値を渡すと、素材に同じ式（cuda_kernels/hdr_grade.h）をかけたものと比べる:
#     --grade "明るさ20 コントラスト20 彩度120"   （ほかに シャドウ・ハイライト・ガンマ1.2・色温度・ティント。--scale log でログの目盛り）
#     --grade が無く、MaxCLL の消えた PQ の動画なら（補正すると書かないので）、かけた値を聞く
#   素材の名前は動画の名前から探し、無ければ聞く。タイル分割の動画は並べてから比べる
import argparse, json, os, re, subprocess, sys
import numpy as np
from make_hdr import HERE, WHITE, PQMAX, find_ffmpeg, hlg_enc, pq_dec, pq_enc, to_linear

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
    names = sorted(f[:-5] for f in os.listdir(os.path.join(HERE, 'video')) if f.endswith('.json') and not f.startswith(('sdr', 'slog3')))
    hit = [n for n in sorted(names, key=len, reverse=True) if n in os.path.basename(path)]
    if hit: return hit[0]
    print(f'\n{os.path.basename(path)} の元の素材は？')
    for i, n in enumerate(names, 1): print(f'  {i}: {n}')
    try: return names[int(input('番号: ')) - 1]
    except (ValueError, IndexError, EOFError): sys.exit('素材を --name で指定してください')


# ---------------------------------------------------------------- 補正の式（hdr_grade.h・ProcParams::hdrGrade と同じ）
LUMA = np.array([0.2627, 0.6780, 0.0593])
DEFAULT = {'明るさ': 0, 'コントラスト': 0, 'シャドウ': 0, 'ハイライト': 0, 'ガンマ': 1, '彩度': 100, '色温度': 0, 'ティント': 0}


def parse_grade(text):
    g = dict(DEFAULT)
    for k, v in re.findall(r'([^\s\d=+\-.:、,]+)\s*[=:]?\s*([+-]?\d+(?:\.\d+)?)', text):
        if k not in g: sys.exit(f'「{k}」は分かりません（{"・".join(DEFAULT)}）')
        g[k] = float(v)
    return g


def to_scale(v, log):                         # リニア（0 以上）→ 曲線の値
    if log: return np.where(v <= 0.0078125, 10.5402377416545 * v + 0.0729055341958355, (np.log2(np.maximum(v, 1e-9)) + 9.72) / 17.52)
    return pq_enc(v * WHITE / PQMAX)


def from_scale(e, log):
    if log: return np.where(e <= 0.155251141552511, (e - 0.0729055341958355) / 10.5402377416545, 2 ** (e * 17.52 - 9.72))
    return pq_dec(e) * PQMAX / WHITE


def smooth(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def grade(c, g, log):                         # c: BT.2020 のリニア（1.0 = 203 nit）
    top = PQMAX / WHITE
    zero = float(to_scale(0.0, log)) if log else 0.0
    unit = 1 / (float(to_scale(1.0, log)) - zero)
    fwd = lambda v: np.sign(v) * (to_scale(np.minimum(np.abs(v), top), log) - zero) * unit
    mid, gtop = float(fwd(0.2140)), float(fwd(top))
    t, m = g['色温度'] / 100, g['ティント'] / 100
    wb = np.array([1 + 0.25 * t, 1 - 0.25 * m, 1 - 0.25 * t]) ** 2.2
    c = fwd(c * 2 ** (g['明るさ'] / 50) * wb / (wb @ LUMA))
    c = (c - mid) * (1 + g['コントラスト'] / 100) + mid
    y = c @ LUMA
    c = c + 0.35 * 0.67 * (g['シャドウ'] / 100 * (1 - smooth(0, mid, y)) + g['ハイライト'] / 100 * smooth(mid, mid + 0.42, y))
    e = 1 / g['ガンマ']
    c = np.where(c <= 0, c, np.where(c < 1, np.maximum(c, 0) ** e, 1 + (c - 1) * e))
    y = c @ LUMA
    c = y + (c - y) * g['彩度'] / 100
    return np.sign(c) * from_scale(np.minimum(np.abs(c), gtop) / unit + zero, log)


def graded_yuv(yuv, trc, g, log):             # 色見本の平均の YUV（10bit）→ 補正した後の YUV
    y, cb, cr = (yuv[0] - 64) / 876, (yuv[1] - 512) / 896, (yuv[2] - 512) / 896
    r, b = y + 1.4746 * cr, y + 1.8814 * cb
    sig = np.clip([r, (y - 0.2627 * r - 0.0593 * b) / 0.6780, b], 0, 1)
    c = np.maximum(grade(to_linear(sig, trc), g, log), 0)
    s = np.clip(hlg_enc(c * WHITE) if trc == 'hlg' else pq_enc(c * WHITE / PQMAX), 0, 1)
    y = s @ LUMA
    return [64 + 876 * y, 512 + 896 * (s[2] - y) / 1.8814, 512 + 896 * (s[0] - y) / 1.4746]


def check(path, name, tol, gtext, log):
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
    trc = 'pq' if s.get('color_transfer') == 'smpte2084' else 'hlg'
    want, got = light(a), light(b)
    if gtext is None and trc == 'pq' and want[0] and not got[0]:
        try: gtext = input('  MaxCLL がありません。補正をかけたなら値を（例: 明るさ20 コントラスト20 彩度120。かけていなければ Enter）: ').strip() or None
        except EOFError: pass
    g = parse_grade(gtext) if gtext else None
    if g:
        print('  かけた補正: ' + ' '.join(f'{k}{v:g}' for k, v in g.items() if v != DEFAULT[k]) + ('（ログ）' if log else ''))
        want = [0, 0] + want[2:]             # 補正したら MaxCLL / MaxFALL は書かない
    if trc == 'pq':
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
        mean = lambda im: [im[i][(y + k) // k:(y + h) // k, (x + k) // k:(x + w) // k].mean() for i, k in ((0, 1), (1, 2), (2, 2))]
        src_v, got_v = mean(p), mean(q)
        if g: src_v = graded_yuv(src_v, trc, g, log)
        d = max(abs(m - n) for m, n in zip(src_v, got_v))
        worst = max(worst, d)
        if d > tol: ng.append(f'{c["label"]}（{d:.1f}）')
    bad += len(ng)
    print(f'  色見本 {len(info["patches"])} 個: 最大の差 {worst:.2f} / 1023{"" if not ng else "  << NG " + "、".join(ng)}（許す差 {tol}）')
    print(f'  → {"OK" if not bad else f"NG {bad} か所"}')
    return not bad


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('videos', nargs='+'); ap.add_argument('--name'); ap.add_argument('--tol', type=float, default=4)
    ap.add_argument('--grade'); ap.add_argument('--scale', choices=('pq', 'log'), default='pq')
    a = ap.parse_args()
    sys.exit(0 if all([check(v, a.name, a.tol, a.grade, a.scale == 'log') for v in a.videos]) else 1)
