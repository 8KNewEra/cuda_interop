# HDR の評価素材を作る（見方は README.md）
#   python make_hdr.py [--only 名前,…] [--force] [--list] [--big]
#   出力: video/（動画）と video/<名前>.json（色見本の位置と期待値。check_shot.py が使う）。もうあるものは飛ばす
#   --big: 速さを見る 16K / 32K のタイル動画も作る（NVENC が要る）
#   要るもの: numpy・Pillow、libx265 入りの FFmpeg（環境変数 FFMPEG → ../../3rdparty/ffmpeg/bin → PATH の順に探す）
#   期待値の式は cuda_kernels/hdr_color.h と同じ。向こうを変えたらこちらも変える
import argparse, base64, json, math, os, shutil, struct, subprocess, sys, time
import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, 'video')
WHITE, PQMAX = 203.0, 10000.0


def find_ffmpeg():
    exe = 'ffmpeg.exe' if os.name == 'nt' else 'ffmpeg'
    for p in (os.environ.get('FFMPEG'), os.path.join(HERE, '..', '..', '3rdparty', 'ffmpeg', 'bin', exe), shutil.which('ffmpeg')):
        if p and os.path.isfile(p):
            return os.path.abspath(p)
    sys.exit('FFmpeg が見つかりません（環境変数 FFMPEG で場所を指定できます）')


# ---------------------------------------------------------------- 色の式（hdr_color.h と同じ）
M1, M2, C1, C2, C3 = 0.1593017578125, 78.84375, 0.8359375, 18.8515625, 18.6875
TO2020 = np.array([[0.627404, 0.329283, 0.043313], [0.069097, 0.919540, 0.011362], [0.016391, 0.088013, 0.895595]])
P3TO2020 = np.array([[0.753833, 0.198597, 0.047570], [0.045744, 0.941777, 0.012479], [-0.001210, 0.017602, 0.983609]])
TO709 = np.array([[1.660491, -0.587641, -0.072850], [-0.124550, 1.132900, -0.008349], [-0.018151, -0.100579, 1.118730]])


def pq_enc(y):                                # 0..1（1 = 10000 nit）→ 信号
    p = np.clip(y, 0, 1) ** M1
    return ((C1 + C2 * p) / (1 + C3 * p)) ** M2


def pq_dec(e):
    p = np.clip(e, 0, 1) ** (1 / M2)
    return (np.maximum(p - C1, 0) / (C2 - C3 * p)) ** (1 / M1)


def hlg_enc(nit):                             # 画面の明るさ（nit、BT.2020。最大 1000）→ 信号
    d = np.asarray(nit, float) / 1000
    y = d @ np.array([0.2627, 0.6780, 0.0593])
    s = d * (np.where(y > 0, np.maximum(y, 1e-12) ** (-0.2 / 1.2), 0))[..., None]   # 逆 OOTF
    s = np.clip(s, 0, 1)
    return np.where(s <= 1 / 12, np.sqrt(3 * s), 0.17883277 * np.log(np.maximum(12 * s - 0.28466892, 1e-9)) + 0.55991073)


# S-Log3 / S-Gamut3.Cine（log_color.h と同じ）。信号 1.0 = 10bit の 940
CINE2020 = np.array([[0.960046, 0.119533, -0.079579], [-0.052239, 1.264306, -0.212066], [-0.028840, -0.059521, 1.088362]])
LUMA = np.array([0.2627, 0.6780, 0.0593])


def slog3_dec(v):                             # 信号 → 反射率（1.0 = 100%）
    c = 64 + 876 * np.asarray(v, float)
    return np.where(c >= 171.2102946929, 10 ** ((c - 420) / 261.5) * 0.19 - 0.01, (c - 95) * 0.01125 / 76.2102946929)


def slog3_enc(nit):                           # 画面の明るさ（nit、BT.2020）→ 信号
    d = np.asarray(nit, float) / WHITE
    s = np.linalg.inv(CINE2020) @ (d * max(float(d @ LUMA), 1e-6) ** (-0.2 / 1.2))
    c = np.where(s >= 0.01125, 420 + 261.5 * np.log10(np.maximum(s + 0.01, 1e-9) / 0.19), s * 76.2102946929 / 0.01125 + 95)
    return (np.clip(c, 4, 1019) - 64) / 876       # 書ける値に収める（S-Gamut3.Cine の外の色は少し変わる）


def slog3_linear(sig):                        # 信号（…×3）→ リニア（1.0 = 203 nit）
    s = slog3_dec(sig) @ CINE2020.T
    return s * np.maximum(s @ LUMA, 1e-5)[..., None] ** 0.2


def to_linear(sig, trc):                      # 信号 → リニア（1.0 = 203 nit）
    if trc == 'slog3': return slog3_linear(np.asarray(sig, float))
    if trc == 'hlg':
        e = np.clip(sig, 0, 1)
        s = np.where(e <= 0.5, e * e / 3, (np.exp((e - 0.55991073) / 0.17883277) + 0.28466892) / 12)
        return s * max(float(s @ [0.2627, 0.6780, 0.0593]), 0) ** 0.2 * (1000 / WHITE)
    return pq_dec(sig) * (PQMAX / WHITE)


def compress(v, peak):
    if v <= 0: return 0.0
    if peak <= 1: return min(v, 1.0)
    k = WHITE / PQMAX
    top = pq_enc(peak * k)
    e1, mx = min(pq_enc(v * k) / top, 1.0), pq_enc(k) / top
    ks = max(1.5 * mx - 0.5, 0.0)
    if e1 <= ks: return min(v, 1.0)
    t = (e1 - ks) / (1 - ks)
    e2 = (2*t**3 - 3*t*t + 1) * ks + (t**3 - 2*t*t + t) * (1 - ks) + (3*t*t - 2*t**3) * mx
    return min(float(pq_dec(e2 * top)) / k, 1.0)


def expected_sdr(sig, trc, peak_nit):         # 信号 → アプリが SDR で保存する値（0..1）
    c = to_linear(np.asarray(sig, float), trc)
    m = float(c.max())
    v = np.clip(TO709 @ (c * (compress(m, peak_nit / WHITE) / m if m > 0 else 0)), 0, 1)
    return np.where(v <= 0.0031308, 12.92 * v, 1.055 * v ** (1 / 2.4) - 0.055)


KR = {'2020': (0.2627, 0.0593), '709': (0.2126, 0.0722)}


def rgb_to_codes(sig, mat, bits):             # R'G'B'（0..1）→ limited の Y, Cb, Cr
    kr, kb = KR[mat]
    s = 1 << (bits - 8)
    r, g, b = sig[..., 0], sig[..., 1], sig[..., 2]
    y = kr * r + (1 - kr - kb) * g + kb * b
    return (np.rint(16*s + 219*s*y).astype(np.uint16),
            np.rint(128*s + 224*s*(b - y) / (2 * (1 - kb))).astype(np.uint16),
            np.rint(128*s + 224*s*(r - y) / (2 * (1 - kr))).astype(np.uint16))


def codes_to_rgb(yuv, mat, bits):
    kr, kb = KR[mat]
    s = 1 << (bits - 8)
    y, u, v = (yuv[0] - 16*s) / (219*s), (yuv[1] - 128*s) / (224*s), (yuv[2] - 128*s) / (224*s)
    r, b = y + 2 * (1 - kr) * v, y + 2 * (1 - kb) * u
    return np.array([r, (y - kr * r - kb * b) / (1 - kr - kb), b])


# ---------------------------------------------------------------- 書き出し
def planes(sig, mat, bits, sub):              # 画像全体 → 動画の 1 コマのバイト列（色差は 2×2 か 2×1 の平均）
    y, u, v = rgb_to_codes(sig, mat, bits)
    def down(c):
        c = c.astype(np.uint32)
        c = c[:, 0::2] + c[:, 1::2]
        if sub == '422': return ((c + 1) >> 1).astype(np.uint16)
        return ((c[0::2] + c[1::2] + 2) >> 2).astype(np.uint16)
    dt = np.uint8 if bits == 8 else np.uint16
    return b''.join(p.astype(dt).tobytes() for p in (y, down(u), down(v)))


TAGS = {'pq': ('bt2020', 'smpte2084', 'bt2020nc'), 'hlg': ('bt2020', 'arib-std-b67', 'bt2020nc'), 'sdr': ('bt709', 'bt709', 'bt709'),
        'slog3': ('bt709', 'bt709', 'bt709')}   # カメラは、Log であることをファイルに書かない


def setparams(trc):
    p, t, m = TAGS[trc]
    return f'setparams=color_primaries={p}:color_trc={t}:colorspace={m}:range=tv'


def x265_args(trc, crf, sei=None):
    p, t, m = TAGS[trc]
    x = f'log-level=error:keyint=24:min-keyint=24:no-open-gop=1:bframes=0:range=limited:colorprim={p}:transfer={t}:colormatrix={m}'
    if sei:                                   # 明るさの情報を映像の中（SEI）にだけ書く
        x += f':master-display=G(8500,39850)B(6550,2300)R(35400,14600)WP(15635,16450)L({sei * 10000},50):max-cll={sei},400'
    return ['-c:v', 'libx265', '-preset', 'fast', '-crf', crf, '-x265-params', x, '-tag:v', 'hvc1',
            '-color_primaries', p, '-color_trc', t, '-colorspace', m, '-color_range', 'tv']


def av1_args(trc, sei):                       # AV1。明るさの情報は映像の中（metadata OBU）だけ
    p, t, m = TAGS[trc]
    return ['-c:v', 'libsvtav1', '-preset', 8, '-crf', 8, '-g', 24, '-svtav1-params',
            f'mastering-display=G(0.17,0.797)B(0.131,0.046)R(0.708,0.292)WP(0.3127,0.329)L({sei},0.005):content-light={sei},400',
            '-color_primaries', p, '-color_trc', t, '-colorspace', m, '-color_range', 'tv']


def encode(path, frames, w, h, fps, trc, pix, crf=6, tiles=1, sei=None, av1=False):
    """frames: 1 コマのバイト列を返す反復子。tiles = 2 なら 2×2 に切って映像 4 本にする"""
    if tiles > 1:                             # タイルごとに順に作ってから 1 つに入れる（同時に作るとメモリを多く使う）
        frame, tw, th, parts = next(iter(frames)), w // tiles, h // tiles, []
        n = sum(1 for _ in frames) + 1
        try:
            for i in range(tiles * tiles):
                parts.append(f'{path}.{i}.mp4')
                encode(parts[-1], (crop(frame, w, h, i % tiles * tw, i // tiles * th, tw, th) for _ in range(n)), tw, th, fps, trc, pix, crf)
            subprocess.run([find_ffmpeg(), '-hide_banner', '-v', 'error', '-y', *[x for p in parts for x in ('-i', p)],
                            *[x for i in range(len(parts)) for x in ('-map', f'{i}:v')], '-c', 'copy', '-tag:v', 'hvc1', path], check=True, stdin=subprocess.DEVNULL)
        finally:
            for p in parts:
                if os.path.exists(p): os.remove(p)
        return
    cmd = [find_ffmpeg(), '-hide_banner', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', pix, '-s', f'{w}x{h}', '-r', fps, '-i', '-',
           '-vf', setparams(trc), *(av1_args(trc, sei) if av1 else x265_args(trc, crf, sei)), '-pix_fmt', pix, path]
    p = subprocess.Popen([*map(str, cmd)], stdin=subprocess.PIPE)
    try:
        for f in frames:
            p.stdin.write(f)
        p.stdin.close()
    except (BrokenPipeError, OSError):
        pass
    if p.wait():
        raise RuntimeError('FFmpeg で書けません')


def crop(frame, w, h, x, y, cw, ch):          # 4:2:0 10bit の 1 コマから切り出す
    a = np.frombuffer(frame, np.uint16)
    Y, U, V = np.split(a, [w * h, w * h * 5 // 4])
    out = [Y.reshape(h, w)[y:y+ch, x:x+cw]] + [c.reshape(h // 2, w // 2)[y//2:(y+ch)//2, x//2:(x+cw)//2] for c in (U, V)]
    return b''.join(p.tobytes() for p in out)


def add_light_boxes(path, max_nit, avg_nit=400):
    """mp4 の入れ物に mdcv（作ったモニター）と clli（MaxCLL / MaxFALL）を足す"""
    mdcv = struct.pack('>I4s8HII', 32, b'mdcv', 8500, 39850, 6550, 2300, 35400, 14600, 15635, 16450, int(max_nit * 10000), 50)
    add_boxes(path, mdcv + struct.pack('>I4sHH', 12, b'clli', int(max_nit), int(avg_nit)))


def add_dolby_box(path, profile, compat, entry=None):
    """mp4 の入れ物に Dolby Vision の設定（dvcC / dvvC）を足す。compat: 互換の番号（0 = 無い、1 = HDR10、4 = HLG）。entry: 映像の種類の名前を変える"""
    bits = profile << 9 | 6 << 3 | 0b101      # レベル 6（4K 24fps）、RPU あり・拡張の層なし・基本の層あり
    add_boxes(path, struct.pack('>I4sBBHI16x', 32, b'dvcC' if profile <= 7 else b'dvvC', 1, 0, bits, compat << 28), entry)


def add_boxes(path, extra, entry=None):
    """映像の説明（hvc1）の終わりに箱を足し、大きさと映像の位置の表を直す"""
    data = bytearray(open(path, 'rb').read())

    def boxes(a, b):
        while a + 8 <= b:
            n = struct.unpack('>I', data[a:a+4])[0]
            head = 8
            if n == 1: n, head = struct.unpack('>Q', data[a+8:a+16])[0], 16
            if n < head: break
            yield a, n, bytes(data[a+4:a+8]), head
            a += n

    spots, tables = [], []                    # (足す位置, 大きさを直す箱の位置)、映像の位置の表
    def walk(a, b, chain):
        for p, n, t, head in boxes(a, b):
            if t in (b'moov', b'trak', b'mdia', b'minf', b'stbl'): walk(p + head, p + n, chain + [p])
            elif t in (b'stco', b'co64'): tables.append((p, t))
            elif t == b'stsd':
                for q, m, tt, _ in boxes(p + 16, p + n):
                    if tt in (b'hvc1', b'hev1'):
                        spots.append((q + m, chain + [p, q]))
                        if entry: data[q+4:q+8] = entry
    top = list(boxes(0, len(data)))
    walk(0, len(data), [])
    assert spots
    pos = {t: p for p, _, t, _ in top}
    if pos[b'moov'] < pos[b'mdat']:           # 映像が後ろにある: 足す分だけ位置の表をずらす
        shift = len(extra) * len(spots)
        for p, t in tables:
            code, size = ('>I', 4) if t == b'stco' else ('>Q', 8)
            for i in range(struct.unpack('>I', data[p+12:p+16])[0]):
                q = p + 16 + i * size
                data[q:q+size] = struct.pack(code, struct.unpack(code, data[q:q+size])[0] + shift)
    for end, chain in reversed(spots):        # 後ろから足す
        for p in chain:
            data[p:p+4] = struct.pack('>I', struct.unpack('>I', data[p:p+4])[0] + len(extra))
        data[end:end] = extra
    open(path, 'wb').write(data)


# ---------------------------------------------------------------- Dolby Vision プロファイル 5 の色（IPT-PQ-c2）
XYZ2020 = np.array([[0.636958, 0.144617, 0.168881], [0.262700, 0.677998, 0.059302], [0.0, 0.028073, 1.060985]])
LMS = np.array([[0.4002, 0.7076, -0.0808], [-0.2263, 1.1653, 0.0457], [0.0, 0.0, 0.9182]])
IPT = np.array([[0.4, 0.4, 0.2], [4.455, -4.851, 0.396], [0.8056, 0.3572, -1.1628]])
TOIPT = (np.eye(3) * 0.94 + 0.02) @ LMS @ XYZ2020      # 2% ずつ混ぜる


def dv5_chart_ipt(name, title, w, h):
    """pq_chart_1000 と同じ絵を IPT で（0..1）"""
    frame, info = chart(name, 'pq', 1000, title=title, w=w, h=h)
    Y, U, V = np.split(np.frombuffer(frame, np.uint16), [w * h, w * h * 5 // 4])
    up = lambda c: c.reshape(h // 2, w // 2).repeat(2, 0).repeat(2, 1)
    rgb = np.moveaxis(codes_to_rgb([Y.reshape(h, w).astype(np.float32), up(U).astype(np.float32), up(V).astype(np.float32)], '2020', 10), 0, -1)
    return pq_enc(np.maximum(pq_dec(rgb) @ TOIPT.T, 0)) @ IPT.T + [0, 512 / 1023, 512 / 1023], info   # 色差の 0 は 512


def dv5_planes(ipt):
    code = np.clip(np.rint(ipt * 1023), 0, 1023).astype(np.uint16)
    return b''.join([code[..., 0].tobytes(), code[0::2, 0::2, 1].tobytes(), code[0::2, 0::2, 2].tobytes()])


# RPU（HEVC の NAL。dv5_rpu_gen.rs で作った）: 補正なし / 多項式だけ / 色差が MMR（輝度と色差を混ぜる式）
DV5_RPU = [
    'fAEZCAkAQGG2UG8AP/gB/8AP/9AAAAgAAAaAAABAAAA0AAADAgAAAwHIAADHwaRIAD8WwRDIAABC+pXAAAADAAIAAAMAAgAAAwAQrn+o/6j/qNCuf6j/qP+o0K5//8AAAAMAAAMAAAMAGQgD4DhUwB'
    'AKAAADAAADAAADACQYD6AABA+gBkCgMBwAQAQAAgkAf8AARQsBAAADAE8QoFCA',
    'fAEZCAkAQGG2UG6ACAH/gB/8AP/9AAADAczMzVMzM1AAABzMzNozMzeZmZtGZmbzMzNyAAAx8GkSAA/FsEQyAAAQvqVwAAADAACAAAADAIAAAAQrn+o/6j/qNCuf6j/qP+o0K5//8AAAAwAAAwAAAw'
    'AGQgD4DhUwEAoAAAMAAAMAAAMAJBgPoAAED6AGQKAwHABABAACCQB/wABFCwEAAAMAAhB4dYA=',
    'fAEZCAkAQGG2UG6ACAH/gB/8AP/9AAADAczMzVMzM1AAABzMzMmGZmZ+Zma8zMzgAAAjMzNgAAAgAAAgAAAhR64gAAAgAAAgAAAgAAAgAAAgAAATDMzM/MzNQAAAeZmZwAAARmZmwAAAQAAAQo9cQA'
    'AAQAAAQAAAQAAAQAAAQAAAcgAAMfBpEgAPxbBEMgAAEL6lcAAAAwAAgAAAAwCAAAAEK5/qP+o/6jQrn+o/6j/qNCuf//AAAAMAAAMAAAMABkIA+A4VMBAKAAADAAADAAADACQYD6AABA+gBkCgMBwA'
    'QAQAAgkAf8AARQsBAAADAL90l+SA',
]


def dv5_store(ipt, kind):
    """RPU の補正をかけると ipt になる値（補正の逆。式は dv5_rpu_gen.rs）"""
    if kind == 0: return ipt
    Y, C = ipt[..., :1], ipt[..., 1:]
    y = np.where(Y < 0.4, Y / 0.8, np.sqrt(np.maximum(Y - 0.2, 0) / 0.8))
    c = (C - 0.1) / 0.8 if kind == 1 else (C - 0.05 + 0.05 * y - 0.04 * y * y) / (0.9 + 0.1 * y)
    return np.concatenate([y, c], -1)


def dv5_rpu_video(name):
    """コマごとの補正（RPU）入りのプロファイル 5。1 秒ごとに補正が変わる。正しく対応すれば、3 つとも同じ絵（pq_chart_1000 と同じ）になる"""
    def make():
        w, h, each = 3840, 2160, 24
        raw, info = [], None
        for kind, title in enumerate(('no reshaping', 'polynomial', 'MMR')):
            ipt, info = dv5_chart_ipt(name, f'Dolby Vision P5 + RPU  {kind + 1}/3 {title}', w, h)
            raw.append(dv5_planes(dv5_store(ipt, kind)) * each)
        path = os.path.join(OUT, name + '.mp4')
        ff = [find_ffmpeg(), '-hide_banner', '-v', 'error', '-y']
        es = subprocess.run(ff + ['-f', 'rawvideo', '-pix_fmt', 'yuv420p10le', '-s', f'{w}x{h}', '-r', '24', '-i', '-', '-vf', 'setparams=range=pc', '-c:v', 'libx265', '-preset', 'fast', '-crf', '6',
                                  '-x265-params', 'log-level=error:keyint=24:min-keyint=24:no-open-gop=1:bframes=0:range=full:slices=1', '-color_range', 'pc', '-pix_fmt', 'yuv420p10le', '-f', 'hevc', '-'],
                            input=b''.join(raw), check=True, stdout=subprocess.PIPE).stdout
        # 絵の NAL（種類 0〜31）の後ろに RPU（種類 62）を足す。1 コマ = 1 スライス
        out, n = [], 0
        for u in es.replace(b'\0\0\0\1', b'\0\0\1').split(b'\0\0\1')[1:]:
            out.append(u)
            if (u[0] >> 1 & 63) < 32:
                out.append(base64.b64decode(DV5_RPU[n // each])); n += 1
        assert n == 3 * each, f'スライスの数が合わない（{n}）'
        subprocess.run(ff + ['-f', 'hevc', '-framerate', '24', '-i', '-', '-c', 'copy', '-video_track_timescale', '24000', '-tag:v', 'hvc1', path], input=b''.join(b'\0\0\0\1' + u for u in out), check=True)
        add_dolby_box(path, 5, 0, b'dvh1')
        with open(os.path.join(OUT, name + '.json'), 'w', encoding='utf-8') as f:
            json.dump(info, f, ensure_ascii=False, indent=1)
    return make


def dv5_video(name):
    """pq_chart_1000 と同じ絵を、プロファイル 5 の色形式（IPT、フルレンジ）で。対応していないアプリでは色が崩れるのが正しい。
    本物にはコマごとの補正の情報（RPU）が入るが、これには無い（見分けと知らせを試すためのもの。入っているのは dv5_rpu）"""
    def make():
        w, h = 3840, 2160
        out = dv5_planes(dv5_chart_ipt(name, 'Dolby Vision P5 (IPT)', w, h)[0])
        path = os.path.join(OUT, name + '.mp4')
        cmd = [find_ffmpeg(), '-hide_banner', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'yuv420p10le', '-s', f'{w}x{h}', '-r', '24', '-i', '-',
               '-vf', 'setparams=range=pc', '-c:v', 'libx265', '-preset', 'fast', '-crf', '6',
               '-x265-params', 'log-level=error:keyint=24:min-keyint=24:no-open-gop=1:bframes=0:range=full', '-tag:v', 'hvc1', '-color_range', 'pc', '-pix_fmt', 'yuv420p10le', path]
        subprocess.run(cmd, input=out * 48, check=True)
        add_dolby_box(path, 5, 0, b'dvh1')
    return make


def dv_compat(name, profile, compat, make_base):
    """互換のある Dolby Vision（中身は普通の HDR10 / HLG）"""
    def make():
        make_base()
        add_dolby_box(os.path.join(OUT, name + '.mp4'), profile, compat)
    return make


def retagged(name, make_base, codes, sei=b'', dolby=None):
    """映像の色の印（原色・伝達特性・行列の番号）だけを書き換える。sei: キーフレームの前に入れる SEI、dolby: (プロファイル, 互換の番号)"""
    def make():
        make_base()
        path, tmp = os.path.join(OUT, name + '.mp4'), os.path.join(OUT, f'_{name}.mp4')
        ff = [find_ffmpeg(), '-hide_banner', '-v', 'error', '-y']
        bsf = 'hevc_mp4toannexb,hevc_metadata=colour_primaries={}:transfer_characteristics={}:matrix_coefficients={}'.format(*codes)
        es = subprocess.run(ff + ['-i', path, '-c', 'copy', '-bsf:v', bsf, '-f', 'hevc', '-'], check=True, stdout=subprocess.PIPE, stdin=subprocess.DEVNULL).stdout
        out = []
        for u in es.replace(b'\0\0\0\1', b'\0\0\1').split(b'\0\0\1')[1:]:
            if sei and 16 <= (u[0] >> 1 & 63) < 24: out.append(sei)
            out.append(u)
        try:
            subprocess.run(ff + ['-f', 'hevc', '-framerate', '24', '-i', '-', '-c', 'copy', '-video_track_timescale', '24000', '-tag:v', 'hvc1', tmp], input=b''.join(b'\0\0\0\1' + u for u in out), check=True)
            os.replace(tmp, path)
        finally:
            if os.path.exists(tmp): os.remove(tmp)
        if dolby: add_dolby_box(path, *dolby)
    return make


# ---------------------------------------------------------------- 絵
def font(px): return ImageFont.load_default(size=px)


GRAY = [0, 1, 5, 10, 50, 100, 150, 203, 400, 600, 1000, 2000, 4000, 10000]
C709 = [('709 R 203', (203, 0, 0)), ('709 G 203', (0, 203, 0)), ('709 B 203', (0, 0, 203)), ('709 C 203', (0, 203, 203)),
        ('709 M 203', (203, 0, 203)), ('709 Y 203', (203, 203, 0)), ('skin', (150, 90, 65))]
WIDE = [('P3 R 203', (203, 0, 0), 'p3'), ('P3 G 203', (0, 203, 0), 'p3'), ('2020 R 203', (203, 0, 0), ''), ('2020 G 203', (0, 203, 0), ''),
        ('2020 B 203', (0, 0, 203), ''), ('709 R 1000', (1000, 0, 0), '709'), ('709 Y 1000', (1000, 1000, 0), '709')]


def chart(name, trc, peak, bits=10, sub='420', w=3840, h=2160, title=''):
    """色見本。戻り値 = (1 コマのバイト列, 期待値の一覧)"""
    mat = '709' if trc in ('sdr', 'slog3') else '2020'
    if trc == 'sdr':
        cells = [(f'{p}%', np.full(3, p / 100)) for p in (0, 2, 5, 10, 20, 30, 40, 50, 60, 70, 80, 90, 95, 100)]
        cells += [(n, np.array(c, float)) for n, c in (('R', (1, 0, 0)), ('G', (0, 1, 0)), ('B', (0, 0, 1)), ('C', (0, 1, 1)), ('M', (1, 0, 1)), ('Y', (1, 1, 0)), ('skin', (.8, .6, .5)))]
        cells += [(n + ' 50%', np.array(c, float) / 2) for n, c in (('R', (1, 0, 0)), ('G', (0, 1, 0)), ('B', (0, 0, 1)), ('C', (0, 1, 1)), ('M', (1, 0, 1)), ('Y', (1, 1, 0)), ('W', (1, 1, 1)))]
        enc = lambda v: v
        dark, light = np.full(3, .08), np.full(3, .7)
    else:
        cells = [(f'{n} nit', np.full(3, float(n))) for n in GRAY] + [(n, TO2020 @ np.array(c, float)) for n, c in C709]
        cells += [(n, {'p3': P3TO2020, '709': TO2020}.get(k, np.eye(3)) @ np.array(c, float)) for n, c, k in WIDE]
        enc = slog3_enc if trc == 'slog3' else (lambda v: hlg_enc(np.maximum(v, 0)[None])[0]) if trc == 'hlg' else (lambda v: pq_enc(np.maximum(v, 0) / PQMAX))
        dark, light = np.full(3, 2.0), np.full(3, 100.0)
        if trc == 'hlg': cells = [c for c in cells if c[1].max() <= 1000.01]      # HLG の画面の最大は 1000 nit
    sig = np.empty((h, w, 3), np.float32)
    sig[:] = enc(dark)
    cols, rows, k = 7, 4, w / 3840
    top, cw, ch = int(160 * k), w // cols, int((h - 160 * k) / rows)
    text = Image.new('L', (w, h))
    dr = ImageDraw.Draw(text)
    dr.text((40 * k, 40 * k), f'{name}   {title}', font=font(int(64 * k)), fill=255)
    patches = []
    for i, (label, v) in enumerate(cells):
        x, y = i % cols * cw + int(24 * k), top + i // cols * ch + int(10 * k)
        pw, ph = (cw - int(48 * k)) & ~1, (ch - int(100 * k)) & ~1
        x, y = x & ~1, y & ~1
        s = enc(v)
        sig[y:y+ph, x:x+pw] = s
        dr.text((x, y + ph + 12 * k), label, font=font(int(48 * k)), fill=255)
        yuv = [int(c) for c in rgb_to_codes(np.asarray(s, float), mat, bits)]
        back = codes_to_rgb(yuv, mat, bits)
        exp = np.clip(back, 0, 1) if trc == 'sdr' else expected_sdr(back if trc == 'slog3' else np.clip(back, 0, 1), trc, peak)
        m = int(40 * k)                       # 縁は圧縮のにじみがあるので見ない
        patches.append(dict(label=label, rect=[x + m, y + m, pw - 2*m, ph - 2*m], yuv=yuv, sdr=[round(float(e) * 255, 2) for e in exp]))
    a = np.asarray(text, np.float32)[..., None] / 255
    sig = sig * (1 - a) + enc(light).astype(np.float32) * a
    return planes(sig, mat, bits, sub), dict(name=name, width=w, height=h, trc=trc, peak_nit=peak, patches=patches)


def chart_video(name, trc, peak, box=None, sei=None, bits=10, sub='420', w=3840, h=2160, tiles=1, title='', frames=48, av1=False):
    def make():
        frame, info = chart(name, trc, peak, bits, sub, w, h, title)
        path = os.path.join(OUT, name + '.mp4')
        pix = f'yuv{sub}p' + ('' if bits == 8 else f'{bits}le')
        encode(path, (frame for _ in range(frames)), w, h, 24, trc, pix, tiles=tiles, sei=sei, av1=av1)
        if box: add_light_boxes(path, box)
        with open(os.path.join(OUT, name + '.json'), 'w', encoding='utf-8') as f:
            json.dump(info, f, ensure_ascii=False, indent=1)
    return make


def slog3_luts():
    """アプリの標準の変換と同じ結果になる LUT。使うと、LUT なしの「SDR で表示」（PQ のものは「そのまま」）とほぼ同じ絵になる"""
    def table(n, full, out):
        t = np.linspace(0, 1, n)
        b, g, r = np.meshgrid(t, t, t, indexing='ij')                       # R が一番速く変わる
        sig = np.stack([r, g, b], -1).reshape(-1, 3)
        if full: sig = (sig * 1023 - 64) / 876
        c = slog3_linear(sig)
        if out == 'pq':
            v = pq_enc(np.maximum(c, 0) * (WHITE / PQMAX))
        else:
            grid = np.linspace(0, 1, 4096)                                  # 圧縮の曲線は表引き（PQ の目盛り）
            curve = np.array([compress(float(pq_dec(e)) * PQMAX / WHITE, 4000 / WHITE) for e in grid])
            m = np.maximum(c.max(-1), 1e-6)
            v = np.clip((c * (np.interp(pq_enc(m * (WHITE / PQMAX)), grid, curve) / m)[:, None]) @ TO709.T, 0, 1)
            v = np.where(v <= 0.0031308, 12.92 * v, 1.055 * v ** (1 / 2.4) - 0.055)
        return (64 + 876 * v) / 1023 if full else v
    for name, full, out in (('slog3_to_709_video', False, 'sdr'), ('slog3_to_709_full', True, 'sdr'), ('slog3_to_pq_video', False, 'pq')):
        n = 65
        with open(os.path.join(OUT, name + '.cube'), 'w', encoding='ascii', newline='\n') as f:
            f.write(f'TITLE "{name}"\nLUT_3D_SIZE {n}\n')
            f.writelines('%.6f %.6f %.6f\n' % tuple(v) for v in table(n, full, out))


def ramp():
    """なだらかな階調（縞・色の回り・明部のつぶれを目で見る）"""
    w, h = 3840, 2160
    t = np.linspace(0, 1, w)
    bands = [('PQ 0 - 10000 nit', np.repeat(t[:, None], 3, 1))]
    bands += [(f'{a} - {b} nit', np.repeat(pq_enc((a + (b - a) * t) / PQMAX)[:, None], 3, 1)) for a, b in ((0, 5), (0, 100), (100, 1000))]
    for n, c in (('709 red 0 - 4000 nit', (1, 0, 0)), ('709 green', (0, 1, 0)), ('709 blue', (0, 0, 1)), ('skin', (1, .6, .43))):
        nit = pq_dec(t * pq_enc(0.4))[:, None] * PQMAX * (TO2020 @ np.array(c, float))[None]
        bands.append((n, pq_enc(nit / PQMAX)))
    sig = np.zeros((h, w, 3), np.float32)
    text = Image.new('L', (w, h))
    dr = ImageDraw.Draw(text)
    bh = h // len(bands)
    for i, (label, s) in enumerate(bands):
        sig[i*bh:i*bh + bh - 60] = s
        dr.text((30, i*bh + bh - 56), label, font=font(42), fill=255)
        if i == 0:
            for nit in (1, 10, 100, 203, 1000, 4000):   # 目盛り
                x = int(pq_enc(nit / PQMAX) * w)
                dr.line((x, bh - 60, x, bh - 40), fill=255, width=4)
                dr.text((x + 10, bh - 56), str(nit), font=font(42), fill=255) if nit > 1 else None
    a = np.asarray(text, np.float32)[..., None] / 255
    sig = sig * (1 - a) + float(pq_enc(100 / PQMAX)) * a
    f = planes(sig, '2020', 10, '420')
    path = os.path.join(OUT, 'pq_ramp.mp4')
    encode(path, (f for _ in range(48)), w, h, 24, 'pq', 'yuv420p10le', crf=4)
    add_light_boxes(path, 4000)


def motion():
    """夜景風: 暗い背景の上を強い光（最大 4000 nit）が動く。動きのなめらかさ・明るさのちらつき・光の周りの色を見る"""
    w, h, n = 1920, 1080, 300
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    base = np.stack([0.15 + 2.5 * (yy / h) ** 3 * c for c in (0.7, 0.8, 1.2)], -1).astype(np.float32)
    rng = np.random.default_rng(1)
    for _ in range(260):                      # 窓の明かり
        x, y = int(rng.integers(0, w - 16)), int(rng.integers(h // 2, h - 20))
        base[y:y+9, x:x+7] = np.array([1, .75, .45], np.float32) * float(rng.uniform(20, 180))
    lights = [((1.0, .92, .8), 4000, 26, 0.0, .30), ((1.0, .15, .08), 1000, 20, 1.7, .55), ((.2, .5, 1.0), 1500, 22, 3.1, .42), ((.2, 1.0, .35), 800, 18, 4.4, .62)]
    lut = pq_enc(np.linspace(0, 1, 65536) ** 2 * (5000 / PQMAX)).astype(np.float32)      # 平方根の目盛りの表引き
    m = TO2020.astype(np.float32)
    def frames():
        for i in range(n):
            t = 2 * math.pi * i / n           # ひと回りで元に戻る（繰り返し再生でつながる）
            img = base.copy()
            for col, nit, r, ph, cy in lights:
                x, y = w * (.5 + .42 * math.cos(t + ph)), h * (cy + .12 * math.sin(2 * t + ph))
                d2 = (xx - x) ** 2 + (yy - y) ** 2
                glow = nit * (1 / (1 + np.exp(np.minimum((np.sqrt(d2) - r) * .8, 60))) + .02 * np.exp(-d2 / (2 * (r * 5) ** 2)))
                img += glow[..., None] * np.array(col, np.float32)
            x = int(i * w / n)                # 1 コマに同じ幅だけ動く白い棒（203 nit）
            img[40:90, x:x+12] = 203
            lin = np.clip(img @ m.T, 0, 4999)
            yield planes(lut[(np.sqrt(lin / 5000) * 65535).astype(np.int32)], '2020', 10, '420')
    path = os.path.join(OUT, 'pq_motion_1080p60.mp4')
    encode(path, frames(), w, h, 60, 'pq', 'yuv420p10le', crf=14)
    add_light_boxes(path, 4000)


def perf(name, trc, side):
    """速さを見る動画。同じ 8K のタイルを side×side 本並べる（中身は同じ絵のくり返し）"""
    def make():
        ff = find_ffmpeg()
        p, t, m = TAGS[trc]
        tile = os.path.join(OUT, f'_{name}_tile.mp4')
        path = os.path.join(OUT, name + '.mp4')
        try:
            subprocess.run([ff, '-hide_banner', '-v', 'error', '-y', '-f', 'lavfi', '-i', 'testsrc2=s=7680x4320:r=60:d=3', '-vf', 'noise=alls=3:allf=t+u,format=p010le,' + setparams(trc),
                            '-c:v', 'hevc_nvenc', '-profile:v', 'main10', '-preset', 'p1', '-g', '60', '-b:v', '80M', '-tag:v', 'hvc1',
                            '-color_primaries', p, '-color_trc', t, '-colorspace', m, '-color_range', 'tv', tile], check=True, stdin=subprocess.DEVNULL)
            subprocess.run([ff, '-hide_banner', '-v', 'error', '-y', '-i', tile, *(['-map', '0:v'] * (side * side)), '-c', 'copy', '-tag:v', 'hvc1', path], check=True, stdin=subprocess.DEVNULL)
        finally:
            if os.path.exists(tile): os.remove(tile)
    return make


# 名前, 説明, 作る関数, big か
ITEMS = [
    ('pq_chart_1000',   '基本。MaxCLL 1000（入れ物に記録）',            chart_video('pq_chart_1000', 'pq', 1000, box=1000, title='PQ  MaxCLL 1000')),
    ('pq_chart_4000',   'MaxCLL 4000。1000 より明部の階調が残り、全体は少し暗い', chart_video('pq_chart_4000', 'pq', 4000, box=4000, title='PQ  MaxCLL 4000')),
    ('pq_chart_noinfo', '明るさの情報なし → 1000 として扱う',            chart_video('pq_chart_noinfo', 'pq', 1000, title='PQ  no light info')),
    ('pq_chart_sei4000', '情報が映像の中（SEI）だけ。pq_chart_4000 と同じ結果になること', chart_video('pq_chart_sei4000', 'pq', 4000, sei=4000, title='PQ  4000 in SEI only')),
    ('pq_chart_av1_4000', 'AV1。情報が映像の中だけ。pq_chart_4000 と同じ結果になること（libsvtav1 が要る）', chart_video('pq_chart_av1_4000', 'pq', 4000, sei=4000, av1=True, title='PQ  AV1  4000 in stream only')),
    ('hlg_chart',       'HLG',                                          chart_video('hlg_chart', 'hlg', 1000, title='HLG')),
    ('hlg_chart_8bit',  'HLG の 8bit（一部のカメラ）。hlg_chart とほぼ同じ絵になること', chart_video('hlg_chart_8bit', 'hlg', 1000, bits=8, title='HLG  8bit')),
    ('pq_chart_8bit',   'PQ の 8bit。pq_chart_1000 とほぼ同じ絵になること', chart_video('pq_chart_8bit', 'pq', 1000, box=1000, bits=8, title='PQ  8bit')),
    ('pq_chart_422_12bit', '4:2:2 12bit（タイルと別の変換を通る）',      chart_video('pq_chart_422_12bit', 'pq', 1000, box=1000, bits=12, sub='422', title='PQ  4:2:2 12bit')),
    ('pq_chart_8k_tiles2x2', '8K をタイル 2×2 で。継ぎ目が出ないこと',    chart_video('pq_chart_8k_tiles2x2', 'pq', 1000, box=1000, w=7680, h=4320, tiles=2, title='PQ  2x2 tiles', frames=24)),
    ('slog3_chart',     'S-Log3 / S-Gamut3.Cine 10bit。「素材の種類」を Log にすると、pq_chart_4000 とほぼ同じ絵になること', chart_video('slog3_chart', 'slog3', 4000, title='S-Log3 / S-Gamut3.Cine  10bit')),
    ('slog3_chart_8bit', '同 8bit（一部のカメラ）',                     chart_video('slog3_chart_8bit', 'slog3', 4000, bits=8, title='S-Log3 / S-Gamut3.Cine  8bit')),
    ('slog3_chart_422', '同 4:2:2 10bit（CPU デコードなど、別の変換を通る）', chart_video('slog3_chart_422', 'slog3', 4000, sub='422', title='S-Log3 / S-Gamut3.Cine  4:2:2 10bit')),
    ('slog3_to_709_video.cube', 'S-Log3 用の LUT（slog3_to_709_full・slog3_to_pq_video も一緒に作る）', slog3_luts),
    ('sdr_chart_10bit', 'SDR 10bit。今までと同じ値で出ること',           chart_video('sdr_chart_10bit', 'sdr', 0, title='SDR BT.709 10bit')),
    ('sdr_chart_8bit',  'SDR 8bit。今までと同じ値で出ること',            chart_video('sdr_chart_8bit', 'sdr', 0, bits=8, title='SDR BT.709 8bit')),
    ('dv5_chart',       'Dolby Vision プロファイル 5 で、コマごとの補正（RPU）が無いもの。pq_chart_1000 とほぼ同じ絵になること', dv5_video('dv5_chart')),
    ('dv5_rpu',         'プロファイル 5 ＋ コマごとの補正（RPU）。1 秒ごとに補正なし → 多項式 → MMR。対応すれば 3 つとも pq_chart_1000 と同じ絵になる', dv5_rpu_video('dv5_rpu')),
    ('dv81_chart',      'Dolby Vision 8.1（HDR10 と互換）。知らせは出ず、pq_chart_1000 と同じ結果になること', dv_compat('dv81_chart', 8, 1, chart_video('dv81_chart', 'pq', 1000, box=1000, title='Dolby Vision 8.1 (HDR10)'))),
    ('dv84_chart',      'Dolby Vision 8.4（HLG と互換。iPhone と同じ種類）。知らせは出ず、hlg_chart と同じ結果になること', dv_compat('dv84_chart', 8, 4, chart_video('dv84_chart', 'hlg', 1000, title='Dolby Vision 8.4 (HLG)'))),
    ('hlg_chart_sei147', '放送の HLG。映像の印は SDR（BT.2020）で、SEI 147 にだけ HLG と書いてある。hlg_chart と同じ結果になること',
     retagged('hlg_chart_sei147', chart_video('hlg_chart_sei147', 'hlg', 1000, title='HLG  in SEI 147 only'), (9, 14, 9), sei=bytes.fromhex('4e0193011280'))),
    ('dv81_notag',      'Dolby Vision 8.1 で、映像に色の印が無い。pq_chart_noinfo と同じ結果になること',
     retagged('dv81_notag', chart_video('dv81_notag', 'pq', 1000, title='Dolby Vision 8.1  no color tags'), (2, 2, 2), dolby=(8, 1))),
    ('pq_ramp',         '階調（縞・明部のつぶれ・色の回り）',             ramp),
    ('pq_motion_1080p60', '夜景風の動き（ちらつき・なめらかさ）',         motion),
]
BIG = [(f'perf_{t}_{k}', f'{k} 60fps の速さ（{t.upper()}）', perf(f'perf_{t}_{k}', t, s)) for k, s in (('16k_2x2', 2), ('32k_4x4', 4)) for t in ('sdr', 'pq')]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--only'); ap.add_argument('--force', action='store_true'); ap.add_argument('--list', action='store_true'); ap.add_argument('--big', action='store_true')
    a = ap.parse_args()
    only = set(a.only.split(',')) if a.only else None
    items = [i for i in ITEMS + BIG if i[0] in only] if only else ITEMS + (BIG if a.big else [])
    if a.list:
        for n, note, _ in ITEMS + BIG: print(f'  {n:<22} {note}')
        return
    os.makedirs(OUT, exist_ok=True)
    failed = []
    for n, note, make in items:
        path = os.path.join(OUT, n if n.endswith('.cube') else n + '.mp4')
        if os.path.exists(path) and not a.force:
            print(f'  あるので飛ばす: {n}'); continue
        t = time.time()
        print(f'{n}  {note}', flush=True)
        try:
            make()
            print(f'    {os.path.getsize(path) / 1e6:.1f} MB  {time.time() - t:.0f} 秒')
        except Exception as e:
            print(f'    作れません: {type(e).__name__}: {e}')
            failed.append(n)
            for p in (path, path[:-4] + '.json'):
                if os.path.exists(p): os.remove(p)
    if failed: sys.exit('作れなかったもの: ' + ', '.join(failed))


if __name__ == '__main__':
    main()
