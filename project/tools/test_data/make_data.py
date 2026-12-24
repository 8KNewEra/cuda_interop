# テストデータを作る（make_*.bat から呼ぶ。中身の一覧と見方は README.md）
#   python make_data.py <組> [幅 高さ [枚数] | 枚数] [--only 名前,…] [--force] [--list]
#     組: png jpg tiff exr dpx seq16k big misc video all
#   出力: このファイルと同じ階層の <組>/<名前>/。もうあるものは飛ばす（--force で作り直す）。8K 以外の大きさは名前の 8k が 3840x2160 などに変わる
#   要るもの: FFmpeg（環境変数 FFMPEG → ../../3rdparty/ffmpeg/bin → PATH の順に探す）、
#             numpy・OpenEXR・tifffile・imagecodecs・Pillow（bat が .venv に入れる）
import argparse
import os
import shutil
import struct
import subprocess
import sys
import time
import zlib
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
W, H = 7680, 4320                             # 8k_ で始まるデータの大きさ（引数で変わる）
ARGS = None
FAILED = []


# ---------------------------------------------------------------- 共通
def find_ffmpeg():
    exe = 'ffmpeg.exe' if os.name == 'nt' else 'ffmpeg'
    for p in (os.environ.get('FFMPEG'), os.path.join(HERE, '..', '..', '3rdparty', 'ffmpeg', 'bin', exe), shutil.which('ffmpeg')):
        if p and os.path.isfile(p):
            return os.path.abspath(p)
    sys.exit('FFmpeg が見つかりません。project\\3rdparty\\ffmpeg\\bin に置くか、環境変数 FFMPEG で ffmpeg.exe の場所を指定してください')


def ff(*a):
    subprocess.run([find_ffmpeg(), '-hide_banner', '-v', 'error', '-y', *map(str, a)], check=True, stdin=subprocess.DEVNULL)


def ff_try(*a, what='この FFmpeg'):          # 書けなければ飛ばす（最後の引数が出力。空のファイルを残さない）
    r = subprocess.run([find_ffmpeg(), '-hide_banner', '-v', 'quiet', '-y', *map(str, a)], stdin=subprocess.DEVNULL)
    if r.returncode:
        print(f'    {what}では書けない: {os.path.basename(a[-1])}')
        if os.path.exists(a[-1]):
            os.remove(a[-1])


class Item:
    """1 つのデータ（フォルダ 1 つ）。mb = 1 枚の目安の MB、make(出力フォルダ, 枚数)"""
    def __init__(self, name, mb, note, make, frames=None):
        self.name, self.mb, self.note, self.make, self.frames = name, mb, note, make, frames

    def count(self):
        return self.frames if self.frames else ARGS.frames

    def resized(self):                       # 引数の大きさで作るもの（ほかは大きさが決まっている）
        return self.name.startswith('8k_') and (W, H) != (7680, 4320)

    def out(self):                           # 出力のフォルダの名前
        return f'{W}x{H}_{self.name[3:]}' if self.resized() else self.name

    def total_mb(self):
        return self.mb * self.count() * (W * H / (7680 * 4320) if self.resized() else 1)


def run(group, items):
    only = set(ARGS.only.split(',')) if ARGS.only else None
    items = [i for i in items if not only or i.name in only]
    if ARGS.list:
        for i in items:
            print(f'  {group}/{i.out():<28} 約 {i.total_mb() / 1000:6.2f} GB  {i.note}')
        return
    root = os.path.join(HERE, group)
    todo = []
    for i in items:
        d = os.path.join(root, i.out())
        have = len(os.listdir(d)) if os.path.isdir(d) else 0
        other = ARGS.frames_given and not i.frames and have != i.count()   # 枚数を指定して、今あるものと違う
        if have and not ARGS.force and not other:
            print(f'  あるので飛ばす: {group}/{i.out()}（{have} 枚）' if not i.frames else f'  あるので飛ばす: {group}/{i.out()}')
        else:
            todo.append((i, d))
    if not todo:
        return
    need = sum(i.total_mb() for i, _ in todo) * 1.1e6
    free = shutil.disk_usage(HERE).free
    if need > free:
        sys.exit(f'{group}: 空き容量が足りません（要る量 約 {need / 1e9:.0f} GB / 空き {free / 1e9:.0f} GB）。枚数か --only で減らしてください')
    for i, d in todo:
        t = time.time()
        print(f'{group}/{i.out()}  {i.note}', flush=True)
        tmp = d + '.tmp'                      # 途中で止めたものを「できている」と見なさない
        shutil.rmtree(tmp, ignore_errors=True)
        os.makedirs(tmp)
        try:
            i.make(tmp, i.count())
        except Exception as e:                # 1 つ失敗しても残りは作る（最後にまとめて知らせる）
            print(f'    作れません: {type(e).__name__}: {e}')
            FAILED.append(f'{group}/{i.out()}')
            shutil.rmtree(tmp, ignore_errors=True)
            continue
        if not any(fs for _, _, fs in os.walk(tmp)):
            FAILED.append(f'{group}/{i.out()}')
            shutil.rmtree(tmp, ignore_errors=True)
            continue
        shutil.rmtree(d, ignore_errors=True)
        os.replace(tmp, d)
        size = sum(os.path.getsize(os.path.join(r, f)) for r, _, fs in os.walk(d) for f in fs)
        print(f'    {size / 1e6:.0f} MB  {time.time() - t:.0f} 秒')


NOISE = 'noise=alls=3:allf=t+u'              # 写真・CG に近い弱いノイズ（毎コマ変わる）


def src(n, w=None, h=None, fps=24):          # 動くテストパターン n 枚（大きさを省くと W×H）
    w, h = w or W, h or H
    return ['-f', 'lavfi', '-i', f'testsrc2=s={w}x{h}:r={fps}', '-frames:v', n]


# ---------------------------------------------------------------- PNG / JPEG / DPX（FFmpeg が書く）
def ffseq(pix, name, vf=None, opts=()):
    def make(d, n):
        ff(*src(n), *(['-vf', vf] if vf else []), '-pix_fmt', pix, *opts, os.path.join(d, name))
    return make


def group_png():
    n16 = 'format=rgb48le,' + NOISE
    run('png', [
        Item('8k_png8',        3,  '8bit RGB・ノイズなし（軽い）',     ffseq('rgb24',   'p8_%04d.png')),
        Item('8k_png16',       6,  '16bit RGB・ノイズなし',           ffseq('rgb48be', 'p16_%04d.png', 'format=rgb48le')),
        Item('8k_png8_noise',  33, '8bit RGB・弱いノイズ（写真・CG に近い。速さの基準）', ffseq('rgb24', 'p8n_%04d.png', NOISE)),
        Item('8k_png16_noise', 65, '16bit RGB・弱いノイズ（速さの基準）', ffseq('rgb48be', 'p16n_%04d.png', n16)),
    ])


def group_jpg():
    run('jpg', [
        Item('8k_jpg_420',         2,  '4:2:0・baseline', ffseq('yuvj420p', 'j420_%04d.jpg', None, ['-q:v', 3])),
        Item('8k_jpg_444_noise',   13, '4:4:4・弱いノイズ', ffseq('yuvj444p', 'j444n_%04d.jpg', NOISE, ['-q:v', 3])),
        Item('8k_jpg_progressive', 5,  'progressive（展開は nvJPEG の中の CPU）', make_progressive),
    ])


def make_progressive(d, n):                  # FFmpeg は progressive を書けないので Pillow（libjpeg）で
    from PIL import Image
    for k, a in enumerate(pattern(n, 'rgb24')):
        Image.fromarray(a).save(os.path.join(d, f'jprog_{k + 1:04d}.jpg'), quality=90, progressive=True)


def group_dpx():
    def one(pix):
        return ffseq(pix, 'dpx_%04d.dpx')
    run('dpx', [
        Item('8k_dpx8',  100, '8bit RGB',                                  one('rgb24')),
        Item('8k_dpx10', 133, '10bit RGB・method A・ビッグエンディアン（映画・VFX で一番多い）', one('gbrp10be')),
        Item('8k_dpx12', 200, '12bit RGB・method A',                       one('gbrp12be')),
        Item('8k_dpx16', 200, '16bit RGB',                                 one('rgb48be')),
    ])


def pattern(n, pix, vf=None, w=None, h=None):   # テストパターンを numpy の配列で 1 枚ずつ（大きさを省くと W×H）
    import numpy as np
    w, h = w or W, h or H
    dt = np.dtype('u1') if pix in ('rgb24', 'rgba') else np.dtype('<u2')
    ch = 4 if pix.startswith('rgba') else 3
    size = w * h * ch * dt.itemsize
    p = subprocess.Popen([find_ffmpeg(), '-v', 'error', *map(str, src(n, w, h)), *(['-vf', vf] if vf else []), '-pix_fmt', pix, '-f', 'rawvideo', '-'],
                         stdout=subprocess.PIPE, stdin=subprocess.DEVNULL)
    try:
        for _ in range(n):
            b = p.stdout.read(size)
            if len(b) != size:
                raise RuntimeError('FFmpeg からの絵が足りません')
            yield np.frombuffer(b, dt).reshape(h, w, ch)
    finally:
        p.stdout.close()
        p.wait()


# ---------------------------------------------------------------- TIFF
def group_tiff():
    # FFmpeg の LZW / Deflate は 1 枚が帯 1 本（展開は CPU）。ほかのソフト（libtiff・Photoshop など）は小さな帯かタイル ＋ 予測（展開は GPU）
    def fft(pix, comp, vf=None):
        return ffseq(pix, 'tif_%04d.tif', vf, ['-compression_algo', comp])

    def libtiff(bits, comp, tile=False, predictor=True, big=False, flt=False):
        def make(d, n):
            import numpy as np
            import tifffile
            for k, a in enumerate(pattern(n, 'rgb24' if bits == 8 else 'rgb48le', NOISE if bits == 8 else 'format=rgb48le,' + NOISE)):
                if flt:
                    a = a.astype(np.float32) / 65535.0
                opt = dict(tile=(256, 256)) if tile else dict(rowsperstrip=max(1, 8192 // (a.shape[1] * a.shape[2] * a.itemsize)))
                tifffile.imwrite(os.path.join(d, f'tif_{k + 1:04d}.tif'), a, photometric='rgb', compression=comp, predictor=predictor,
                                 byteorder='>' if big else '<', maxworkers=os.cpu_count(), metadata=None, **opt)
        return make

    n16 = 'format=rgb48le,' + NOISE
    run('tiff', [
        Item('8k_tif8_raw',            100, '8bit・非圧縮',                          fft('rgb24', 'raw')),
        Item('8k_tif16_raw',           200, '16bit・非圧縮',                         fft('rgb48le', 'raw')),
        Item('8k_tif8_packbits',       100, '8bit・PackBits（1 行 1 本の帯）',         fft('rgb24', 'packbits')),
        Item('8k_tif8_lzw_1strip',     33,  '8bit・LZW・帯 1 本・ノイズ（展開は CPU）',  fft('rgb24', 'lzw', NOISE)),
        Item('8k_tif16_lzw_1strip',    66,  '16bit・LZW・帯 1 本・ノイズ（展開は CPU）', fft('rgb48le', 'lzw', n16)),
        Item('8k_tif8_zip_1strip',     27,  '8bit・Deflate・帯 1 本・ノイズ（展開は CPU）',  fft('rgb24', 'deflate', NOISE)),
        Item('8k_tif16_zip_1strip',    60,  '16bit・Deflate・帯 1 本・ノイズ（展開は CPU）', fft('rgb48le', 'deflate', n16)),
        Item('8k_tif8_zipp_strips',    32,  '8bit・Deflate ＋ 予測・8KB の帯（展開は GPU）', libtiff(8, 'deflate')),
        Item('8k_tif8_zipp_tiles',     28,  '8bit・Deflate ＋ 予測・256×256 のタイル（展開は GPU）', libtiff(8, 'deflate', tile=True)),
        Item('8k_tif8_lzwp_strips',    34,  '8bit・LZW ＋ 予測・8KB の帯（Photoshop / libtiff 風）', libtiff(8, 'lzw')),
        Item('8k_tif16_zipp_strips',   67,  '16bit・Deflate ＋ 予測・8KB の帯',         libtiff(16, 'deflate')),
        Item('8k_tif16_zipp_tiles',    65,  '16bit・Deflate ＋ 予測・タイル',           libtiff(16, 'deflate', tile=True)),
        Item('8k_tif16_lzwp_strips',   66,  '16bit・LZW ＋ 予測・8KB の帯',            libtiff(16, 'lzw')),
        Item('8k_tif16_lzw_mm',        66,  '16bit・LZW・予測なし・ビッグエンディアン',    libtiff(16, 'lzw', predictor=False, big=True)),
        Item('8k_tif32f_zipp_tiles',   109, '32bit 浮動小数・Deflate ＋ 浮動小数の予測・タイル', libtiff(16, 'deflate', tile=True, flt=True)),
    ])


# ---------------------------------------------------------------- EXR
def write_exr(path, img, comp, half=False, extra=None, **head):
    import numpy as np
    import OpenEXR
    a = img.astype(np.float16 if half else np.float32)
    ch = {c: np.ascontiguousarray(a[..., k]) for k, c in enumerate('RGBA'[:a.shape[-1]])}
    ch.update(extra or {})
    OpenEXR.File({'compression': getattr(OpenEXR, comp + '_COMPRESSION'), 'type': OpenEXR.scanlineimage, **head}, ch).write(path)


def exr_pattern(jobs):                       # テストパターン（0〜1）。jobs = (圧縮, half)
    def make(d, n):
        with ThreadPoolExecutor(4) as ex:
            fs = []
            for k, a in enumerate(pattern(n, 'rgb48le')):
                fs.append(ex.submit(write_exr, os.path.join(d, f'exr_{k + 1:04d}.exr'), a / 65535.0, *jobs))
                while len(fs) > 4:
                    fs.pop(0).result()
            for x in fs:
                x.result()
    return make


_photo = None


def photo_base(n):
    """写真に近い絵（雲のようななめらかな模様 ＋ くっきりした図形 ＋ 1.0 を超える明るい所）。横に動かすので少し広い"""
    global _photo
    if _photo is not None and _photo.shape[1] >= W + 4 * n:
        return _photo
    import numpy as np
    rng = np.random.default_rng(7)
    bw = W + 4 * n

    def interp(n_out, n_in):                 # 線形補間の重み
        x = np.linspace(0, n_in - 1, n_out)
        i0 = np.floor(x).astype(int)
        i1 = np.minimum(i0 + 1, n_in - 1)
        t = (x - i0).astype(np.float32)
        m = np.zeros((n_out, n_in), np.float32)
        m[np.arange(n_out), i0] += 1 - t
        m[np.arange(n_out), i1] += t
        return m

    def fractal(seed):
        r = np.random.default_rng(seed)
        out, amp = np.zeros((H, bw), np.float32), 1.0
        for cells in (6, 12, 24, 48, 96, 192, 384, 768):
            ch = max(2, cells * H // bw)
            out += amp * (interp(H, ch) @ r.standard_normal((ch, cells)).astype(np.float32) @ interp(bw, cells).T)
            amp *= 0.55
        return out

    n0, n1, n2 = fractal(1), fractal(2), fractal(3)
    base = np.stack([0.35 + 0.18 * n0 + 0.05 * n1, 0.30 + 0.15 * n0 + 0.06 * n2, 0.25 + 0.10 * n0 + 0.10 * n1 - 0.04 * n2], axis=-1)
    tex = (0.75 + 0.25 * np.tanh(n2))[..., None]
    yy, xx = np.ogrid[0:H, 0:bw]
    for k in range(30):
        cx, cy, rad = rng.integers(0, bw), rng.integers(0, H), int(rng.integers(30, 260) * W / 7680) + 2
        col = (0.1 + rng.random(3) * 0.9).astype(np.float32)
        m = (xx - cx) ** 2 + (yy - cy) ** 2 < rad * rad if k % 2 else (abs(xx - cx) < rad) & (abs(yy - cy) < rad // 2)
        base[m] = (col * tex)[m]
    for k in range(12):
        cx, cy, r = rng.integers(0, bw), rng.integers(0, H), int(30 * W / 7680) + 1
        base[max(0, cy - r):cy + r, max(0, cx - r):cx + r] *= 6.0
    _photo = np.clip(base, 0.0, None).astype(np.float32)
    return _photo


def exr_photo(comp, half):
    def make(d, n):
        import numpy as np
        base = photo_base(n)

        def one(k):
            grain = np.random.default_rng(1000 + k).standard_normal((H, W, 3), dtype=np.float32) * 0.012   # フィルムの粒（毎コマ変わる）
            write_exr(os.path.join(d, f'exr_{k + 1:04d}.exr'), base[:, 4 * k:4 * k + W, :] * (1.0 + grain), comp, half)
        with ThreadPoolExecutor(3) as ex:
            list(ex.map(one, range(n)))
    return make


def layer_scene(w, h, t):
    """レイヤー用の絵: 空・床・球（t = 0〜1 で左から右へ動く）。Blender の出すものと同じ約束
       （Z が上。深度は何も無い所が 1e10。色にはアルファが掛かっている）"""
    import numpy as np
    F = np.float32
    y, x = np.mgrid[0:h, 0:w].astype(F)
    px, py = (x + 0.5 - w / 2) / h, (h / 2 - y - 0.5) / h     # 画面の位置。高さが 1
    down = np.maximum(-py - 0.05, 1e-4)                       # 床: 地平線は画面の中央の少し下
    floor = py < -0.07
    depth = np.where(floor, 0.45 / down, F(1e10)).astype(F)
    check = ((np.floor(px * depth * 1.2) + np.floor(depth * 0.8)) % 2 == 0)
    n = np.zeros((h, w, 3), F)
    n[floor] = (0, 0, 1)
    col = np.zeros((h, w, 3), F)
    col[floor] = (0.05, 0.10, 0.30)
    col[floor & check] = (0.60, 0.60, 0.55)
    uv = np.zeros((h, w, 3), F)
    uv[..., 0], uv[..., 1], uv[..., 2] = np.where(floor, (px * depth) % 1.0, 0), np.where(floor, depth % 1.0, 0), floor
    # 球（半径 0.27、奥行き 4）
    r = 0.27
    sx, sy = px - (t - 0.5) * 0.9, py - 0.02
    d2 = sx * sx + sy * sy
    ball = d2 < r * r
    front = np.sqrt(np.maximum(r * r - d2, 0))
    nb = np.stack([sx, -front, sy], -1) / r
    n[ball] = nb[ball]
    col[ball] = (0.80, 0.25, 0.04)
    depth[ball] = (4.0 - front * 4.0)[ball]
    uv[ball] = np.stack([np.arctan2(sx, front) / np.pi + 0.5, sy / r / 2 + 0.5, np.ones_like(sx)], -1)[ball]
    alpha = (floor | ball).astype(F)
    light = np.clip(n @ np.array([-0.45, -0.55, 0.70], F), 0, None)[..., None]
    ao = np.where(ball[..., None], 0.5 + 0.5 * n[..., 2:3], 1.0) * alpha[..., None]
    spec = (light ** 60) * 3.0 * ball[..., None]              # 1.0 を超える光沢
    vec = np.zeros((h, w, 4), F)                              # 動き（画素）: 球だけ右へ
    vec[ball] = (-w / 40, 0, w / 40, 0)
    index = np.where(ball, 2, np.where(floor, 1, 0)).astype(F)
    ids = np.where(ball, 0.6180, np.where(floor, -3.25e18, 0)).astype(F)     # 名前から作った番号（クリプトマット）
    return {'Combined': np.concatenate([col * (0.12 + light) * (0.4 + 0.6 * ao) + spec, alpha[..., None]], -1), 'Depth': depth[..., None],
            'Mist': np.clip((depth - 2) / 10, 0, 1)[..., None], 'Normal': n, 'Vector': vec, 'UV': uv, 'IndexOB': index[..., None],
            'DiffCol': col, 'GlossDir': spec.repeat(3, -1), 'AO': ao.repeat(3, -1), 'CryptoObject00': np.stack([ids, alpha, 0 * ids, 0 * ids], -1)}


LAYER_NAMES = {'Combined': 'RGBA', 'Depth': 'Z', 'Mist': 'Z', 'Normal': 'XYZ', 'Vector': 'XYZW', 'UV': 'UVA', 'IndexOB': 'X',
               'DiffCol': 'RGB', 'GlossDir': 'RGB', 'AO': 'RGB', 'CryptoObject00': 'rgba'}


def layer_channels(scene, names, prefix):    # {名前: 面}。色は half、データは float（Blender の half の書き出しと同じ）
    import numpy as np
    out = {}
    for n in names:
        a = scene[n].astype(np.float16 if LAYER_NAMES[n] in ('RGB', 'RGBA') else np.float32)
        for k, c in enumerate(LAYER_NAMES[n]):
            out[f'{prefix(n)}{c}'] = np.ascontiguousarray(a[..., k])
    return out


def exr_layers_seq(d, n):                    # レイヤーの入った連番（4K 固定）
    import OpenEXR
    for k in range(n):
        ch = layer_channels(layer_scene(3840, 2160, k / max(1, n - 1)), ('Combined', 'Depth', 'Normal'), lambda x: f'ViewLayer.{x}.')
        OpenEXR.File({'compression': OpenEXR.ZIP_COMPRESSION, 'type': OpenEXR.scanlineimage}, ch).write(os.path.join(d, f'exr_{k + 1:04d}.exr'))


def group_exr():
    run('exr', [
        Item('8k_exr_none_half',       200, '非圧縮・half',                           exr_pattern(('NO', True))),
        Item('8k_exr_zip',             20,  'ZIP・float（速さの基準）',                 exr_pattern(('ZIP', False))),
        Item('8k_exr_zips_half',       12,  'ZIPS（1 行ずつ）・half',                   exr_pattern(('ZIPS', True))),
        Item('8k_exr_piz',             30,  'PIZ・float',                            exr_pattern(('PIZ', False))),
        Item('8k_exr_piz_half',        10,  'PIZ・half（VFX で多い）',                  exr_pattern(('PIZ', True))),
        Item('8k_exr_dwaa_half_photo', 29,  'DWAA・half・写真に近い絵',                 exr_photo('DWAA', True)),
        Item('8k_exr_dwab_half_photo', 29,  'DWAB・half・写真に近い絵',                 exr_photo('DWAB', True)),
        Item('8k_exr_dwaa_photo',      29,  'DWAA・float・写真に近い絵',                exr_photo('DWAA', False)),
        Item('4k_exr_layers',          15,  'レイヤー入り（色・深度・法線）。4K 固定',     exr_layers_seq),
    ])


# ---------------------------------------------------------------- 16K の連番・32K までの 1 枚
def group_seq16k():
    def make(alpha):
        def m(d, n):
            ff('-f', 'lavfi', '-i', f'testsrc2=s=16384x12288:r=24{":alpha=255" if alpha else ""}', '-frames:v', n,
               '-pix_fmt', 'rgba' if alpha else 'rgb24', '-compression_level', 3, os.path.join(d, 'p_%04d.png'))
        return m
    run('seq16k', [
        Item('16k_png8_rgba', 25, '16384×12288・8bit RGBA（1 コマ 805MB。VRAM と 4 タイルの書き出しの確認）', make(True)),
        Item('16k_png8_rgb',  20, '16384×12288・8bit RGB', make(False)),
    ])


def group_big():
    import big_images
    sizes = [(30720, 17280), (32768, 32768)]
    ext = {'p': 'png', 't': 'tif', 'e': 'exr', 'd': 'dpx'}
    mb = {'png8': 20, 'png16': 36, 'tif': 22, 'tif1': 20, 'tifraw': 1593, 'exr': 51, 'dpx8': 1593, 'dpx10': 2124}

    def make(w, h, kinds):
        def m(d, _):
            for k in kinds:                  # 名前の最後を数字にしない（連番と見なされないように）
                p = os.path.join(d, f'{w}x{h}_{k}_.{ext[k[0]]}')
                big_images.write(p, w, h, k)
                print(f'    {os.path.basename(p)}  {os.path.getsize(p) / 1e6:.0f} MB', flush=True)
        return m
    items = []
    for w, h in sizes:
        r = w * h / (30720 * 17280)
        light = ['png8', 'png16', 'tif', 'tif1', 'exr']
        heavy = ['tifraw', 'dpx8', 'dpx10']
        items.append(Item(f'{w}x{h}', sum(mb[k] for k in light) * r, 'PNG 8/16bit・TIFF（帯 64 行 / 1 本）・EXR half ZIP を 1 枚ずつ', make(w, h, light), 1))
        items.append(Item(f'{w}x{h}_raw', sum(mb[k] for k in heavy) * r, '非圧縮の TIFF・DPX 8/10bit を 1 枚ずつ', make(w, h, heavy if r < 1.5 else ['dpx8']), 1))
    run('big', items)


# ---------------------------------------------------------------- 開き方・特殊な形式の確認（小さい画像）
def png_bytes(w, h, depth, color, rows, extra=b'', interlace=0):
    def c(t, b):
        return struct.pack('>I', len(b)) + t + b + struct.pack('>I', zlib.crc32(t + b))
    return (b'\x89PNG\r\n\x1a\n' + c(b'IHDR', struct.pack('>IIBBBBB', w, h, depth, color, 0, 0, interlace)) + extra
            + c(b'IDAT', zlib.compress(rows, 6)) + c(b'IEND', b''))


def plte(colors):
    b = b''.join(bytes(x) for x in colors)
    return struct.pack('>I', len(b)) + b'PLTE' + b + struct.pack('>I', zlib.crc32(b'PLTE' + b))


def save(d, name, data):
    with open(os.path.join(d, name), 'wb') as f:
        f.write(data)


def misc_sequence(d, _):                     # 名前と番号の決まり（README の表と見比べる）
    s = os.path.join
    for sub in ('gap', 'photo_times', 'one_only', 'no_number'):
        os.makedirs(s(d, sub))
    ff(*src(40, 1280, 720), s(d, 'gap', 'shot_%04d.png'))
    for k in (5, 6, 12, 25, 26, 27):         # 抜け
        os.remove(s(d, 'gap', f'shot_{k:04d}.png'))
    ff(*src(12, 1280, 720), s(d, 'photo_times', 't%02d.jpg'))
    for k in range(12):                      # 撮影の時刻が名前に付いた写真: まばらなので 1 枚で開く
        os.replace(s(d, 'photo_times', f't{k + 1:02d}.jpg'), s(d, 'photo_times', f'IMG_20261223_{9 + k:02d}{(k * 17) % 60:02d}{(k * 41) % 60:02d}.jpg'))
    ff(*src(1, 1280, 720), s(d, 'one_only', 'frame_0001.png'))
    for k, n in enumerate(('桜.png', '図2.png', '図10.png', 'a & b (final).png')):
        ff('-f', 'lavfi', '-i', f'testsrc2=s=1280x720:r=1,hue=h={k * 80}', '-frames:v', 1, '-update', 1, s(d, 'no_number', n))


def misc_alpha(d, _):                        # 透明: 左から右へ A が 0 → 最大。円は不透明
    import imagecodecs
    import numpy as np
    w, h = 1280, 720
    yy, xx = np.mgrid[0:h, 0:w]
    a = xx / (w - 1)
    a = np.where((xx - 640) ** 2 + (yy - 360) ** 2 < 150 ** 2, 1.0, a)
    rgb = np.stack([np.where(yy < 240, 1.0, 0.1), np.where((yy >= 240) & (yy < 480), 1.0, 0.1), np.where(yy >= 480, 1.0, 0.1)], -1)
    x = np.concatenate([rgb, a[..., None]], -1)
    for bits, dt in ((8, np.uint8), (16, np.uint16)):
        v = (x * (2 ** bits - 1) + 0.5).astype(dt)
        save(d, f'alpha_rgba{bits}_.png', imagecodecs.png_encode(v))
        save(d, f'alpha_gray{bits}_.png', imagecodecs.png_encode(np.ascontiguousarray(v[..., [0, 3]])))
        import tifffile
        tifffile.imwrite(os.path.join(d, f'alpha_rgba{bits}_.tif'), v, photometric='rgb', extrasamples=['unassalpha'], compression='deflate')
    lin = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    write_exr(os.path.join(d, 'alpha_exr_half_.exr'), np.concatenate([lin * a[..., None], a[..., None]], -1), 'ZIP', True)   # EXR は色にアルファが掛かっている


def misc_png(d, _):                          # GPU で読まない PNG（CPU で開く）と、灰色
    import numpy as np
    w, h = 640, 360
    x = np.tile((np.arange(w) * 256 // w).astype(np.uint8), (h, 1))
    x[:, ::32] = 255
    f0 = lambda a: b''.join(b'\0' + r.tobytes() for r in a)
    save(d, 'gray8_.png', png_bytes(w, h, 8, 0, f0(x)))
    save(d, 'gray16_.png', png_bytes(w, h, 16, 0, f0((x.astype('>u2') * 257).astype('>u2'))))
    pal = [(i, 255 - i, (i * 5) & 255) for i in range(256)]
    save(d, 'palette_.png', png_bytes(w, h, 8, 3, f0(x), plte(pal)))
    save(d, 'gray1bit_.png', png_bytes(w, h, 1, 0, f0(np.packbits(x > 127, axis=1))))
    save(d, 'gray4bit_.png', png_bytes(w, h, 4, 0, f0((x[:, 0::2] & 0xF0) | (x[:, 1::2] >> 4))))
    rgb = np.stack([x, x[::-1], np.full_like(x, 80)], -1)
    adam = b''.join(f0(rgb[y0::dy, x0::dx]) for x0, y0, dx, dy in
                    ((0, 0, 8, 8), (4, 0, 8, 8), (0, 4, 4, 8), (2, 0, 4, 4), (0, 2, 2, 4), (1, 0, 2, 2), (0, 1, 1, 2)))
    save(d, 'interlaced_.png', png_bytes(w, h, 8, 2, adam, interlace=1))
    good = png_bytes(w, h, 8, 2, f0(rgb))
    save(d, 'rgb8_.png', good)
    save(d, 'broken_truncated_.png', good[:len(good) * 6 // 10])


def misc_exr(d, _):                          # EXR のいろいろな作り
    import numpy as np
    import OpenEXR
    w, h = 960, 540
    img = next(iter(pattern(1, 'rgb48le', None, w, h))) / 65535.0
    p = lambda n: os.path.join(d, n)
    for c in ('NO', 'RLE', 'ZIPS', 'ZIP', 'PIZ', 'PXR24', 'B44', 'B44A', 'DWAA', 'DWAB'):
        write_exr(p(f'comp_{"NONE" if c == "NO" else c}_half_.exr'), img, c, True)
    write_exr(p('comp_PIZ_float_.exr'), img, 'PIZ')
    write_exr(p('hdr_over_1_.exr'), img * np.linspace(0, 8, w)[None, :, None], 'ZIP', True)
    a = img.astype(np.float16)
    ch = lambda pre, v, names='RGB': {pre + c: np.ascontiguousarray(v[..., k]) for k, c in enumerate(names)}
    z = np.ascontiguousarray(a[..., 0]).astype(np.float32)
    head = {'compression': OpenEXR.ZIP_COMPRESSION, 'type': OpenEXR.scanlineimage}
    OpenEXR.File(dict(head), {**ch('', a), **ch('diffuse.', a * np.float16(0.5)), 'Z': z}).write(p('layers_with_rgb_.exr'))
    OpenEXR.File(dict(head), {**ch('ViewLayer.Combined.', a), 'ViewLayer.Depth.Z': z}).write(p('layers_blender_.exr'))
    OpenEXR.File(dict(head), {'Y': np.ascontiguousarray(a[..., 1])}).write(p('gray_Y_.exr'))
    OpenEXR.File([OpenEXR.Part({**head, 'name': 'beauty'}, ch('', a), 'beauty'), OpenEXR.Part({**head, 'name': 'depth'}, {'Z': z}, 'depth')]).write(p('multipart_.exr'))
    dw = (np.array([100, 60], np.int32), np.array([100 + w - 1, 60 + h - 1], np.int32))
    full = (np.array([0, 0], np.int32), np.array([w + 199, h + 119], np.int32))
    OpenEXR.File({**head, 'dataWindow': dw, 'displayWindow': full}, ch('', a)).write(p('cropped_window_.exr'))


def misc_exr_layers(d, _):                   # レイヤーの切り替え（Blender のマルチレイヤーと、パートに分けたもの）
    import numpy as np
    import OpenEXR
    w, h = 1920, 1080
    s = layer_scene(w, h, 0.5)
    p = lambda n: os.path.join(d, n)
    head = lambda c, **k: {'compression': getattr(OpenEXR, c + '_COMPRESSION'), 'type': OpenEXR.scanlineimage, **k}
    blender = lambda layer: layer_channels(s, LAYER_NAMES, lambda n: f'{layer}.{n}.')
    for c in ('ZIP', 'PIZ', 'DWAA'):
        OpenEXR.File(head(c), blender('ViewLayer')).write(p(f'blender_{c}_.exr'))
    # 2 つのビューレイヤー（2 つ目は床だけの色違い）
    back = {'Combined': s['Combined'][..., [2, 1, 0, 3]], 'Depth': s['Depth']}
    OpenEXR.File(head('ZIP'), {**layer_channels(s, ('Combined', 'Depth'), lambda n: f'Main.{n}.'),
                               **layer_channels(back, ('Combined', 'Depth'), lambda n: f'Swapped.{n}.')}).write(p('two_view_layers_.exr'))
    # パートに分けたもの（Nuke・Houdini など）。色は 2 つ目のパート
    parts = [('depth', layer_channels(s, ('Depth',), lambda n: '')), ('beauty', layer_channels(s, ('Combined',), lambda n: '')),
             ('normal', layer_channels(s, ('Normal',), lambda n: ''))]
    OpenEXR.File([OpenEXR.Part(head('ZIP', name=n), c, n) for n, c in parts]).write(p('multipart_.exr'))
    OpenEXR.File(head('PIZ'), layer_channels(s, ('Depth',), lambda n: '')).write(p('depth_only_.exr'))
    # 絵のある範囲が表示の範囲より小さい / 外にはみ出す
    ch = blender('ViewLayer')
    dw = lambda x, y: (np.array([x, y], np.int32), np.array([x + w - 1, y + h - 1], np.int32))
    full = lambda a, b: (np.array([0, 0], np.int32), np.array([a - 1, b - 1], np.int32))
    OpenEXR.File(head('ZIP', dataWindow=dw(320, 180), displayWindow=full(2560, 1440)), ch).write(p('cropped_.exr'))
    OpenEXR.File(head('ZIP', dataWindow=dw(-100, -100), displayWindow=full(w - 200, h - 200)), ch).write(p('overscan_.exr'))


def misc_turn(d, _):                         # 向きの付いた画像と動画。正しく開けばどれも同じ絵（矢印が上・赤い角が左上）に見える
    import numpy as np
    import tifffile
    from PIL import Image, ImageDraw
    w, h = 640, 960
    img = Image.new('RGB', (w, h), (40, 60, 90))
    g = ImageDraw.Draw(img)
    for x in range(0, w, 80):
        g.line([(x, 0), (x, h)], fill=(70, 90, 120))
    for y in range(0, h, 80):
        g.line([(0, y), (w, y)], fill=(70, 90, 120))
    g.polygon([(320, 120), (500, 360), (390, 360), (390, 760), (250, 760), (250, 360), (140, 360)], fill=(240, 240, 240))   # 上向きの矢印
    for (x, y), c in (((0, 0), (230, 40, 40)), ((w - 160, 0), (40, 200, 60)), ((0, h - 160), (50, 90, 240)), ((w - 160, h - 160), (240, 210, 40))):
        g.rectangle([x, y, x + 159, y + 159], fill=c)     # 左上 赤・右上 緑・左下 青・右下 黄
    a = np.asarray(img)
    # EXIF の 1〜8 を付けたファイルに入れる絵（読む側が直すと a に戻る）
    store = {1: a, 2: a[:, ::-1], 3: a[::-1, ::-1], 4: a[::-1], 5: a.swapaxes(0, 1), 6: np.rot90(a, 1), 7: a.swapaxes(0, 1)[::-1, ::-1], 8: np.rot90(a, -1)}
    for o, v in store.items():
        im = Image.fromarray(np.ascontiguousarray(v))
        ex = Image.Exif()
        ex[0x0112] = o
        im.save(os.path.join(d, f'exif{o}_.jpg'), quality=92, subsampling=0, exif=ex)
        if o == 6:
            im.save(os.path.join(d, 'exif6_.png'), exif=ex)
            for name, kw in (('exif6_.tif', {}), ('exif6_big_mm_.tif', {'bigtiff': True, 'byteorder': '>'})):
                tifffile.imwrite(os.path.join(d, name), np.ascontiguousarray(v), photometric='rgb', extratags=[(274, 3, 1, o, True)], metadata=None, **kw)
    # 動画: 絵を回しておき、再生するときに戻す印（表示行列）を付ける
    tmp = os.path.join(d, 'tmp.png')
    for name, v, turn in (('right90', np.rot90(a, 1), ['-display_rotation', -90]), ('left90', np.rot90(a, -1), ['-display_rotation', 90]),
                          ('180', a[::-1, ::-1], ['-display_rotation', 180]), ('mirror', a[:, ::-1], ['-display_rotation', 0, '-display_hflip'])):
        Image.fromarray(np.ascontiguousarray(v)).save(tmp)
        raw = os.path.join(d, 'tmp.mp4')
        ff('-loop', 1, '-framerate', 30, '-i', tmp, '-f', 'lavfi', '-i', 'color=magenta:s=40x40:r=30', '-frames:v', 60,
           '-filter_complex', "[0][1]overlay=x='mod(t*240,W)':y=H/2-20,format=yuv420p", '-c:v', 'libx264', '-crf', 12, raw)
        for ext in ('mp4', 'mkv') if name == 'right90' else ('mp4',):
            ff(*turn, '-i', raw, '-c', 'copy', os.path.join(d, f'video_{name}_.{ext}'))
        os.remove(raw)
    os.remove(tmp)


def misc_tiff(d, _):
    import numpy as np
    import tifffile
    w, h = 960, 540
    a = next(iter(pattern(1, 'rgb24', None, w, h)))
    p = lambda n: os.path.join(d, n)
    tifffile.imwrite(p('rgb8_lzw_.tif'), a, photometric='rgb', compression='lzw')
    tifffile.imwrite(p('gray16_zip_.tif'), a[..., 0].astype(np.uint16) * 257, photometric='minisblack', compression='deflate')
    tifffile.imwrite(p('half_zip_.tif'), (a / 255.0).astype(np.float16), photometric='rgb', compression='deflate')
    tifffile.imwrite(p('bigtiff_zip_.tif'), a, photometric='rgb', compression='deflate', bigtiff=True)
    tifffile.imwrite(p('planar_.tif'), np.moveaxis(a, -1, 0), photometric='rgb', planarconfig='separate')
    tifffile.imwrite(p('uint32_.tif'), a.astype(np.uint32) * 16843009, photometric='rgb')
    cmyk = np.concatenate([255 - a, np.zeros((h, w, 1), np.uint8)], -1)
    tifffile.imwrite(p('cmyk_.tif'), cmyk, photometric='separated')


def misc_other(d, _):                        # CPU（FFmpeg）で開く形式。FFmpeg の作りで書けないものは飛ばす
    kinds = [('bmp', 'bgr24', []), ('tga', 'rgb24', []), ('webp', 'yuv420p', []), ('jp2', 'rgb24', []), ('jxl', 'rgb24', []),
             ('qoi', 'rgb24', []), ('hdr', 'gbrpf32le', []), ('ppm', 'rgb24', []), ('sgi', 'rgb24', []), ('avif', 'yuv420p', ['-still-picture', 1])]
    for ext, pix, opt in kinds:
        ff_try(*src(1, 1280, 720), '-pix_fmt', pix, *opt, *([] if ext == 'avif' else ['-update', 1]), os.path.join(d, f'still_.{ext}'))
    ff_try(*src(24, 640, 360), '-plays', 0, '-f', 'apng', os.path.join(d, 'animated_.png'))   # 動く PNG（動画として開く）


def group_misc():
    run('misc', [
        Item('sequence', 8, '連番の決まり（抜け・1 枚だけ・時刻の名前・日本語の名前）', misc_sequence, 1),
        Item('alpha',    3, '透明度（PNG・TIFF・EXR）',                       misc_alpha, 1),
        Item('png',      1, '灰色・パレット・1 / 4bit・インターレース・途中で切れたもの', misc_png, 1),
        Item('exr',      40, '圧縮 10 種・レイヤー・複数パート・範囲の違うもの',      misc_exr, 1),
        Item('exr_layers', 57, 'EXR のレイヤー（色・深度・法線・UV・マスクなど）',  misc_exr_layers, 1),
        Item('turn',      2, '向き（回転・反転）の付いた写真と動画',              misc_turn, 1),
        Item('tiff',     15, '灰色・half・BigTIFF・面ごと・CMYK・32bit 整数',      misc_tiff, 1),
        Item('other',    12, 'BMP・TGA・WebP・JPEG 2000・JPEG XL・QOI・HDR・AVIF など', misc_other, 1),
    ])


# ---------------------------------------------------------------- 動画
def video_cpu(d, _):
    """CPU デコードの画素形式（tools/pixfmt の確認にも使う。名前は pf01〜pf16 のまま）"""
    p = lambda n: os.path.join(d, n)
    tone = lambda t: ['-f', 'lavfi', '-i', f'sine=f=440:d={t}']
    s = lambda size, t, r=30: ['-f', 'lavfi', '-i', f'testsrc2=s={size}:r={r}:d={t}']
    pcm = ['-c:a', 'pcm_s16le', '-shortest']
    hd, x265 = '1920x1080', ['-c:v', 'libx265', '-x265-params', 'log-level=error', '-preset', 'ultrafast']
    jobs = [
        ('pf01_mjpeg_yuvj422p.avi',         s(hd, 2) + tone(2),         ['-c:v', 'mjpeg', '-pix_fmt', 'yuvj422p', '-q:v', 3] + pcm),
        ('pf02_prores4444_yuva444p10.mov',  s(hd, 1) + tone(1),         ['-c:v', 'prores_ks', '-profile:v', '4444', '-pix_fmt', 'yuva444p10le'] + pcm),
        ('pf03_dnxhr444_yuv444p10.mov',     s(hd, .4) + tone(.4),       ['-c:v', 'dnxhd', '-profile:v', 'dnxhr_444', '-pix_fmt', 'yuv444p10le'] + pcm),
        ('pf04_hevc_yuv422p10.mkv',         s(hd, 2) + tone(2),         x265 + ['-pix_fmt', 'yuv422p10le'] + pcm),
        ('pf05_hevc_yuv444p12.mkv',         s(hd, 2) + tone(2),         x265 + ['-pix_fmt', 'yuv444p12le'] + pcm),
        ('pf06_h264_yuv444p.mkv',           s(hd, 2) + tone(2),         ['-c:v', 'libx264', '-pix_fmt', 'yuv444p', '-preset', 'ultrafast'] + pcm),
        ('pf07_raw_bgr24.avi',              s('960x540', .5) + tone(.5), ['-c:v', 'rawvideo', '-pix_fmt', 'bgr24'] + pcm),
        ('pf08_ffv1_gbrp12.mkv',            s(hd, 1) + tone(1),         ['-c:v', 'ffv1', '-pix_fmt', 'gbrp12le'] + pcm),
        ('pf09_raw_pal8.avi',               s(hd, 1, 10),               ['-vf', 'split[a][b];[a]palettegen[p];[b][p]paletteuse', '-c:v', 'rawvideo', '-pix_fmt', 'pal8']),
        ('pf10_ffv1_gray16.mkv',            s(hd, 2) + tone(2),         ['-c:v', 'ffv1', '-pix_fmt', 'gray16le'] + pcm),
        ('pf11_vp9_yuv444p.mkv',            s(hd, 2) + tone(2),         ['-c:v', 'libvpx-vp9', '-pix_fmt', 'yuv444p', '-deadline', 'realtime', '-cpu-used', 8, '-b:v', '4M'] + pcm),
        ('pf12_raw_rgb48le.nut',            s('640x360', .5) + tone(.5), ['-c:v', 'rawvideo', '-pix_fmt', 'rgb48le'] + pcm),
        ('pf13_utvideo_gbrap.avi',          s('960x540', .5) + tone(.5), ['-c:v', 'utvideo', '-pix_fmt', 'gbrap'] + pcm),
        ('pf14_v210.mov',                   s('960x540', .5) + tone(.5), ['-c:v', 'v210'] + pcm),
        ('pf15_ffv1_yuv420p12.mkv',         s(hd, 2) + tone(2),         ['-c:v', 'ffv1', '-pix_fmt', 'yuv420p12le'] + pcm),
    ]
    for name, i, o in jobs:
        ff_try(*i, *o, p(name))
    import numpy as np                        # ベイヤー（FFmpeg は書けないので、RGB の絵から RGGB のマスを抜き出す）
    raw = p('_bayer.raw')
    with open(raw, 'wb') as f:
        for a in pattern(10, 'rgb24', None, 1920, 1080):
            b = np.empty(a.shape[:2], np.uint8)
            b[0::2, 0::2], b[0::2, 1::2], b[1::2, 0::2], b[1::2, 1::2] = a[0::2, 0::2, 0], a[0::2, 1::2, 1], a[1::2, 0::2, 1], a[1::2, 1::2, 2]
            f.write(b.tobytes())
    ff('-f', 'rawvideo', '-pix_fmt', 'bayer_rggb8', '-s', '1920x1080', '-r', 10, '-i', raw, '-c:v', 'rawvideo', p('pf16_raw_bayer_rggb8.nut'))
    os.remove(raw)


def video_nvdec(d, _):
    """1 本の動画（NVDEC）。4:4:4・4:2:2・H.264 の 10bit は GPU の世代で NVDEC か CPU（README.md）"""
    base = ['-f', 'lavfi', '-i', 'testsrc2=s=3840x2160:r=60:d=5', '-f', 'lavfi', '-i', 'sine=f=440:d=5']
    aac = ['-c:a', 'aac', '-shortest']
    for name, o in (('h264_4k60_8bit.mp4',      ['-c:v', 'h264_nvenc', '-pix_fmt', 'yuv420p']),
                    ('hevc_4k60_8bit.mp4',      ['-c:v', 'hevc_nvenc', '-pix_fmt', 'yuv420p']),
                    ('hevc_4k60_10bit.mp4',     ['-c:v', 'hevc_nvenc', '-pix_fmt', 'p010le', '-profile:v', 'main10']),
                    ('av1_4k60_10bit.mp4',      ['-c:v', 'av1_nvenc', '-pix_fmt', 'p010le']),
                    ('hevc_4k60_yuv444.mp4',    ['-c:v', 'hevc_nvenc', '-pix_fmt', 'yuv444p', '-profile:v', 'rext'])):
        ff_try(*base, *o, '-b:v', '40M', *aac, os.path.join(d, name), what='この GPU・FFmpeg ')
    # RTX 40 までの NVENC は 4:2:2 を作れないので CPU で作る
    x265 = ['-c:v', 'libx265', '-x265-params', 'log-level=error', '-preset', 'ultrafast']
    x264 = ['-c:v', 'libx264', '-preset', 'ultrafast']
    for name, o in (('hevc_4k60_yuv444_10bit.mp4', x265 + ['-pix_fmt', 'yuv444p10le']),
                    ('hevc_4k60_yuv422_10bit.mp4', x265 + ['-pix_fmt', 'yuv422p10le']),
                    ('h264_4k60_yuv422_10bit.mp4', x264 + ['-pix_fmt', 'yuv422p10le']),
                    ('h264_4k60_10bit.mp4',        x264 + ['-pix_fmt', 'yuv420p10le'])):
        ff_try(*base, *o, '-b:v', '40M', *aac, os.path.join(d, name))


def video_tiles(d, _):
    """タイル分割（映像を何本も入れた 1 ファイル）。全体のテストパターンを切り分ける。縦横の継ぎ目に段差が出ないこと"""
    def one(name, w, h, cols, rows, pix, prof, sec):
        tw, th = w // cols, h // rows
        n = cols * rows
        g = f'[0:v]split={n}' + ''.join(f'[s{i}]' for i in range(n)) + ';' + ';'.join(
            f'[s{i}]crop={tw}:{th}:{i % cols * tw}:{i // cols * th}[t{i}]' for i in range(n))
        maps = [x for i in range(n) for x in ('-map', f'[t{i}]')]
        ff('-f', 'lavfi', '-i', f'testsrc2=s={w}x{h}:r=24:d={sec}', '-filter_complex', g, *maps, '-c:v', 'hevc_nvenc', '-pix_fmt', pix,
           '-profile:v', prof, '-preset', 'p1', '-g', 24, '-b:v', '60M', os.path.join(d, name))
    one('tiles_2x1_7680x4320_8bit.mp4',    7680, 4320, 2, 1, 'yuv420p', 'main', 4)
    one('tiles_2x2_15360x8640_8bit.mp4',   15360, 8640, 2, 2, 'yuv420p', 'main', 4)
    one('tiles_2x2_15360x8640_10bit.mp4',  15360, 8640, 2, 2, 'p010le', 'main10', 4)
    one('tiles_2x2_16384x12288_8bit.mp4',  16384, 12288, 2, 2, 'yuv420p', 'main', 4)


def video_broken(d, _):
    """終端だけ・全部が壊れた動画（tools/broken_tail/README.md）"""
    tool = os.path.join(HERE, '..', 'broken_tail', 'make_broken_tail.py')
    p = lambda n: os.path.join(d, n)
    tone = ['-f', 'lavfi', '-i', 'sine=frequency=1000:sample_rate=48000:duration=10']
    x264 = ['-c:v', 'libx264', '-preset', 'ultrafast', '-pix_fmt', 'yuv420p', '-bf', 0, '-g', 100000, '-keyint_min', 100000,
            '-sc_threshold', 0, '-b:v', '8M', '-c:a', 'aac', '-b:a', '128k', '-movflags', '+faststart']
    x265 = ['-c:v', 'libx265', '-preset', 'ultrafast', '-pix_fmt', 'yuv420p', '-x265-params',
            'bframes=0:keyint=100000:min-keyint=100000:scenecut=0:log-level=error', '-b:v', '8M', '-tag:v', 'hvc1', '-movflags', '+faststart']
    ff('-f', 'lavfi', '-i', 'testsrc2=size=3840x2160:rate=60:duration=10', *tone, *x264, p('source_4k60_600f.mp4'))
    ff('-f', 'lavfi', '-i', 'testsrc2=size=7680x2160:rate=60:duration=10', *tone, '-filter_complex',
       '[0:v]split=2[a][b];[a]crop=3840:2160:0:0[l];[b]crop=3840:2160:3840:0[r]', '-map', '[l]', '-map', '[r]', '-map', '1:a', *x264,
       p('source_tiles2x1_600f.mp4'))
    ff('-f', 'lavfi', '-i', 'testsrc2=size=1920x1080:rate=60:duration=1', *x265, p('source_hevc_1080p60_60f.mp4'))
    for a, b, n in (('source_4k60_600f.mp4', 'broken_tail_4k60_600f.mp4', 10), ('source_tiles2x1_600f.mp4', 'broken_tail_tiles2x1_600f.mp4', 10),
                    ('source_hevc_1080p60_60f.mp4', 'broken_all_hevc_1080p60_60f.mp4', 60)):
        subprocess.run([sys.executable, tool, p(a), p(b), str(n)], check=True, stdout=subprocess.DEVNULL)


def video_broken_more(d, _):
    """壊れた動画の続き: B フレームあり・CPU の経路・HEVC 10bit・タイルごとに遅れや壊れ方が違うもの（tools/broken_tail/README.md）"""
    tool = os.path.join(HERE, '..', 'broken_tail', 'make_broken_tail.py')
    p = lambda n: os.path.join(d, n)
    tone = ['-f', 'lavfi', '-i', 'sine=frequency=1000:sample_rate=48000:duration=10']
    aac = ['-c:a', 'aac', '-b:a', '128k', '-movflags', '+faststart']
    pat = lambda size: ['-f', 'lavfi', '-i', f'testsrc2=size={size}:rate=60:duration=10']
    split = '[0:v]split=2[a][b];[a]crop=3840:2160:0:0[l];[b]crop=3840:2160:3840:0[r]'

    # B フレームの並びは b-adapt=0 で固定（残るコマの番号を README の表とそろえる）
    def x264(bf, pix='yuv420p', gop=100000, k=':v'):   # k = どの映像か（:v = 全部、:v:0 = 1 本目）
        par = f'b-adapt=0:bframes={bf}:keyint={gop}:min-keyint={gop}:scenecut=0'
        return [f'-c{k}', 'libx264', f'-preset{k}', 'superfast', f'-pix_fmt{k}', pix, f'-x264-params{k}', par, f'-b{k}', '8M']

    def x265(bf, pix):
        return ['-c:v', 'libx265', '-preset', 'ultrafast', '-pix_fmt', pix, '-x265-params',
                f'b-adapt=0:bframes={bf}:keyint=100000:min-keyint=100000:scenecut=0:log-level=error', '-b:v', '8M', '-tag:v', 'hvc1', '-movflags', '+faststart']

    def tiles(name, bl, br, gop=100000):
        ff(*pat('7680x2160'), *tone, '-filter_complex', split, '-map', '[l]', '-map', '[r]', '-map', '1:a',
           *x264(bl, gop=gop, k=':v:0'), *x264(br, gop=gop, k=':v:1'), *aac, p(name))

    def broken(name, make, n, *opt):         # 壊す前のものは残さない
        tmp = p('_src.mp4')
        make(tmp)
        subprocess.run([sys.executable, tool, tmp, p(name), str(n), *map(str, opt)], check=True, stdout=subprocess.DEVNULL)
        os.remove(tmp)

    one = lambda size, enc: lambda out: ff(*pat(size), *tone, *enc, *aac, out)
    broken('broken_all_hevc_4k60_600f.mp4', lambda out: ff(*pat('3840x2160'), *x265(0, 'yuv420p'), out), 600)
    broken('broken_tail_h264_10bit_1080p60_600f.mp4', one('1920x1080', x264(3, 'yuv420p10le')), 10)
    broken('broken_tail_h264_422_10bit_1080p60_600f.mp4', one('1920x1080', x264(3, 'yuv422p10le')), 10)
    broken('broken_tail_h264_bf_4k60_600f.mp4', one('3840x2160', x264(3)), 10)
    broken('broken_tail_hevc10_bf_4k60_600f.mp4', one('3840x2160', x265(4, 'yuv420p10le')), 10)
    broken('broken_tail_h264_bf_tiles2x1_600f.mp4', lambda out: tiles(out, 3, 2), 10)
    tiles('tiles2x1_mixed_delay_600f.mp4', 3, 0)
    broken('broken_mid_tile1_tiles2x1_600f.mp4', lambda out: tiles(out, 0, 0, 60), 5, '--start', 300, '--stream', 1)


def group_video():
    run('video', [
        Item('cpu_pixfmt',  200, 'CPU デコードの画素形式 16 種（ProRes・DNxHR・FFV1・4:2:2 / 4:4:4 など）', video_cpu, 1),
        Item('nvdec',       240, 'NVDEC の 1 本（H.264 / HEVC / AV1）と HEVC 4:4:4。NVENC が要る', video_nvdec, 1),
        Item('tiles',       500, 'タイル分割 2×1・2×2（8K / 16K）。NVENC が要る', video_tiles, 1),
        Item('broken_tail', 70,  '終端だけ・全部が壊れた動画', video_broken, 1),
        Item('broken_tail_more', 110, '壊れた動画の続き（B フレームあり・10bit・タイルごとに違うもの）8 本', video_broken_more, 1),
    ])


GROUPS = {'png': group_png, 'jpg': group_jpg, 'tiff': group_tiff, 'exr': group_exr, 'dpx': group_dpx,
          'seq16k': group_seq16k, 'big': group_big, 'misc': group_misc, 'video': group_video}
SIZED = ('png', 'jpg', 'tiff', 'exr', 'dpx', 'all')   # 幅と高さを渡せる組


def main():
    global ARGS
    for s in (sys.stdout, sys.stderr):
        if hasattr(s, 'reconfigure'):
            s.reconfigure(encoding='utf-8', errors='replace')
    ap = argparse.ArgumentParser(description='テストデータを作る')
    ap.add_argument('group', choices=[*GROUPS, 'all'])
    ap.add_argument('nums', nargs='*', type=int, metavar='数', help='幅 高さ 枚数 / 幅 高さ / 枚数（既定 7680 4320 24）')
    ap.add_argument('--frames', type=int, help='連番の枚数（数で渡すのと同じ）')
    ap.add_argument('--only', help='作る名前（, で区切る。--list で一覧）')
    ap.add_argument('--force', action='store_true', help='もうあるものも作り直す')
    ap.add_argument('--list', action='store_true', help='作らずに一覧と大きさの目安を出す')
    ARGS = ap.parse_intermixed_args()
    global W, H
    n = ARGS.nums
    if len(n) > 3:
        ap.error('数は 幅 高さ 枚数 の 3 つまで')
    if len(n) >= 2:
        W, H = n[:2]
        if min(W, H) < 64 or max(W, H) > 32768:
            ap.error('幅と高さは 64〜32768')
        if (W * 8 + 1024) * (H + 128) >= 2 ** 31:   # FFmpeg の上限（av_image_check_size2）
            ap.error(f'{W}x{H} は FFmpeg で作れない大きさです（約 2.6 億画素まで）。大きい 1 枚は make_big.bat')
        if ARGS.group not in SIZED:
            print(f'{ARGS.group} は大きさが決まっているので、幅と高さは使いません')
    count = n[2] if len(n) == 3 else n[0] if len(n) == 1 else ARGS.frames
    ARGS.frames_given = count is not None
    ARGS.frames = 24 if count is None else count
    if not 1 <= ARGS.frames <= 9999:
        ap.error('枚数は 1〜9999')
    for g in (GROUPS if ARGS.group == 'all' else [ARGS.group]):
        GROUPS[g]()
    if FAILED:
        print('作れなかったもの: ' + ', '.join(FAILED))
        return 1
    if not ARGS.list:
        print('終わり')
    return 0


if __name__ == '__main__':
    sys.exit(main())
