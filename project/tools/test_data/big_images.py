# 32K までの大きな画像を書く（標準ライブラリだけ。make_data.py の big から使う）
#   FFmpeg は（幅 × 8 + 1024）×（高さ + 128）が 2^31 以上の画像を書けない・読めないので、形式ごとに自分で書く。
#   絵: 横のグラデーション ＋ 256 画素の格子。四隅は 左上=赤 右上=緑 左下=青 右下=黄。どの形式も同じ見た目になる
#   高さは 64 の倍数。同じ中身の行・かたまりは 1 回だけ作って使い回す
import os, struct, sys, zlib

KINDS = ['png8', 'png16', 'tif', 'tif1', 'tifraw', 'exr', 'dpx8', 'dpx10']
C = 512

def row(w, inv, part):                       # 1 行 (8bit RGB)
    out = bytearray()
    for x in range(0, w, 64):
        v = 40 + x * 150 // w
        on = ((x // 256) & 1) ^ inv
        out += bytes((v, v if on else v // 2, 200 - v if on else 60)) * min(64, w - x)
    if part:
        l, r = ((255, 0, 0), (0, 255, 0)) if part == 1 else ((0, 0, 255), (255, 255, 0))
        out[:C * 3] = bytes(l) * C
        out[-C * 3:] = bytes(r) * C
    return bytes(out)

class Image:
    def __init__(s, w, h):
        s.w, s.h, s.rows, s.cache = w, h, {}, {}
    def key(s, y): return (y // 256) & 1, 1 if y < C else 2 if y >= s.h - C else 0
    def rgb(s, y):
        k = s.key(y)
        if k not in s.rows: s.rows[k] = row(s.w, *k)
        return s.rows[k]
    def made(s, name, y, f):                 # 同じ中身の行・かたまりは 1 回だけ作る
        k = (name, s.key(y))
        if k not in s.cache: s.cache[k] = f(s.rgb(y))
        return s.cache[k]

def png16(im, f):
    def chunk(t, b): f.write(struct.pack('>I', len(b)) + t + b + struct.pack('>I', zlib.crc32(t + b)))
    f.write(b'\x89PNG\r\n\x1a\n')
    chunk(b'IHDR', struct.pack('>IIBBBBB', im.w, im.h, 16, 2, 0, 0, 0))
    def wide(r):
        o = bytearray(len(r) * 2); o[0::2] = r; o[1::2] = r
        return (b'\0' + bytes(o)) * 64
    c = zlib.compressobj(1)
    for y in range(0, im.h, 64):
        z = c.compress(im.made('png16', y, wide))
        if z: chunk(b'IDAT', z)
    chunk(b'IDAT', c.flush()); chunk(b'IEND', b'')

def tiff(im, f, mode):
    w, h = im.w, im.h
    rps = h if mode == 'tif1' else 64
    f.write(b'II*\0' + b'\0' * 4)
    offs, cnts = [], []
    if mode == 'tif1':
        c = zlib.compressobj(1); offs.append(f.tell())
        for y in range(0, h, 64): f.write(c.compress(im.made('raw64', y, lambda r: r * 64)))
        f.write(c.flush()); cnts.append(f.tell() - offs[0])
    else:
        for y in range(0, h, 64):
            b = im.made(mode, y, (lambda r: zlib.compress(r * 64, 1)) if mode == 'tif' else (lambda r: r * 64))
            offs.append(f.tell()); cnts.append(len(b)); f.write(b)
    if f.tell() & 1: f.write(b'\0')
    n = len(offs)
    po = f.tell(); f.write(struct.pack('<%dI' % n, *offs))
    pc = f.tell(); f.write(struct.pack('<%dI' % n, *cnts))
    pb = f.tell(); f.write(struct.pack('<4H', 8, 8, 8, 0))
    ifd = f.tell()
    if ifd >= 1 << 32: raise SystemExit('TIFF が 4GB を超えます')
    e = [(256, 4, 1, w), (257, 4, 1, h), (258, 3, 3, pb), (259, 3, 1, 1 if mode == 'tifraw' else 8), (262, 3, 1, 2),
         (273, 4, n, po if n > 1 else offs[0]), (277, 3, 1, 3), (278, 4, 1, rps), (279, 4, n, pc if n > 1 else cnts[0])]
    f.write(struct.pack('<H', len(e)) + b''.join(struct.pack('<HHII', *x) for x in e) + b'\0' * 4)
    f.seek(4); f.write(struct.pack('<I', ifd))

def exr(im, f):
    w, h = im.w, im.h
    lin = [struct.pack('<e', (v / 255 / 12.92) if v <= 10 else ((v / 255 + 0.055) / 1.055) ** 2.4) for v in range(256)]
    lo, hi = bytes(x[0] for x in lin), bytes(x[1] for x in lin)
    def attr(n, t, b): return n + b'\0' + t + b'\0' + struct.pack('<I', len(b)) + b
    box = struct.pack('<4i', 0, 0, w - 1, h - 1)
    f.write(struct.pack('<II', 20000630, 2)
            + attr(b'channels', b'chlist', b''.join(c + b'\0' + struct.pack('<iIii', 1, 0, 1, 1) for c in (b'B', b'G', b'R')) + b'\0')
            + attr(b'compression', b'compression', b'\x03') + attr(b'dataWindow', b'box2i', box) + attr(b'displayWindow', b'box2i', box)
            + attr(b'lineOrder', b'lineOrder', b'\0') + attr(b'pixelAspectRatio', b'float', struct.pack('<f', 1))
            + attr(b'screenWindowCenter', b'v2f', struct.pack('<2f', 0, 0)) + attr(b'screenWindowWidth', b'float', struct.pack('<f', 1)) + b'\0')
    n = (h + 15) // 16
    table = f.tell(); f.write(b'\0' * 8 * n)
    def pack(r):                             # 偶数バイト → 奇数バイトの順に並べて、前との差 + 128
        planes = [r[c::3] for c in (2, 1, 0)]
        d = b''.join(p.translate(lo) for p in planes) * 16 + b''.join(p.translate(hi) for p in planes) * 16
        o = bytearray(d)
        N = len(d)
        # バイトごとの引き算 (d[i] - d[i-1] + 128) を大きな整数 1 つでまとめて
        a = int.from_bytes(d[1:], 'little'); b = int.from_bytes(d[:-1], 'little')
        H = int.from_bytes(b'\x80' * (N - 1), 'little')
        t = ((a | H) - (b & ~H)) ^ ((a ^ ~b) & H)
        o[1:] = (t ^ H).to_bytes(N - 1, 'little')
        return zlib.compress(bytes(o), 1)
    offs = []
    for y in range(0, h, 16):
        z = im.made('exr', y, pack)
        offs.append(f.tell()); f.write(struct.pack('<iI', y, len(z)) + z)
    f.seek(table); f.write(struct.pack('<%dQ' % n, *offs))

def dpx(im, f, bits):
    w, h = im.w, im.h
    stride = w * 4 if bits == 10 else (w * 3 + 3) & ~3
    b = bytearray(2048)
    b[0:4] = b'SDPX'; b[8:12] = b'V1.0'
    struct.pack_into('>I', b, 4, 2048); struct.pack_into('>I', b, 16, (2048 + stride * h) & 0xffffffff)
    struct.pack_into('>HHII', b, 768, 0, 1, w, h)
    b[800], b[801], b[802], b[803] = 50, 2, 2, bits
    struct.pack_into('>HHIII', b, 804, 1 if bits == 10 else 0, 0, 2048, 0, 0)
    f.write(b)
    def pack(r):
        if bits == 8: return (r + b'\0' * (stride - len(r))) * 64
        out, last, word = [], None, b''
        for i in range(0, len(r), 3):
            p = r[i:i + 3]
            if p != last:
                R, G, B = (v << 2 | v >> 6 for v in p)
                last, word = p, struct.pack('>I', R << 22 | G << 12 | B << 2)
            out.append(word)
        return b''.join(out) * 64
    for y in range(0, h, 64): f.write(im.made('dpx%d' % bits, y, pack))


def _chunk(t, b): return struct.pack('>I', len(b)) + t + b + struct.pack('>I', zlib.crc32(t + b))

def png8(a):
    path, w, h, bits, k, n = a
    def px(r, g, b): return bytes((r, g, b)) if bits == 8 else bytes((r, r, g, g, b, b))
    bpp = 3 * bits // 8
    def row(inv):
        out = bytearray()
        for x in range(0, w, 64):
            on = ((x // 256) & 1) ^ inv
            v = 40 + x * 150 // w
            out += px(v, v if on else v // 2, 200 - v if on else 60) * min(64, w - x)
        x0 = k * (w - 128) // max(1, n - 1)
        out[x0 * bpp:(x0 + 128) * bpp] = px(255, 255, 255) * 128
        return out
    def corners(r, l, rr):
        r = bytearray(r); c = 512
        r[:c * bpp] = px(*l) * c; r[-c * bpp:] = px(*rr) * c
        return b'\0' + bytes(r)
    base = [row(0), row(1)]
    plain = [b'\0' + bytes(b) for b in base]
    top = [corners(b, (255, 0, 0), (0, 255, 0)) for b in base]
    bot = [corners(b, (0, 0, 255), (255, 255, 0)) for b in base]
    c = zlib.compressobj(1)
    with open(path, 'wb') as f:
        f.write(b'\x89PNG\r\n\x1a\n' + _chunk(b'IHDR', struct.pack('>IIBBBBB', w, h, bits, 2, 0, 0, 0)))
        for y0 in range(0, h, 256):
            s = (y0 // 256) & 1
            z = b''.join(c.compress((top if y < 512 else bot if y >= h - 512 else plain)[s]) for y in range(y0, min(h, y0 + 256)))
            if z: f.write(_chunk(b'IDAT', z))
        f.write(_chunk(b'IDAT', c.flush()) + _chunk(b'IEND', b''))
    return path


def write(path, w, h, kind):
    if kind == 'png8':
        png8((path, w, h, 8, 0, 1))
        return
    im = Image(w, h)
    with open(path, 'wb') as f:
        if kind == 'png16': png16(im, f)
        elif kind == 'exr': exr(im, f)
        elif kind[0] == 't': tiff(im, f, kind)
        else: dpx(im, f, int(kind[3:]))
