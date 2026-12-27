# VR・立体の表示（docs/IMG_PROCESS_CORE.md 8.2）を確かめる動画を作る。要るもの: numpy, Pillow, ffmpeg（PATH）
#   python make_vr.py [出力フォルダ]（既定は隣の video）
#   絵は 6 面の箱の内側。正しく展開できていれば、どの面も真っすぐな正方形のマス目に見える（画角 90° で 1 面がちょうど縦いっぱい）
import os, struct, subprocess, sys
import numpy as np
from PIL import Image, ImageDraw, ImageFont

OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "video")
N = 1024
FACES = [("FRONT", (60, 90, 160)), ("RIGHT", (150, 80, 60)), ("BACK", (90, 90, 90)), ("LEFT", (60, 130, 80)), ("UP", (150, 140, 60)), ("DOWN", (110, 60, 130))]

def font(size):
    for f in ("arialbd.ttf", "DejaVuSans-Bold.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"):
        try: return ImageFont.truetype(f, size)
        except OSError: pass
    return ImageFont.load_default()

def face(name, color, eye):
    im = Image.new("RGB", (N, N), color)
    d = ImageDraw.Draw(im)
    for k in range(0, N + 1, N // 8): d.line([(k, 0), (k, N)], fill=(200, 200, 200), width=3); d.line([(0, k), (N, k)], fill=(200, 200, 200), width=3)
    d.rectangle([0, 0, N - 1, N - 1], outline=(255, 255, 255), width=10)
    r = N // 4
    d.ellipse([N // 2 - r, N // 2 - r, N // 2 + r, N // 2 + r], outline=(255, 255, 255), width=6)
    d.text((N // 2, N // 2 - 40), name, font=font(150), fill="white", anchor="mm")
    if eye: d.text((N // 2, N // 2 + 110), eye, font=font(110), fill=(255, 110, 110) if eye == "LEFT EYE" else (110, 200, 255), anchor="mm")
    return np.asarray(im)

# 向き（x 右・y 上・z 前）→ 箱の内側の色
def box(x, y, z, faces):
    ax, ay, az = abs(x), abs(y), abs(z)
    m = np.maximum(np.maximum(ax, ay), az)
    k = np.where(az >= m, np.where(z > 0, 0, 2), np.where(ax >= m, np.where(x > 0, 1, 3), np.where(y > 0, 4, 5)))
    u = np.choose(k, [x, -z, -x, z, x, x]) / m
    v = np.choose(k, [-y, -y, -y, -y, z, -z]) / m   # 上の面は手前（正面）が下、下の面は手前が上
    px = np.clip(((u + 1) * .5 * N).astype(int), 0, N - 1); py = np.clip(((v + 1) * .5 * N).astype(int), 0, N - 1)
    return faces[k, py, px]

# w × h の絵。rays(px, py) = 画素の位置 → 向きと、映像のある所（None = 全部）。1 画素を 3 × 3 で読んで平均する
def draw(w, h, rays, eye=""):
    faces = np.stack([face(n, c, eye) for n, c in FACES])
    out = np.zeros((h, w, 3), np.float32)
    S = 3
    for a in range(S):
        for b in range(S):
            x, y, z, ok = rays(*np.meshgrid(np.arange(w) + (a + .5) / S, np.arange(h) + (b + .5) / S))
            c = box(x, y, z, faces)
            out += c if ok is None else c * ok[..., None]
    return np.rint(out / (S * S)).astype(np.uint8)

# 正距円筒（half = 正面の 180° だけ）
def equirect(w, h, half=False, eye=""):
    def rays(px, py):
        lon, lat = (px / w - .5) * (np.pi if half else 2 * np.pi), (.5 - py / h) * np.pi
        return np.sin(lon) * np.cos(lat), np.sin(lat), np.cos(lon) * np.cos(lat), None
    return draw(w, h, rays, eye)

# 魚眼（中心からの距離が角度に比例。円の直径 = fov 度）
def fisheye(n, fov, eye=""):
    def rays(px, py):
        x, y = px / n * 2 - 1, 1 - py / n * 2
        r = np.maximum(np.hypot(x, y), 1e-9)
        a = r * np.radians(fov) / 2
        return x / r * np.sin(a), y / r * np.sin(a), np.cos(a), r <= 1
    return draw(n, n, rays, eye)

# 面の中の位置（-1..1。右・下が正）→ 向き。0 右・1 左・2 上・3 下・4 前・5 後
def cube_ray(k, s, t):
    o = np.ones_like(s)
    return (np.choose(k, [o, -o, s, s, s, -s]), np.choose(k, [-t, -t, o, -o, -t, -t]), np.choose(k, [-s, s, t, -t, o, -o]))

# キューブマップ 3×2（右 左 上 / 下 前 後）。google = 上下の面が 180° 回った、ファイルに記載するときの並び
def cubemap(n, google=False):
    def rays(px, py):
        k = (px // n + 3 * (py // n)).astype(int)
        s, t = px % n / n * 2 - 1, py % n / n * 2 - 1
        f = np.where(google & ((k == 2) | (k == 3)), -1, 1)
        return *cube_ray(k, s * f, t * f), None
    return draw(3 * n, 2 * n, rays)

# YouTube の EAC（左 前 右 / 下 後 上。下の段は横倒し。面の中は角度に比例。まわり 2 画素は余白）
def eac(w, h):
    def rays(px, py):
        p = np.clip((px - 2) / (w - 4) * 3, 0, 3 - 1e-6); row = (py >= h / 2).astype(int)
        q = np.clip((py - row * h / 2 - 2) / (h / 2 - 4), 0, 1 - 1e-6)
        col = p.astype(int)
        s, t = np.tan((p - col - .5) * np.pi / 2), np.tan((q - .5) * np.pi / 2)
        k = np.choose(col + 3 * row, [1, 4, 0, 3, 5, 2])
        s, t = np.where(row == 0, s, np.where(col == 1, t, -t)), np.where(row == 0, t, np.where(col == 1, -s, s))
        return *cube_ray(k, s, t), None
    return draw(w, h, rays)

def flat(w, h, eye):   # 普通の 3D 映画の片目（円がつぶれなければ縦横比が合っている）
    im = Image.new("RGB", (w, h), (40, 50, 70)); d = ImageDraw.Draw(im)
    for k in range(0, w + 1, h // 9): d.line([(k, 0), (k, h)], fill=(120, 120, 120))
    for k in range(0, h + 1, h // 9): d.line([(0, k), (w, k)], fill=(120, 120, 120))
    r = h // 3; d.ellipse([w // 2 - r, h // 2 - r, w // 2 + r, h // 2 + r], outline="white", width=5)
    d.text((w // 2, h // 2), eye, font=font(h // 9), fill="white", anchor="mm")
    return np.asarray(im)

def save(name, img):
    path = os.path.join(OUT, name)
    h, w = img.shape[:2]
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-framerate", "1", "-i", "-",
                    "-vf", "loop=loop=4:size=1,fps=24,scale=out_color_matrix=bt709:out_range=tv,format=yuv420p", "-c:v", "libx265", "-crf", "16", "-preset", "ultrafast",
                    "-x265-params", "log-level=error:colorprim=bt709:transfer=bt709:colormatrix=bt709", "-tag:v", "hvc1", path], input=np.ascontiguousarray(img).tobytes(), check=True)
    print(name, f"{w}x{h}")
    return path

# MP4 の映像の記述（hvc1）に st3d / sv3d（Google の Spherical Video V2）を足す
def tag(path, stereo, bounds=(0, 0, 0, 0), cube=False):
    b = bytearray(open(path, "rb").read())
    box = lambda t, p: struct.pack(">I", 8 + len(p)) + t + p
    full = lambda t, p: box(t, b"\0\0\0\0" + p)
    new = full(b"st3d", bytes([stereo])) + box(b"sv3d", full(b"svhd", b"make_vr\0") + box(b"proj", full(b"prhd", struct.pack(">iii", 0, 0, 0))
          + (full(b"cbmp", struct.pack(">II", 0, 0)) if cube else full(b"equi", struct.pack(">IIII", *(int(v * 0xFFFFFFFF) for v in bounds))))))
    pos, end, chain = 0, len(b), [b"moov", b"trak", b"mdia", b"minf", b"stbl", b"stsd", b"hvc1"]
    sizes = []
    for want in chain:
        while True:
            assert pos < end, want
            n, t = struct.unpack(">I4s", b[pos:pos + 8])
            if t == want: break
            pos += n if n != 1 else struct.unpack(">Q", b[pos + 8:pos + 16])[0]
        sizes.append(pos); end = pos + n
        pos += 16 if want == b"stsd" else 8
    b[end:end] = new
    for s in sizes: b[s:s + 4] = struct.pack(">I", struct.unpack(">I", b[s:s + 4])[0] + len(new))
    if sizes[0] < b.find(b"mdat"):   # moov が前にある: 後ろへずれた分、データの位置（stco）を直す
        i = b.find(b"stco", sizes[0])
        while 0 < i < sizes[0] + struct.unpack(">I", b[sizes[0]:sizes[0] + 4])[0]:
            for k in range(struct.unpack(">I", b[i + 8:i + 12])[0]):
                j = i + 12 + 4 * k
                b[j:j + 4] = struct.pack(">I", struct.unpack(">I", b[j:j + 4])[0] + len(new))
            i = b.find(b"stco", i + 4)
    open(path, "wb").write(b)

if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    mono = equirect(3840, 1920)
    save("room_360.mp4", mono)
    save("chart_a.mp4", mono)                                   # 目印なし（手で 360° を選ぶ）
    l, r = equirect(3840, 1920, eye="LEFT EYE"), equirect(3840, 1920, eye="RIGHT EYE")
    save("room_360_TB.mp4", np.concatenate([l, r], 0))
    l, r = equirect(2048, 2048, True, "LEFT EYE"), equirect(2048, 2048, True, "RIGHT EYE")
    save("room_180_LR.mp4", np.concatenate([l, r], 1))
    tag(save("chart_b_tagged180.mp4", np.concatenate([l, r], 1)), 2, (0, 0, .25, .25))   # 記載だけで 180° 左右と分かる
    save("room_FISHEYE190_LR.mp4", np.concatenate([fisheye(2048, 190, "LEFT EYE"), fisheye(2048, 190, "RIGHT EYE")], 1))
    save("room_cubemap.mp4", cubemap(1024))
    tag(save("chart_c_tagged_cube.mp4", cubemap(1024, True)), 0, cube=True)   # 記載だけでキューブマップと分かる
    save("room_360_eac.mp4", eac(3840, 2160))
    l, r = flat(1920, 1080, "LEFT EYE"), flat(1920, 1080, "RIGHT EYE")
    save("movie_HSBS.mp4", np.concatenate([l[:, ::2], r[:, ::2]], 1))
    save("movie_3D_TB.mp4", np.concatenate([l, r], 0))
