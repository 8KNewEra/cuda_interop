# アプリで保存した画像を、色見本の期待値と比べる
#   python check_shot.py <保存した画像.png> [...] [--name 動画の名前] [--tol 3]
#   どの動画のものかは画像の名前（screenshot_<動画の名前>_No.<番号>.png）で決める。違う名前なら --name で指定
#   値は 0〜255 の目盛り（16bit の画像も 8bit に直して比べる）
import argparse, json, os, sys
import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))


def check(path, name, tol):
    charts = sorted((f[:-5] for f in os.listdir(os.path.join(HERE, 'video')) if f.endswith('.json')), key=len, reverse=True)
    name = name or next((c for c in charts if c in os.path.basename(path)), None)
    if name not in charts:
        print(f'{path}: どの動画の画像か分かりません（--name で指定。{", ".join(sorted(charts))}）'); return False
    info = json.load(open(os.path.join(HERE, 'video', name + '.json'), encoding='utf-8'))
    Image.MAX_IMAGE_PIXELS = None
    im = np.asarray(Image.open(path).convert('RGB'), np.float64)
    print(f'\n{os.path.basename(path)}  ({name})')
    if im.shape[:2] != (info['height'], info['width']):
        print(f'  大きさが違います: {im.shape[1]}x{im.shape[0]}（期待 {info["width"]}x{info["height"]}）。回転・反転を戻して保存してください'); return False
    bad = 0
    print(f'  {"":14}{"期待 R   G   B":>18}{"実際 R   G   B":>20}   最大の差')
    for p in info['patches']:
        x, y, w, h = p['rect']
        got = im[y:y+h, x:x+w].reshape(-1, 3).mean(0)
        d = np.abs(got - p['sdr']).max()
        bad += d > tol
        f = lambda v: ' '.join(f'{c:6.1f}' for c in v)
        print(f'  {p["label"]:<14}{f(p["sdr"])}   {f(got)}   {d:5.1f} {"" if d <= tol else "  << NG"}')
    print(f'  → {"OK" if not bad else f"NG {bad} か所"}（許す差 {tol}）')
    return not bad


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('images', nargs='+'); ap.add_argument('--name'); ap.add_argument('--tol', type=float, default=3)
    a = ap.parse_args()
    sys.exit(0 if all([check(i, a.name, a.tol) for i in a.images]) else 1)
