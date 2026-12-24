# -*- coding: utf-8 -*-
# ==============================================================
# 終端だけ壊れた MP4 を作る（終端の見積もり方式の確認用。docs/DECODE_CORE.md 3.1）
#   映像の最後の N サンプルの中身を、同じ長さの「フィラー NAL」1 つに置き換える（映像のトラックが複数 = タイル分割なら全部）。
#   パケットの数・大きさ・pts・入れ物（moov）はそのままなので FFmpeg は壊れたと気づかず、デコーダはそのコマを出さない。
#   = 「入れ物は正常で中身だけ壊れた素材」。終端の見積もりが 1 秒を超える素材で使うと、スライダーの終端が実在するコマより後ろになる。
#
#   対象: H.264（avc1）/ HEVC（hvc1・hev1）の MP4・MOV。標準ライブラリだけで動く（Python 3.8 以降）
#   使い方: python make_broken_tail.py 入力.mp4 出力.mp4 [壊すコマ数（既定 10。全体と同じ数なら 1 コマもデコードできない素材）]
#                                       [--start サンプル番号（既定は最後の N。途中を壊すとき）] [--stream 映像の何本目か（0 から。既定は全部）]
#     例: 2 本目（右のタイル）のデコード順 300〜304 だけを壊す → python make_broken_tail.py in.mp4 out.mp4 5 --start 300 --stream 1
# ==============================================================
import shutil
import struct
import sys

CONTAINERS = {b"moov", b"trak", b"mdia", b"minf", b"stbl", b"edts", b"dinf"}


def boxes(data, start, end):
    """[start, end) の中の箱を (種類, 中身の先頭, 箱の終わり) で返す"""
    pos = start
    while pos + 8 <= end:
        size, kind = struct.unpack(">I4s", data[pos:pos + 8])
        head = 8
        if size == 1:
            size = struct.unpack(">Q", data[pos + 8:pos + 16])[0]
            head = 16
        elif size == 0:
            size = end - pos
        if size < head:
            raise ValueError("壊れた箱: %r @ %d" % (kind, pos))
        yield kind, pos + head, pos + size
        pos += size


def find(data, start, end, path):
    """path（箱の種類の並び）をたどって最初に見つかった箱の (中身の先頭, 終わり)"""
    for kind, body, stop in boxes(data, start, end):
        if kind == path[0]:
            if len(path) == 1:
                return body, stop
            got = find(data, body, stop, path[1:])
            if got:
                return got
    return None


def video_traks(data):
    moov = find(data, 0, len(data), [b"moov"])
    if not moov:
        raise ValueError("moov がありません")
    out = []
    for kind, body, stop in boxes(data, *moov):
        if kind != b"trak":
            continue
        hdlr = find(data, body, stop, [b"mdia", b"hdlr"])
        if hdlr and data[hdlr[0] + 8:hdlr[0] + 12] == b"vide":
            out.append((body, stop))
    if not out:
        raise ValueError("映像のトラックがありません")
    return out


def sample_table(data, trak):
    stbl = find(data, trak[0], trak[1], [b"mdia", b"minf", b"stbl"])
    s = stbl[0]
    e = stbl[1]

    # 符号化の種類と NAL の長さのバイト数（avcC / hvcC）
    stsd = find(data, s, e, [b"stsd"])
    entry = stsd[0] + 8                       # version/flags + entry_count
    codec = data[entry + 4:entry + 8]
    if codec in (b"avc1", b"avc3"):
        cfg = find(data, entry + 8 + 78, entry + struct.unpack(">I", data[entry:entry + 4])[0], [b"avcC"])
        nal_len = (data[cfg[0] + 4] & 3) + 1
        hevc = False
    elif codec in (b"hvc1", b"hev1"):
        cfg = find(data, entry + 8 + 78, entry + struct.unpack(">I", data[entry:entry + 4])[0], [b"hvcC"])
        nal_len = (data[cfg[0] + 21] & 3) + 1
        hevc = True
    else:
        raise ValueError("H.264 / HEVC ではありません: %r" % codec)

    # サンプルの大きさ
    stsz = find(data, s, e, [b"stsz"])
    fixed, count = struct.unpack(">II", data[stsz[0] + 4:stsz[0] + 12])
    sizes = [fixed] * count if fixed else list(struct.unpack(">%dI" % count, data[stsz[0] + 12:stsz[0] + 12 + 4 * count]))

    # チャンクの位置
    stco = find(data, s, e, [b"stco"])
    if stco:
        n = struct.unpack(">I", data[stco[0] + 4:stco[0] + 8])[0]
        chunks = list(struct.unpack(">%dI" % n, data[stco[0] + 8:stco[0] + 8 + 4 * n]))
    else:
        co64 = find(data, s, e, [b"co64"])
        n = struct.unpack(">I", data[co64[0] + 4:co64[0] + 8])[0]
        chunks = list(struct.unpack(">%dQ" % n, data[co64[0] + 8:co64[0] + 8 + 8 * n]))

    # サンプル → チャンク
    stsc = find(data, s, e, [b"stsc"])
    n = struct.unpack(">I", data[stsc[0] + 4:stsc[0] + 8])[0]
    runs = [struct.unpack(">III", data[stsc[0] + 8 + 12 * i:stsc[0] + 20 + 12 * i]) for i in range(n)]

    offsets = []
    sample = 0
    for ci, base in enumerate(chunks):
        chunk_no = ci + 1
        per = 0
        for first, spc, _ in runs:
            if first <= chunk_no:
                per = spc
        pos = base
        for _ in range(per):
            if sample >= count:
                break
            offsets.append(pos)
            pos += sizes[sample]
            sample += 1
    if len(offsets) != count:
        raise ValueError("サンプルの位置を全部たどれません（%d / %d）" % (len(offsets), count))
    return offsets, sizes, nal_len, hevc


def filler(size, nal_len, hevc):
    """size バイトちょうどの、フィラー NAL 1 つだけのサンプル"""
    body = size - nal_len
    if hevc:
        head = bytes([38 << 1, 0x01])          # FD_NUT（38）、layer 0、tid 1
    else:
        head = bytes([12])                     # filler data（12）、nal_ref_idc 0
    if body < len(head) + 1:
        raise ValueError("サンプルが小さすぎます（%d バイト）" % size)
    nal = head + b"\xff" * (body - len(head) - 1) + b"\x80"
    return body.to_bytes(nal_len, "big") + nal


def main():
    if len(sys.argv) < 3:
        print(__doc__ or "python make_broken_tail.py 入力.mp4 出力.mp4 [壊すコマ数]")
        sys.exit(1)
    args = sys.argv[1:]
    start = stream = None
    for opt in ("--start", "--stream"):
        if opt in args:
            k = args.index(opt)
            val = int(args[k + 1])
            del args[k:k + 2]
            if opt == "--start":
                start = val
            else:
                stream = val
    src, dst = args[0], args[1]
    n = int(args[2]) if len(args) > 2 else 10

    with open(src, "rb") as f:
        data = f.read()
    tables = [sample_table(data, t) for t in video_traks(data)]

    shutil.copyfile(src, dst)
    with open(dst, "r+b") as f:
        for ti, (offsets, sizes, nal_len, hevc) in enumerate(tables):
            if stream is not None and ti != stream:
                continue
            first = len(sizes) - n if start is None else start
            if first < 0 or first + n > len(sizes):
                raise ValueError("壊す範囲（%d から %d 個）が全体（%d）を超えています" % (first, n, len(sizes)))
            for i in range(first, first + n):
                f.seek(offsets[i])
                f.write(filler(sizes[i], nal_len, hevc))
            # サンプルの番号はデコード順。B フレームのある素材では、壊れるコマの表示の番号は飛び飛びになる
            #   （例: 600 コマの最後の 10 サンプル → 表示の番号で 589〜591・593〜599。592 は残る）
            print("%s: 映像 %d 本目（%d サンプル）のデコード順で %d〜%d の %d サンプルをフィラーにしました（%s）"
                  % (dst, ti + 1, len(sizes), first, first + n - 1, n, "HEVC" if hevc else "H.264"))


if __name__ == "__main__":
    main()
