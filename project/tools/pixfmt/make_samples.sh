#!/bin/sh
# CPU デコードの画素形式の確認用の素材を作る（docs/DECODE_CORE.md 4.1。tools/pixfmt/README.md）
#   中身は tools/test_data/make_data.py の video/cpu_pixfmt（Windows は make_pixfmt.bat）。ffmpeg と python3（numpy）が要る
exec python3 "$(dirname "$0")/../test_data/make_data.py" video --only cpu_pixfmt "$@"
