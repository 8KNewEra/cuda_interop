#ifndef IMAGE_FILES_H
#define IMAGE_FILES_H
// ==============================================================
// 画像ファイルを調べる部品
//   ImageSequence  : 連番を見つける・1 枚の画像・フォルダの画像の一覧（Qt だけに依存）
//   readImageHeader: ヘッダだけを読んで大きさと画素の種類を調べる（gpuimg）
// ==============================================================
#include <QString>
#include <QStringList>
#include <optional>
#include <vector>

// ==============================================================
// 連番画像（a_0001.png, a_0002.png …）を見つける（docs/DECODE_CORE.md 4.6）
//   番号の付いた画像を 1 枚選ぶと、同じフォルダの「同じ前後の名前・番号だけ違う」画像を集めて連番にする。
//   番号は拡張子の直前の数字（a_0001.png・shot.0001.exr）。0 埋めなら同じ桁数のものだけ。
//   抜けた番号のコマは手前にある画像で埋める（コマ番号と画像の番号がずれない）。
// ==============================================================
struct ImageSequence
{
    QString dir;                   // フォルダ（末尾の / なし）
    QString prefix, suffix;        // 番号の前・後（suffix は拡張子を含む）
    int     digits = 0;            // 選んだファイルの番号の桁数（表示用）
    std::vector<int>     numbers;  // ある画像の番号（昇順）
    std::vector<QString> names;    // numbers と同じ順のファイル名
    std::optional<QString> layer;  // 出す EXR のレイヤー（無ければ代表のもの。どの画像も同じ名前のレイヤーを読む）

    bool valid() const { return numbers.size() >= 2; }
    bool still() const { return numbers.size() == 1; }     // 1 枚の画像（連番と同じ道で開く。single() で作る）
    int  first() const { return numbers.empty() ? 0 : numbers.front(); }
    int  last()  const { return numbers.empty() ? -1 : numbers.back(); }
    int  frames()  const { return last() - first() + 1; }               // コマ数（抜けも数える）
    int  missing() const { return frames() - int(numbers.size()); }     // 抜けた番号の数
    // 番号がまばらすぎて連番とは思えない（撮影の時刻が名前に付いた写真 IMG_20261223_120301.jpg など）。
    //   自動では 1 枚で開く（操作パネルで連番にもできる）。1000 コマを超えて、画像のあるコマが 5% 未満
    bool sparse() const { return frames() > 1000 && qint64(numbers.size()) * 20 < frames(); }
    QString firstPath() const { return path(0); }
    // コマ frame（0 起点）の画像。抜けていれば手前にある画像
    QString pathForFrame(int frame) const;
    // コマ frame の番号と、実際に出す画像の番号（抜けていれば手前の番号。抜けていなければ同じ）
    int numberForFrame(int frame) const { return first() + frame; }
    int shownNumber(int frame) const;
    // 番号を名前と同じ桁で（0 埋めの連番なら 0 埋め）
    QString formatNumber(int n) const;
    // 表示名（a_####.png）
    QString displayName() const;
    // 抜けた番号の先頭いくつか（ログ・動画情報用。"5-6, 40"）
    QString missingSummary(int maxRuns = 4) const;

    // 連番として開ける画像の拡張子か
    static bool isImageFile(const QString& path);
    // path を含む連番を探す（2 枚以上なければ valid() == false）
    static ImageSequence detect(const QString& path);
    // path の画像 1 枚だけ（valid() == false・still() == true・1 コマ）
    static ImageSequence single(const QString& path);

    // 同じ並びかを比べるための名前（フォルダ・番号の前後。大文字小文字は区別しない）
    QString key() const;
    // 画像 path が出るコマ（この並びに無ければ -1）
    int frameOf(const QString& path) const;
    // このアプリが保存した画像の名前か（screenshot_…_No.120.png、2 枚目からは …_No.120_2.png）。番号で終わるが連番ではない
    static bool isScreenshotName(const QString& path);
    // フォルダの中の画像のファイル名を、数字の大きさを見た名前順で（図2 → 図10）
    static QStringList imagesIn(const QString& dir);
    static void sortByName(QStringList& names);

private:
    QString path(int i) const { return dir + '/' + names[size_t(i)]; }
};

// ==============================================================
// 画像のヘッダだけを読んで、大きさと画素の種類を調べる（docs/DECODE_CORE.md 4.6）
//   avformat_find_stream_info は画素形式を知るために 1 枚を丸ごと CPU でデコードする（8K の 16bit PNG で約 1.4 秒）。
//   開くたびに GUI スレッド（probeSource）とデコードスレッドで 2 回していて、画像を移るたびに画面が固まっていた（2026-12-23）。
//   gpuimg で読めそうな形式（PNG・JPEG・TIFF・EXR・DPX）だけ。それ以外と動く PNG は false（FFmpeg で調べる）
// ==============================================================
// EXR のレイヤー 1 つ（gpuimg_list_layers）。色のほかに、深度・法線・UV・マスクなども並ぶ
struct ImageLayer
{
    enum class Kind { Color, Vector, Uv, Single };   // gpuimg_layer_kind と同じ並び
    QString name;               // gpuimg に渡す名前（"ViewLayer.Combined"。名前の無い色は ""）
    QString channels;           // "RGBA"・"XYZ"・"Z" など
    Kind    kind = Kind::Color;
    bool    usable = false;     // GPU で読めて、画面に出せる
    bool    isDefault = false;
    int     width = 0, height = 0;           // 画像（表示の範囲）
    int     x = 0, y = 0, dataW = 0, dataH = 0;   // その中でデータのある範囲（ほかは黒・透明）
    bool full() const { return x == 0 && y == 0 && dataW == width && dataH == height; }
};
// ファイルの中身 data のレイヤー（EXR でなければ空）
std::vector<ImageLayer> imageLayers(const void* data, size_t size);
// 名前のものを、無ければ代表のものを選ぶ（exact なら代表に替えない）。使えるものが無ければ -1
int pickLayer(const std::vector<ImageLayer>& layers, const std::optional<QString>& name, bool exact = false);

struct ImageHeader
{
    enum class Kind { Png, Jpeg, Tiff, Exr, Dpx };
    Kind    kind = Kind::Png;
    int     width = 0, height = 0;
    QString pixel;          // 動画情報に出す画素の概要（"16bit RGB"・"8bit 4:2:0" など）
    std::vector<ImageLayer> layers;   // EXR だけ
    int     layer = -1;               // 出すレイヤー（layers の添字）
};

// 画像に書かれた向き（JPEG・PNG の EXIF、TIFF の Orientation。1〜8、書いていなければ 1）
int imageOrientation(const QString& path);

// layer: 出したい EXR のレイヤー（無ければ代表のもの）
bool readImageHeader(const QString& path, ImageHeader& out, const std::optional<QString>& layer = std::nullopt);

#endif // IMAGE_FILES_H
