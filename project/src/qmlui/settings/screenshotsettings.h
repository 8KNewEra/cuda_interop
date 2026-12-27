#ifndef SCREENSHOTSETTINGS_H
#define SCREENSHOTSETTINGS_H

#include <QObject>
#include <QString>
#include <QVariantList>

// 画像保存設定
//   編集中の値はこのクラスが持ち、apply() で g_AppSettings へ反映する
//   cancel() / Esc は破棄（次に開くと g_AppSettings の値に戻る）
class ScreenshotSettings : public QObject
{
    Q_OBJECT
    Q_PROPERTY(QString folder          READ folder          NOTIFY changed)
    Q_PROPERTY(QString format          READ format          NOTIFY changed)
    Q_PROPERTY(QString tiffCompression READ tiffCompression NOTIFY changed)
    Q_PROPERTY(int     jpegQuality     READ jpegQuality     NOTIFY changed)
    Q_PROPERTY(QString jpegSubsampling READ jpegSubsampling NOTIFY changed)
    Q_PROPERTY(QString mode            READ mode            NOTIFY changed)
    Q_PROPERTY(QString depth           READ depth           NOTIFY changed)   // PNG / TIFF のビット深度 "16"（10bit）/ "8"
    Q_PROPERTY(QString dither          READ dither          NOTIFY changed)   // 8bit 化のディザ "on" / "off"

    Q_PROPERTY(QString vrRange         READ vrRange         NOTIFY changed)   // VR・立体の素材: "view" = 見えている画面 / "source" = 元の画像

    // 行の出し入れ
    Q_PROPERTY(bool showTiffCompression READ showTiffCompression NOTIFY changed)
    Q_PROPERTY(bool showJpeg            READ showJpeg            NOTIFY changed)
    Q_PROPERTY(bool showMode            READ showMode            NOTIFY changed)
    Q_PROPERTY(bool showDepth           READ showDepth           NOTIFY changed)
    Q_PROPERTY(bool showDither          READ showDither          NOTIFY changed)
    Q_PROPERTY(bool showVrRange         READ showVrRange         NOTIFY changed)

    // 選択肢 [{text, value}]（Select.qml にそのまま渡す）
    Q_PROPERTY(QVariantList formatOptions          READ formatOptions          CONSTANT)
    Q_PROPERTY(QVariantList tiffCompressionOptions READ tiffCompressionOptions CONSTANT)
    Q_PROPERTY(QVariantList jpegSubsamplingOptions READ jpegSubsamplingOptions CONSTANT)
    Q_PROPERTY(QVariantList modeOptions            READ modeOptions            CONSTANT)
    Q_PROPERTY(QVariantList depthOptions           READ depthOptions           NOTIFY changed)
    Q_PROPERTY(QVariantList ditherOptions          READ ditherOptions          CONSTANT)
    Q_PROPERTY(QVariantList vrRangeOptions         READ vrRangeOptions         CONSTANT)

public:
    explicit ScreenshotSettings(QObject* parent = nullptr);

    QString folder() const          { return folder_; }
    QString format() const          { return format_; }
    QString tiffCompression() const { return tiffCompression_; }
    int     jpegQuality() const     { return jpegQuality_; }
    QString jpegSubsampling() const { return jpegSubsampling_; }
    QString mode() const            { return mode_; }
    // 表示する値。8bit の動画のときは常に "8"（希望の値 depth_ は書き換えない）
    QString depth() const           { return srcHighBit_ ? depth_ : QString("8"); }
    QString dither() const          { return dither_; }
    // 素材を 10bit 経路（RGBA16）で処理しているか（open の前に PlayerController が渡す）
    void setSourceHighBit(bool on)  { srcHighBit_ = on; }
    // VR・立体の素材を映しているか（同上）
    void setSourceVr(bool on)       { srcVr_ = on; }
    QString vrRange() const         { return vrRange_; }
    bool showVrRange() const        { return srcVr_; }

    bool showTiffCompression() const { return format_ == "tiff"; }
    bool showJpeg() const            { return format_ == "jpg"; }
    bool showMode() const            { return format_ == "png" || (format_ == "tiff" && tiffCompression_ == "deflate"); }
    bool showDepth() const           { return format_ == "png" || format_ == "tiff"; }   // JPEG / BMP は常に 8bit
    // ディザは「10bit の動画を 8bit で保存する」ときだけ意味がある（JPEG / BMP、8bit を選んだ PNG / TIFF）
    bool showDither() const          { return srcHighBit_ && (!showDepth() || depth_ == "8"); }

    QVariantList formatOptions() const;
    QVariantList tiffCompressionOptions() const;
    QVariantList jpegSubsamplingOptions() const;
    QVariantList modeOptions() const;
    QVariantList depthOptions() const;
    QVariantList ditherOptions() const;
    QVariantList vrRangeOptions() const;

    // 開くたびに現在の設定から作り直す（前回キャンセルした編集は残さない）
    void open();

    Q_INVOKABLE void setValue(const QString& key, const QVariant& value);
    Q_INVOKABLE void setJpegQuality(int value);
    Q_INVOKABLE void pickFolder();        // フォルダー選択ダイアログ
    Q_INVOKABLE void apply();             // OK
    Q_INVOKABLE void cancel();            // キャンセル / Esc

signals:
    void changed();
    void opened();
    void closed();

private:
    QString folder_;
    QString format_;
    QString tiffCompression_;
    int     jpegQuality_ = 90;
    QString jpegSubsampling_;
    QString mode_;
    QString depth_;
    QString dither_;
    bool    srcHighBit_ = false;
    QString vrRange_;
    bool    srcVr_ = false;

    void loadFromGlobal();     // g_AppSettings → 編集中の値（知らない値は既定値へ）
    void commitToGlobal();     // 編集中の値 → g_AppSettings
};

#endif // SCREENSHOTSETTINGS_H
