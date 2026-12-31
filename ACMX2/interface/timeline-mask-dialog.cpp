#include "timeline-editor.hpp"
#include <QtWidgets>
#include <algorithm>

namespace acmxvk::timeline {
    namespace {
        class MaskCanvas : public QWidget {
          public:
            RegionMask mask;
            QImage source;
            bool show_matte = false;
            bool use_alpha = false;
            std::function<void()> changed;

            explicit MaskCanvas(QSize size) {
                setFixedSize(size);
                setObjectName("maskCanvas");
                setMouseTracking(true);
                setCursor(Qt::CrossCursor);
            }

          private:
            QPoint origin, anchor;
            RegionMask before;
            bool moving = false;

            QRectF bounds() const {
                return {mask.x * width() / 1000., mask.y * height() / 1000., mask.width * width() / 1000., mask.height * height() / 1000.};
            }

            QPoint position(QPoint p) const {
                return {qBound(0, qRound(p.x() * 1000. / width()), 1000), qBound(0, qRound(p.y() * 1000. / height()), 1000)};
            }

            int corner(QPoint p) const {
                if (mask.active()) {
                    const auto box = bounds();
                    for (int i = 0; i < 4; ++i) {
                        const QPointF handle(i & 1 ? box.right() : box.left(), i & 2 ? box.bottom() : box.top());
                        if (QLineF(handle, p).length() <= 10)
                            return i;
                    }
                }
                return -1;
            }

            void paintEvent(QPaintEvent *) override {
                const auto matte = mask.matte(size());
                QImage image(size(), QImage::Format_RGB32);
                for (int y = 0; y < height(); ++y) {
                    auto *line = reinterpret_cast<QRgb *>(image.scanLine(y));
                    for (int x = 0; x < width(); ++x) {
                        const auto pixel = source.isNull() ? qRgb(63, 78, 98) : source.pixel(x, y);
                        int a = matte.isEmpty() ? 255 : static_cast<unsigned char>(matte.at(y * width() + x));
                        if (use_alpha)
                            a = a * qAlpha(pixel) / 255;
                        if (show_matte) {
                            line[x] = qRgb(a, a, a);
                        } else {
                            const int bg = ((x / 12 + y / 12) % 2) ? 36 : 50;
                            const auto mix = [&](int c) { return (c * a + bg * (255 - a)) / 255; };
                            line[x] = qRgb(mix(qRed(pixel)), mix(qGreen(pixel)), mix(qBlue(pixel)));
                        }
                    }
                }
                QPainter painter(this);
                painter.drawImage(0, 0, image);
                if (!mask.active())
                    return;
                painter.setRenderHint(QPainter::Antialiasing);
                const QRectF box = bounds();
                painter.setPen(QPen(QColor("#60e8ff"), 1.5));
                if (mask.shape == "ellipse") {
                    painter.drawEllipse(box);
                    painter.setPen(QPen(QColor("#60e8ff"), 1, Qt::DashLine));
                }
                painter.drawRect(box);
                painter.setPen(QColor("#172734"));
                painter.setBrush(QColor("#60e8ff"));
                for (auto p : {box.topLeft(), box.topRight(), box.bottomLeft(), box.bottomRight()})
                    painter.drawRect(QRectF(p.x() - 4, p.y() - 4, 8, 8));
            }

            void mousePressEvent(QMouseEvent *event) override {
                if (event->button() != Qt::LeftButton)
                    return;
                before = mask;
                origin = anchor = position(event->pos());
                const int handle = corner(event->pos());
                moving = handle < 0 && mask.active() && bounds().contains(event->pos());
                if (handle >= 0)
                    anchor = QPoint(mask.x + (handle & 1 ? 0 : mask.width), mask.y + (handle & 2 ? 0 : mask.height));
            }

            void mouseMoveEvent(QMouseEvent *event) override {
                if (!(event->buttons() & Qt::LeftButton)) {
                    const int handle = corner(event->pos());
                    if (handle >= 0)
                        setCursor(handle == 0 || handle == 3 ? Qt::SizeFDiagCursor : Qt::SizeBDiagCursor);
                    else
                        setCursor(mask.active() && bounds().contains(event->pos()) ? Qt::SizeAllCursor : Qt::CrossCursor);
                    return;
                }
                const auto p = position(event->pos());
                if (moving) {
                    mask.x = qBound(0, before.x + p.x() - origin.x(), 1000 - before.width);
                    mask.y = qBound(0, before.y + p.y() - origin.y(), 1000 - before.height);
                } else {
                    if (p.x() == anchor.x() || p.y() == anchor.y())
                        return;
                    if (!mask.active())
                        mask.shape = "rectangle";
                    mask.x = std::min(p.x(), anchor.x());
                    mask.y = std::min(p.y(), anchor.y());
                    mask.width = std::abs(p.x() - anchor.x());
                    mask.height = std::abs(p.y() - anchor.y());
                }
                changed();
            }
        };
    }

    bool edit_mask(QWidget *parent, const Project &project, const Tools &tools, int frame, RegionMask &target, VideoClip *overlay) {
        if (project.clips.isEmpty() && !overlay)
            return false;
        QDialog dialog(parent);
        dialog.setWindowTitle(overlay ? "Video mask and transparency" : "Effect mask");
        auto *root = new QVBoxLayout(&dialog);
        auto *toolbar = new QHBoxLayout;
        root->addLayout(toolbar);
        auto *shape = new QComboBox;
        shape->addItem("No mask", QString());
        shape->addItem("Rectangle", "rectangle");
        shape->addItem("Ellipse", "ellipse");
        toolbar->addWidget(shape);
        auto *invert = new QCheckBox("Invert");
        toolbar->addWidget(invert);
        auto *alpha = new QCheckBox("Use source alpha");
        alpha->setVisible(overlay != nullptr);
        alpha->setChecked(overlay && overlay->source_alpha);
        alpha->setToolTip("Use the video's transparency as well as the selected shape. Sources without alpha are opaque.");
        toolbar->addWidget(alpha);
        toolbar->addStretch();
        auto *matte = new QCheckBox("Show matte");
        matte->setToolTip("White applies the effect or shows the overlay. Black preserves the picture below.");
        toolbar->addWidget(matte);
        auto *reset = new QPushButton("Reset");
        toolbar->addWidget(reset);
        const auto fit = project.size.scaled(QSize(700, 380), Qt::KeepAspectRatio);
        const QSize size(std::max(2, fit.width() & ~1), std::max(2, fit.height() & ~1));
        auto *canvas = new MaskCanvas(size);
        canvas->mask = target;
        canvas->use_alpha = alpha->isChecked();
        root->addWidget(canvas, 1, Qt::AlignCenter);
        auto *fields = new QHBoxLayout;
        root->addLayout(fields);
        const auto field = [&](const QString &name) {
            auto *column = new QVBoxLayout;
            fields->addLayout(column);
            column->addWidget(new QLabel(name));
            auto *spin = new QDoubleSpinBox;
            spin->setDecimals(1);
            spin->setSuffix("%");
            spin->setRange(0, 100);
            spin->setKeyboardTracking(false);
            column->addWidget(spin);
            return spin;
        };
        auto *left = field("Left");
        auto *top = field("Top");
        auto *width = field("Width");
        auto *height = field("Height");
        auto *feather = field("Feather");
        feather->setDecimals(0);
        feather->setToolTip("Soften the edge inwards as a percentage of the smaller radius.");
        auto *hint = new QLabel("Drag to draw, drag inside to move, or drag a corner to resize. The checkerboard reveals the picture below.");
        hint->setWordWrap(true);
        root->addWidget(hint);
        auto *status = new QLabel("Reading source frame...");
        status->setWordWrap(true);
        root->addWidget(status);
        auto *buttons = new QDialogButtonBox(QDialogButtonBox::Ok | QDialogButtonBox::Cancel);
        root->addWidget(buttons);
        auto &mask = canvas->mask;
        const auto refresh = [&] {
            const QSignalBlocker b1(shape), b2(left), b3(top), b4(width), b5(height), b6(feather), b7(invert);
            shape->setCurrentIndex(shape->findData(mask.shape));
            invert->setChecked(mask.inverted);
            invert->setEnabled(mask.active());
            for (auto *spin : {left, top, width, height, feather})
                spin->setEnabled(mask.active());
            left->setMaximum((1000 - mask.width) / 10.);
            top->setMaximum((1000 - mask.height) / 10.);
            width->setRange(0.1, (1000 - mask.x) / 10.);
            height->setRange(0.1, (1000 - mask.y) / 10.);
            left->setValue(mask.x / 10.);
            top->setValue(mask.y / 10.);
            width->setValue(mask.width / 10.);
            height->setValue(mask.height / 10.);
            feather->setValue(mask.feather);
            canvas->update();
        };
        canvas->changed = refresh;
        QObject::connect(shape, qOverload<int>(&QComboBox::currentIndexChanged), &dialog, [&] {
            mask.shape = shape->currentData().toString();
            refresh();
        });
        for (auto *spin : {left, top, width, height, feather})
            QObject::connect(spin, qOverload<double>(&QDoubleSpinBox::valueChanged), &dialog, [&] {
                mask.x = qRound(left->value() * 10);
                mask.y = qRound(top->value() * 10);
                mask.width = qRound(width->value() * 10);
                mask.height = qRound(height->value() * 10);
                mask.feather = qRound(feather->value());
                refresh();
            });
        QObject::connect(invert, &QCheckBox::toggled, &dialog, [&](bool on) { mask.inverted = on; canvas->update(); });
        QObject::connect(matte, &QCheckBox::toggled, &dialog, [&](bool on) { canvas->show_matte = on; canvas->update(); });
        QObject::connect(alpha, &QCheckBox::toggled, &dialog, [&](bool on) { canvas->use_alpha = on; canvas->update(); });
        QObject::connect(reset, &QPushButton::clicked, &dialog, [&] {
            mask = {};
            alpha->setChecked(false);
            refresh();
        });
        QObject::connect(buttons, &QDialogButtonBox::accepted, &dialog, &QDialog::accept);
        QObject::connect(buttons, &QDialogButtonBox::rejected, &dialog, &QDialog::reject);
        refresh();

        // Preview the same fitted source as the render. The composite and
        // animated effects are available through the regular processed preview.
        int source = 0, sample = 0;
        if (overlay) {
            source = overlay->source;
            sample = overlay->source_frame(qBound(0, frame - overlay->start, std::max(0, overlay->frames() - 1)));
        } else {
            frame = qBound(0, frame, project.frames() - 1);
            const int index = project.at(frame);
            source = project.clips[index].source;
            sample = project.clips[index].source_frame(frame - project.start(index));
        }
        const int seek = std::max(0, sample / project.fps - 1);
        auto scale = project.processing.scale_filter(size);
        if (overlay && project.processing.fit == "fit")
            scale += ":color=black@0";
        const auto filter = QString("fps=%1:start_time=0,tpad=stop_mode=clone:stop=2,trim=start_frame=%2,format=rgba,%3,setsar=1,format=rgba")
                                .arg(project.fps).arg(sample - seek * project.fps).arg(scale);
        QProcess process;
        const auto failed = [&] { status->setText("Source frame unavailable. You can still draw or edit the mask."); };
        QObject::connect(&process, &QProcess::errorOccurred, &dialog, failed);
        QObject::connect(&process, qOverload<int, QProcess::ExitStatus>(&QProcess::finished), &dialog, [&] {
            const auto image = QImage::fromData(process.readAllStandardOutput(), "PNG");
            if (image.size() != size) {
                failed();
                return;
            }
            canvas->source = image.convertToFormat(QImage::Format_ARGB32);
            canvas->update();
            status->setText(overlay ? "Overlay source before blending. Use Apply & preview to see the composite."
                                    : "V1 source before effects and output flip. Use Preview effects to see the composite.");
        });
        process.start(tools.ffmpeg, {"-nostdin", "-v", "error", "-ss", QString::number(seek), "-i", project.media[source].path,
                                      "-map", "0:V:0", "-vf", filter, "-frames:v", "1", "-c:v", "png", "-f", "image2pipe", "-"});
        const auto accepted = dialog.exec() == QDialog::Accepted;
        process.disconnect(&dialog);
        if (process.state() != QProcess::NotRunning) {
            process.kill();
            process.waitForFinished();
        }
        if (!accepted)
            return false;
        const bool changed = target.json() != mask.json() || (overlay && overlay->source_alpha != canvas->use_alpha);
        target = mask.active() ? mask : RegionMask{};
        if (overlay)
            overlay->source_alpha = canvas->use_alpha;
        return changed;
    }
} // namespace acmxvk::timeline
