#include "timeline-editor.hpp"
#include <QtWidgets>

namespace acmxvk::timeline {
    namespace {
        QString query(const QString &ffmpeg, const QStringList &arguments, const ToolLog &log) {
            QProcess process;
            process.setProcessChannelMode(QProcess::MergedChannels);
            const auto args = QStringList{"-hide_banner"} + arguments;
            if (log)
                log(tool_command(ffmpeg, args));
            process.start(ffmpeg, args);
            const bool finished = process.waitForFinished(4000);
            const auto result = QString::fromLocal8Bit(process.readAll());
            if (log) {
                if (!result.isEmpty())
                    log(result.trimmed());
                if (!finished)
                    log(process.errorString());
            }
            return finished && process.exitCode() == 0 ? result : QString();
        }

        QString dimensions(QSize size) { return QString("%1x%2").arg(size.width()).arg(size.height()); }

        QStringList resolutions() {
            QStringList result;
            for (const QString &wh : QStringList{"320x240", "400x300", "512x384", "640x360", "640x480", "720x480", "800x600", "960x540", "960x720", "1024x768", "1080x1080", "1152x864", "1280x720", "1280x960", "1280x1024", "1366x768", "1440x900", "1600x900", "1600x1200", "1440x1080", "1920x1080", "1920x1200", "2048x1536", "2560x1440", "2560x1600", "2560x1920", "3440x1440", "3840x1600", "3840x2160", "7680x4320"}) {
                result << wh;
                if (wh != "1080x1080")
                    result << wh.section('x', 1) + "x" + wh.section('x', 0, 0);
            }
            return result;
        }

        QFormLayout *page(QTabWidget *tabs, const QString &name) {
            auto *panel = new QWidget;
            panel->setObjectName("propertiesPage");
            auto *form = new QFormLayout(panel);
            form->setContentsMargins(18, 18, 18, 18);
            form->setVerticalSpacing(9);
            form->setHorizontalSpacing(18);
            form->setFieldGrowthPolicy(QFormLayout::AllNonFixedFieldsGrow);
            tabs->addTab(panel, name);
            return form;
        }

        QLabel *note(const QString &text) {
            auto *label = new QLabel(text);
            label->setWordWrap(true);
            label->setStyleSheet("color:#b6c6d9; padding:3px 0;");
            return label;
        }

        QSpinBox *number(QFormLayout *form, const QString &name, int minimum, int maximum, int value) {
            auto *box = new QSpinBox;
            box->setRange(minimum, maximum);
            box->setValue(value);
            form->addRow(name, box);
            return box;
        }

        QComboBox *choices(QFormLayout *form, const QString &name, const QStringList &items, const QString &selected) {
            auto *box = new QComboBox;
            box->addItems(items);
            box->setCurrentText(selected);
            form->addRow(name, box);
            return box;
        }

        void repopulate(QComboBox *box, const QStringList &items, const QString &preferred) {
            QSignalBlocker block(box);
            box->clear();
            box->addItems(items);
            if (items.contains(preferred))
                box->setCurrentText(preferred);
        }

        QStringList presets(const QString &name) {
            if (name.endsWith("_nvenc"))
                return {"p1", "p2", "p3", "p4", "p5", "p6", "p7"};
            if (name == "libsvtav1")
                return {"0", "1", "2", "3", "4", "5", "6", "7", "8", "9", "10", "11", "12", "13"};
            if (name.endsWith("_qsv"))
                return {"veryfast", "faster", "fast", "medium", "slow", "slower", "veryslow"};
            if (name == "libx264" || name == "libx265")
                return {"ultrafast", "superfast", "veryfast", "faster", "fast", "medium", "slow", "slower", "veryslow"};
            return {};
        }

        QStringList tunes(const QString &name) {
            if (name.endsWith("_nvenc"))
                return {"hq", "uhq", "ll", "ull", "lossless"};
            if (name == "libx264")
                return {"film", "animation", "grain", "stillimage", "psnr", "ssim", "fastdecode", "zerolatency"};
            if (name == "libx265")
                return {"animation", "grain", "psnr", "ssim", "fastdecode", "zerolatency"};
            return {};
        }
    } // namespace

    bool edit_properties(QWidget *parent, Project &project, const QString &ffmpeg, const ToolLog &log) {
        QDialog dialog(parent);
        dialog.setWindowTitle("ACMXVK Timeline Properties");
        dialog.setMinimumWidth(585);
        dialog.setStyleSheet("QDialog, QWidget#propertiesPage {background:#1b212b; color:#edf3fa;}"
                             "QTabBar::tab {color:#b6c6d9; font-size:13px;} QTabBar::tab:selected {color:#fff;}"
                             "QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox, QAbstractItemView, QPushButton {font-size:13px;}"
                             "QTabWidget::pane {border:1px solid #374458;} QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox {background:#11161d; color:#edf3fa; padding:3px; min-height:22px; border:1px solid #405067;}"
                             "QComboBox:disabled, QSpinBox:disabled, QLineEdit:disabled, QDoubleSpinBox:disabled {color:#7b8797; border-color:#293341;}"
                             "QLabel, QCheckBox {color:#e3eaf5; font-size:13px;} QPushButton {min-width:65px;}");
        auto *layout = new QVBoxLayout(&dialog);
        auto *heading = new QLabel;
        heading->setStyleSheet("font-size:14px; font-weight:bold; padding:7px;");
        layout->addWidget(heading);
        auto *tabs = new QTabWidget;
        layout->addWidget(tabs);
        const Output &o = project.output;
        const Processing &p = project.processing;

        auto *picture = page(tabs, "Picture");
        auto *resolution = new QComboBox;
        resolution->setEditable(true);
        resolution->setInsertPolicy(QComboBox::NoInsert);
        resolution->addItems(resolutions());
        resolution->setCurrentText(dimensions(project.size));
        auto *match = new QPushButton("Match first clip");
        match->setEnabled(!project.clips.isEmpty());
        auto *dimensionsRow = new QHBoxLayout;
        dimensionsRow->addWidget(resolution, 1);
        dimensionsRow->addWidget(match);
        picture->addRow("Output resolution", dimensionsRow);
        picture->addRow(note("Choose a preset or type an even width and height from 16 to 8192 pixels."));
        auto *fps = choices(picture, "Frames per second", {}, {});
        for (int i = 1; i <= 60; ++i)
            if (48000 % i == 0)
                fps->addItem(QString::number(i));
        fps->setCurrentText(QString::number(project.fps));
        auto *fit = choices(picture, "Source scaling", {}, {});
        fit->addItem("Fit with black bars", "fit");
        fit->addItem("Fill and crop to center", "fill");
        fit->addItem("Stretch to frame", "stretch");
        fit->setCurrentIndex(fit->findData(p.fit));
        auto *rotation = choices(picture, "Source rotation", {"None", "90 degrees clockwise", "180 degrees", "90 degrees counterclockwise"}, {});
        rotation->setCurrentIndex(p.rotation / 90);
        QObject::connect(match, &QPushButton::clicked, &dialog, [&] {
            QSize s = project.media[project.clips.first().source].size;
            if (rotation->currentIndex() % 2)
                s.transpose();
            resolution->setCurrentText(dimensions(QSize(s.width() & ~1, s.height() & ~1)));
        });
        auto *flip = new QCheckBox("Flip final image vertically");
        flip->setChecked(p.flip);
        picture->addRow("", flip);
        auto *warning = new QCheckBox("Prepend a 4-second photosensitivity warning");
        warning->setChecked(o.warning);
        warning->setToolTip("Adds four silent seconds to the final video. Timeline cuts and effect previews stay unchanged.");
        picture->addRow("", warning);
        picture->addRow(note("Frame rate changes round existing cuts to the new frame grid. Timeline output is constant frame rate, with no dropped frames. Source rotation and scaling happen before the effects."));
        picture->addRow(note("The timeline processes SDR video. A higher bit-depth export format does not restore source HDR data."));

        auto *encoding = page(tabs, "Video encoding");
        auto *container = choices(encoding, "Container", {"mp4", "mkv", "mov", "webm"}, o.container);
        auto *encoder = choices(encoding, "Video encoder", {}, {});
        auto *availability = note({});
        encoding->addRow("", availability);
        auto *mode = choices(encoding, "Rate control", {}, {});
        auto *quality = number(encoding, "Quality (CRF / CQ)", 0, 51, o.quality);
        quality->setToolTip("Lower values give higher quality. NVENC uses CQ, where zero selects automatic quality.");
        auto *bitrate = new QLineEdit(o.bitrate);
        bitrate->setPlaceholderText("15M or 8000K");
        encoding->addRow("Target bitrate", bitrate);
        auto *preset = choices(encoding, "Preset", {}, {});
        auto *tune = choices(encoding, "Tune", {}, {});
        auto *pixel = choices(encoding, "Pixel format", {}, {});
        auto *keyInterval = number(encoding, "Keyframe interval", 0, 10000, o.key_interval);
        keyInterval->setSpecialValueText("Encoder default");
        keyInterval->setSuffix(" frames");
        auto *parameters = new QLineEdit(o.parameters);
        parameters->setPlaceholderText("-profile:v high -bf 2");
        encoding->addRow("Extra parameters", parameters);
        auto *help = new QPushButton("Show encoder options...");
        encoding->addRow("", help);

        auto *sound = page(tabs, "Audio");
        auto *audio = choices(sound, "Audio encoder", {}, {});
        auto *kbps = number(sound, "Audio bitrate", 32, 320, o.audio_kbps);
        kbps->setSuffix(" kb/s");
        sound->addRow(note("Export uses 48 kHz stereo. Muting clips or choosing none affects the soundtrack only."));
        const auto &reaction = project.reactivity;
        auto *source = choices(sound, "Audio reactivity", {}, {});
        source->addItem("Off", "off");
        source->addItem("Source audio from each video", "video");
        source->addItem("External audio file", "file");
        source->addItem("A2 independent audio track", "a2");
        source->addItem("A3 independent audio track", "a3");
        source->setCurrentIndex(source->findData(reaction.source));
        auto *file = new QLineEdit(reaction.file);
        file->setReadOnly(true);
        file->setPlaceholderText("Choose a file for shader reactivity");
        file->setToolTip(file->text());
        auto *browse = new QPushButton("Browse...");
        auto *fileRow = new QHBoxLayout;
        fileRow->addWidget(file, 1);
        fileRow->addWidget(browse);
        sound->addRow("Audio file", fileRow);
        QObject::connect(browse, &QPushButton::clicked, &dialog, [&] {
            const QString path = QFileDialog::getOpenFileName(&dialog, "Choose audio for shader reactivity", file->text(), "Audio files (*.wav *.flac *.mp3 *.ogg *.opus *.m4a *.aac *.aif *.aiff *.wma);;All files (*)");
            if (!path.isEmpty()) {
                file->setText(path);
                file->setToolTip(path);
            }
        });
        auto *loop = new QCheckBox("Loop the audio file");
        loop->setChecked(reaction.loop);
        sound->addRow("", loop);
        auto *soundtrack = new QCheckBox("Use this file as the export soundtrack");
        soundtrack->setChecked(reaction.soundtrack);
        sound->addRow("", soundtrack);
        auto *sensitivity = new QDoubleSpinBox;
        sensitivity->setRange(0.1, 5.0);
        sensitivity->setSingleStep(0.1);
        sensitivity->setValue(reaction.sensitivity);
        sound->addRow("Sensitivity", sensitivity);
        auto *warm = new QDoubleSpinBox;
        warm->setRange(0, 1000);
        warm->setSingleStep(0.1);
        warm->setSpecialValueText("No warmup");
        warm->setToolTip("Ramp up the response at each cut. A rate of 0.5 reaches full strength in two seconds.");
        warm->setValue(reaction.warm_rate);
        sound->addRow("Warmup rate", warm);
        auto *buffers = number(sound, "FFT history", 0, 64, reaction.buffers);
        buffers->setSpecialValueText("Automatic");
        auto *audioTime = new QCheckBox("Drive shader time with audio amplitude");
        audioTime->setChecked(reaction.audio_time);
        sound->addRow("", audioTime);
        sound->addRow(note("Add a shader such as audio_reactive. Use Audio tracks to arrange A2 and A3. Track reactivity follows trims, volume and fades even when muted. External files start at timeline zero."));
        const auto source_changed = [&] {
            const bool external = source->currentData() == "file";
            const bool enabled = source->currentData() != "off";
            file->setEnabled(external);
            browse->setEnabled(external);
            loop->setEnabled(external);
            soundtrack->setEnabled(external && audio->currentText() != "none");
            sensitivity->setEnabled(enabled);
            warm->setEnabled(enabled);
            buffers->setEnabled(enabled);
            audioTime->setEnabled(enabled);
        };
        QObject::connect(source, &QComboBox::currentTextChanged, &dialog, source_changed);

        auto *effects = page(tabs, "Effects && history");
        auto *history = choices(effects, "Texture history", {}, {});
        history->addItem("Follow each clip", "clip");
        history->addItem("Enable for all effects", "all");
        history->addItem("Only when required by a shader", "off");
        history->setCurrentIndex(history->findData(p.history));
        auto *layers = number(effects, "History size", 1, 64, p.layers);
        layers->setSuffix(" frames");
        auto *delay = number(effects, "Frames to skip between writes", 0, 1000000, p.delay);
        auto *array = new QCheckBox("Use sampler2DArray history");
        array->setToolTip("Select the --texture-cache-array flag. Current ACMXVK builds use array textures for both cache flags.");
        array->setChecked(p.array);
        effects->addRow("", array);
        effects->addRow(note("History starts fresh at every cut. A delay of zero stores each frame. Global overrides preserve the individual clip choices."));
        auto *speed = new QDoubleSpinBox;
        speed->setRange(-100, 100);
        speed->setSingleStep(0.1);
        speed->setValue(p.speed);
        effects->addRow("Shader time speed", speed);
        auto *device = number(effects, "CUDA device", -1, 255, p.cuda_device);
        device->setSpecialValueText("Automatic");
        auto *buffer = number(effects, "CUDA filter buffer", 4, 32, p.gpu_buffer);
        buffer->setSuffix(" frames");
        auto *mitigation = new QCheckBox("Apply photosensitivity mitigation to every clip");
        mitigation->setChecked(p.mitigation);
        effects->addRow("", mitigation);
        auto *strength = new QDoubleSpinBox;
        strength->setRange(0, 1);
        strength->setSingleStep(0.05);
        strength->setValue(p.strength);
        effects->addRow("Mitigation strength", strength);
        strength->setEnabled(p.mitigation);
        QObject::connect(mitigation, &QCheckBox::toggled, strength, &QWidget::setEnabled);
        const auto history_changed = [&] { array->setEnabled(history->currentData() != "off"); };
        QObject::connect(history, &QComboBox::currentTextChanged, &dialog, history_changed);
        history_changed();

        const QString report = query(ffmpeg, {"-encoders"}, log);
        QSet<QString> installed;
        for (const auto &line : report.split('\n')) {
            const auto fields = line.simplified().split(' ');
            if (fields.size() >= 2 && fields[0].size() == 6 && (fields[0].startsWith('V') || fields[0].startsWith('A')))
                installed.insert(fields[1]);
        }
        const auto summary = [&] {
            heading->setTextFormat(Qt::PlainText);
            heading->setText(QString("%1   /   %2 fps   /   %3   /   %4").arg(resolution->currentText(), fps->currentText(), container->currentText().toUpper(), encoder->currentText()));
        };
        const auto rate_changed = [&] {
            quality->setEnabled(mode->currentData() == "quality");
            bitrate->setEnabled(mode->currentData() == "bitrate");
        };
        const auto audio_changed = [&] {
            kbps->setEnabled(audio->currentText() == "aac" || audio->currentText().startsWith("lib"));
            source_changed();
        };
        const auto encoder_changed = [&] {
            const auto name = encoder->currentText();
            const bool original = name == o.encoder;
            const QString selected_rate = original ? o.rate : mode->currentData().toString();
            mode->clear();
            for (const auto &rate : rate_modes(name))
                mode->addItem(rate == "quality" ? "Quality (CRF / CQ)" : rate == "bitrate" ? "Target bitrate" : "Encoder default", rate);
            mode->setCurrentIndex(std::max(0, mode->findData(selected_rate)));
            mode->setEnabled(mode->count() > 1);
            const auto options = [](QComboBox *box, const QStringList &values, const QString &value) {
                box->clear();
                box->addItem("Encoder default", "");
                for (const auto &item : values)
                    box->addItem(item, item);
                box->setCurrentIndex(std::max(0, box->findData(value)));
                box->setEnabled(box->count() > 1);
            };
            options(preset, presets(name), original ? o.preset : QString());
            options(tune, tunes(name), original ? o.tune : QString());
            repopulate(pixel, pixel_formats(name), original ? o.pixel : QString());
            parameters->setText(original ? o.parameters : QString());
            availability->setText(name.isEmpty() ? "No supported video encoder for this container." : installed.isEmpty() ? "Could not query FFmpeg. Check FFmpeg path in the media bin." : !installed.contains(name) ? "Unavailable in the selected FFmpeg build." : name.contains('_') && name != "prores_ks" ? "Hardware encoder. A compatible device and driver are required." : "Software encoder.");
            rate_changed();
            summary();
        };
        const auto container_changed = [&] {
            const auto format = container->currentText();
            const auto previous = encoder->currentText();
            const auto populate = [&](QComboBox *box, QStringList names, const QString &saved) {
                const auto selected = box->count() ? box->currentText() : saved;
                if (!installed.isEmpty()) {
                    for (int i = names.size() - 1; i >= 0; --i)
                        if (names[i] != "none" && !installed.contains(names[i]) && names[i] != selected)
                            names.removeAt(i);
                }
                repopulate(box, names, selected);
            };
            populate(encoder, video_encoders(format), o.encoder);
            populate(audio, audio_encoders(format), o.audio);
            if (previous.isEmpty() || previous != encoder->currentText())
                encoder_changed();
            else
                summary();
            audio_changed();
        };
        container_changed();
        QObject::connect(resolution, &QComboBox::currentTextChanged, &dialog, summary);
        QObject::connect(fps, &QComboBox::currentTextChanged, &dialog, summary);
        QObject::connect(container, &QComboBox::currentTextChanged, &dialog, container_changed);
        QObject::connect(encoder, &QComboBox::currentTextChanged, &dialog, encoder_changed);
        QObject::connect(mode, &QComboBox::currentTextChanged, &dialog, rate_changed);
        QObject::connect(audio, &QComboBox::currentTextChanged, &dialog, audio_changed);
        QObject::connect(help, &QPushButton::clicked, &dialog, [&] {
            const auto details = query(ffmpeg, {"-h", "encoder=" + encoder->currentText()}, log);
            QDialog info(&dialog);
            info.setWindowTitle(encoder->currentText() + " encoder options");
            info.resize(780, 540);
            auto *box = new QVBoxLayout(&info);
            box->addWidget(note("Extra parameters accept option/value pairs from this list. Check support for the selected encoder below.\n\n" + encoder_parameters().join("  ")));
            auto *text = new QPlainTextEdit;
            text->setReadOnly(true);
            text->setPlainText(details.isEmpty() ? "FFmpeg could not report encoder options." : details);
            box->addWidget(text);
            info.exec();
        });

        auto *buttons = new QDialogButtonBox(QDialogButtonBox::Ok | QDialogButtonBox::Cancel);
        layout->addWidget(buttons);
        QObject::connect(buttons, &QDialogButtonBox::rejected, &dialog, &QDialog::reject);
        QObject::connect(buttons, &QDialogButtonBox::accepted, &dialog, [&] {
            const auto warn = [&](const QString &error) { QMessageBox::warning(&dialog, "Timeline Properties", error); };
            const auto match = QRegularExpression(R"(^(\d+)\s*[xX]\s*(\d+)$)").match(resolution->currentText().trimmed());
            const QSize size(match.captured(1).toInt(), match.captured(2).toInt());
            if (size.width() < 16 || size.height() < 16 || size.width() > 8192 || size.height() > 8192 || size.width() % 2 || size.height() % 2)
                return warn("Enter an even resolution between 16x16 and 8192x8192.");
            Project changed = project;
            if (!changed.change_fps(fps->currentText().toInt()))
                return warn("This frame rate would invalidate a clip, fade or track position.");
            changed.size = size;
            auto &out = changed.output;
            out.container = container->currentText();
            out.encoder = encoder->currentText();
            out.audio = audio->currentText();
            out.audio_kbps = kbps->value();
            out.rate = mode->currentData().toString();
            out.quality = quality->value();
            out.bitrate = bitrate->text().trimmed();
            out.preset = preset->currentData().toString();
            out.tune = tune->currentData().toString();
            out.pixel = pixel->currentText();
            out.parameters = parameters->text().simplified();
            out.key_interval = keyInterval->value();
            out.warning = warning->isChecked();
            auto &r = changed.reactivity;
            r.source = source->currentData().toString();
            r.file = file->text();
            r.sensitivity = sensitivity->value();
            r.warm_rate = warm->value();
            r.buffers = buffers->value();
            r.audio_time = audioTime->isChecked();
            r.loop = loop->isChecked();
            r.soundtrack = soundtrack->isChecked();
            auto audioError = r.validate();
            if (audioError.isEmpty() && r.external())
                audioError = check_audio_file(r.file);
            if (!audioError.isEmpty()) {
                tabs->setCurrentWidget(sound->parentWidget());
                return warn(audioError);
            }
            auto &fx = changed.processing;
            fx.fit = fit->currentData().toString();
            fx.rotation = rotation->currentIndex() * 90;
            fx.flip = flip->isChecked();
            fx.history = history->currentData().toString();
            fx.layers = layers->value();
            fx.delay = delay->value();
            fx.array = array->isChecked();
            fx.cuda_device = device->value();
            fx.gpu_buffer = buffer->value();
            fx.speed = speed->value();
            fx.mitigation = mitigation->isChecked();
            fx.strength = strength->value();
            for (const QString &error : {out.validate(), fx.validate()})
                if (!error.isEmpty())
                    return warn(error);
            project = changed;
            dialog.accept();
        });
        return dialog.exec() == QDialog::Accepted;
    }
} // namespace acmxvk::timeline
