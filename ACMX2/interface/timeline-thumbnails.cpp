#include "timeline-editor.hpp"
#include <QtWidgets>

namespace acmxvk::timeline {
    bool browse_shaders(QWidget *parent, const Project &project, int frame, const Tools &tools, const QStringList &shaders,
                        const ToolLog &log, QStringList &chain) {
        const int index = project.at(frame);
        if (index < 0)
            return false;
        QTemporaryDir temp;
        if (shaders.isEmpty() || !temp.isValid()) {
            QMessageBox::warning(parent, "Shader thumbnails", shaders.isEmpty() ? "Choose a compiled shader library first." : temp.errorString());
            return false;
        }
        const auto &clip = project.clips[index];
        const int source_frame = clip.source_frame(frame - project.start(index));
        QDialog dialog(parent);
        dialog.setWindowTitle("Shader thumbnails  /  " + timecode(frame, project.fps));
        dialog.resize(792, 505);
        auto *layout = new QVBoxLayout(&dialog);
        auto *top = new QHBoxLayout;
        layout->addLayout(top);
        auto *search = new QLineEdit;
        search->setPlaceholderText("Filter shader names...");
        search->setClearButtonEnabled(true);
        top->addWidget(search, 1);
        auto *previous = new QPushButton("Previous");
        auto *counter = new QLabel;
        auto *next = new QPushButton("Next");
        top->addWidget(previous);
        top->addWidget(counter);
        top->addWidget(next);
        auto *grid = new QListWidget;
        grid->setViewMode(QListView::IconMode);
        grid->setMovement(QListView::Static);
        grid->setResizeMode(QListView::Adjust);
        grid->setIconSize(QSize(232, 130));
        grid->setGridSize(QSize(250, 164));
        grid->setWordWrap(false);
        grid->setTextElideMode(Qt::ElideMiddle);
        grid->setStyleSheet("QListWidget::item {padding:2px;} QListWidget::item:selected {background:#235884; border:1px solid #74bbef;}");
        layout->addWidget(grid, 1);
        auto *status = new QLabel("Reading the source frame...");
        status->setTextFormat(Qt::PlainText);
        status->setWordWrap(true);
        layout->addWidget(status);
        auto *hint = new QLabel("Single passes on the V1 source frame. Use Preview effects to see animation, audio response and the full chain.");
        hint->setWordWrap(true);
        hint->setStyleSheet("color:#afc2d9;");
        layout->addWidget(hint);
        auto *buttons = new QHBoxLayout;
        layout->addLayout(buttons);
        buttons->addStretch();
        auto *replace = new QPushButton("Replace chain A");
        auto *append = new QPushButton("Add pass");
        auto *cancel = new QPushButton("Cancel");
        for (auto *b : {replace, append, cancel}) {
            b->setAutoDefault(false);
            buttons->addWidget(b);
        }
        previous->setAutoDefault(false);
        next->setAutoDefault(false);
        append->setStyleSheet("QPushButton:enabled {background:#245681; border-color:#5d92c9;}");
        constexpr int page_size = 6;
        int page = 0, serial = 0;
        bool prepared = false, failed = false;
        QString active, folder;
        QStringList matches;
        QCache<QString, QPixmap> cache(96);
        QHash<QString, QString> errors;
        QProcess process;
        process.setWorkingDirectory(temp.path());
        process.setProcessChannelMode(QProcess::MergedChannels);
        const auto start = [&](const QString &program, const QStringList &args) {
            if (log)
                log(tool_command(program, args));
            process.start(program, args);
        };
        const auto selected = [&] {
            auto *item = grid->currentItem();
            const bool valid = item && !item->icon().isNull();
            append->setEnabled(valid);
            replace->setEnabled(valid);
        };
        const auto advance = [&] {
            if (!prepared || process.state() != QProcess::NotRunning)
                return;
            int unavailable = 0;
            for (int i = 0; i < grid->count(); ++i) {
                auto *item = grid->item(i);
                const auto name = item->text();
                if (!item->icon().isNull())
                    continue;
                if (const auto *pix = cache.object(name)) {
                    item->setIcon(*pix);
                    grid->doItemsLayout();
                    if (!grid->currentItem())
                        grid->setCurrentItem(item);
                    selected();
                } else if (errors.contains(name)) {
                    ++unavailable;
                    item->setToolTip(errors.value(name));
                    item->setForeground(QColor("#ff996e"));
                } else {
                    active = name;
                    folder = QString("pass-%1").arg(++serial);
                    status->setText("Rendering  /  " + name);
                    Clip pass;
                    pass.shaders << name;
                    pass.history = clip.history;
                    QStringList args{"--headless", "--no-drop", "--mute-output", "--disable-counter", "--fps", QString::number(project.fps),
                                     "-i", "source.mkv", "--png", folder};
                    start(tools.acmxvk, args + effect_arguments(pass, project.library, tools.assets, project.processing));
                    return;
                }
            }
            status->setText(unavailable ? QString("%1 unavailable. See the render log for details.").arg(unavailable)
                                       : grid->count() ? "Select a shader or double-click to add it." : "No matching shaders.");
        };
        const auto refresh = [&] {
            grid->clear();
            const int first = page * page_size;
            const int end = qMin(first + page_size, int(matches.size()));
            for (int i = first; i < end; ++i) {
                auto *item = new QListWidgetItem(matches[i], grid);
                item->setSizeHint(QSize(246, 160));
                item->setToolTip(matches[i]);
            }
            previous->setEnabled(first > 0);
            next->setEnabled(end < matches.size());
            counter->setText(QString("%1-%2 of %3").arg(end ? first + 1 : 0).arg(end).arg(matches.size()));
            selected();
            advance();
        };
        const auto done = [&](bool success) {
            const auto output = QString::fromLocal8Bit(process.readAll()).right(4096);
            if (log && !success)
                log(output.isEmpty() ? process.errorString() : output);
            if (!prepared) {
                if (!success) {
                    failed = true;
                    status->setText("Cannot read the source frame. Check FFmpeg and the render log.");
                    return;
                }
                prepared = true;
            } else {
                const auto path = temp.filePath(folder + "/frame-00000000.png");
                QPixmap pix;
                if (success && pix.load(path)) {
                    cache.insert(active, new QPixmap(pix));
                    QFile::remove(path);
                } else {
                    const auto reason = success ? QString("No readable frame was produced.") : (output.isEmpty() ? process.errorString() : output);
                    if (success && log)
                        log(active + ": " + reason);
                    errors.insert(active, active + "\n" + reason);
                }
            }
            QTimer::singleShot(0, &dialog, advance);
        };
        QObject::connect(&process, qOverload<int, QProcess::ExitStatus>(&QProcess::finished), &dialog,
                         [&](int code, QProcess::ExitStatus reason) { done(code == 0 && reason == QProcess::NormalExit); });
        QObject::connect(&process, &QProcess::errorOccurred, &dialog, [&](QProcess::ProcessError e) {
            if (e == QProcess::FailedToStart && !failed)
                done(false);
        });
        QObject::connect(search, &QLineEdit::textChanged, &dialog, [&](const QString &text) {
            matches = shaders.filter(text.trimmed(), Qt::CaseInsensitive);
            page = 0;
            refresh();
        });
        QObject::connect(previous, &QPushButton::clicked, &dialog, [&] { --page; refresh(); });
        QObject::connect(next, &QPushButton::clicked, &dialog, [&] { ++page; refresh(); });
        QObject::connect(grid, &QListWidget::currentRowChanged, &dialog, selected);
        QObject::connect(grid, &QListWidget::itemDoubleClicked, append, &QPushButton::click);
        QObject::connect(cancel, &QPushButton::clicked, &dialog, &QDialog::reject);
        for (auto *b : {replace, append})
            QObject::connect(b, &QPushButton::clicked, &dialog, [&, b] {
                chain = b == append ? clip.shaders : QStringList{};
                chain << grid->currentItem()->text();
                dialog.accept();
            });
        matches = shaders;
        refresh();
        const int seek = qMax(0, source_frame / project.fps - 1);
        const auto size = project.size.scaled(QSize(256, 144), Qt::KeepAspectRatio);
        const QSize target(qMax(16, size.width() & ~1), qMax(16, size.height() & ~1));
        const auto filter = QString("fps=%1:start_time=0,tpad=stop_mode=clone:stop=2,trim=start_frame=%2,setpts=PTS-STARTPTS,%3,setsar=1,format=yuv420p")
                                .arg(project.fps).arg(source_frame - seek * project.fps).arg(project.processing.scale_filter(target));
        start(tools.ffmpeg, QStringList{"-nostdin", "-v", "error"} + project.media[clip.source].video_input(seek, project.fps) +
                            QStringList{"-map", "0:V:0", "-vf", filter, "-frames:v", "1", "-c:v", "ffv1", "source.mkv"});
        const int result = dialog.exec();
        process.disconnect(&dialog);
        if (process.state() != QProcess::NotRunning) {
            process.kill();
            process.waitForFinished();
        }
        return result == QDialog::Accepted && chain != clip.shaders;
    }
} // namespace acmxvk::timeline
