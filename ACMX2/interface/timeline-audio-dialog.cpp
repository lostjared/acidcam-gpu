#include "timeline-editor.hpp"
#include <QtWidgets>
#include <algorithm>

namespace acmxvk::timeline {
    bool edit_audio_tracks(QWidget *parent, Project &project, int frame, int selected) {
        QDialog dialog(parent);
        dialog.setWindowTitle("Audio tracks");
        dialog.resize(790, 500);
        auto *layout = new QVBoxLayout(&dialog);
        auto *mix = new QHBoxLayout;
        layout->addLayout(mix);
        auto *source_gain = new QSpinBox;
        source_gain->setRange(0, 200);
        source_gain->setSuffix(" %");
        source_gain->setValue(project.source_gain);
        mix->addWidget(new QLabel("A1 volume"));
        mix->addWidget(source_gain);
        mix->addStretch();
        mix->addWidget(new QLabel("Shader reactivity"));
        auto *driver = new QComboBox;
        driver->addItem("Off", "off");
        driver->addItem("Source audio from each video", "video");
        if (project.reactivity.external())
            driver->addItem("External audio file", "file");
        driver->addItem("A2", "a2");
        driver->addItem("A3", "a3");
        driver->setCurrentIndex(driver->findData(project.reactivity.source));
        mix->addWidget(driver);
        auto *body = new QHBoxLayout;
        layout->addLayout(body, 1);
        auto *left = new QVBoxLayout;
        body->addLayout(left, 1);
        auto *list = new QListWidget;
        list->setTextElideMode(Qt::ElideMiddle);
        left->addWidget(list, 1);
        auto *actions = new QHBoxLayout;
        left->addLayout(actions);
        auto *add = new QPushButton("+ Add audio...");
        auto *duplicate = new QPushButton("Duplicate");
        auto *remove = new QPushButton("Remove");
        for (auto *button : {add, duplicate, remove}) {
            button->setAutoDefault(false);
            actions->addWidget(button);
        }
        auto *box = new QGroupBox("Selected audio clip");
        body->addWidget(box);
        auto *form = new QFormLayout(box);
        auto *lane = new QComboBox;
        lane->addItems({"A2", "A3"});
        form->addRow("Track", lane);
        auto spin = [&](const QString &name, int max) {
            auto *value = new QSpinBox;
            value->setRange(0, max);
            value->setMinimumWidth(120);
            form->addRow(name, value);
            return value;
        };
        const int fps = project.fps;
        const int limit = 86400 * fps;
        auto *start = spin("Start frame", limit - 1);
        auto *at_cursor = new QPushButton("Set start to playhead");
        at_cursor->setAutoDefault(false);
        form->addRow("", at_cursor);
        auto *in = spin("Source in", limit - 1);
        auto *out = spin("Source out", limit);
        auto *gain = spin("Volume", 200);
        gain->setSuffix(" %");
        auto *fade_in = spin("Fade in (frames)", limit);
        auto *fade_out = spin("Fade out (frames)", limit);
        auto *mute = new QCheckBox("Mute in soundtrack");
        form->addRow("", mute);
        auto *duration = new QLabel;
        form->addRow("Duration", duration);
        auto *note = new QLabel(QString("Playhead %1   /   %2 fps. Source out is excluded. Audio beyond the video end is cropped on output. "
                                        "Use separate tracks to overlap sounds. Lower volumes if the mix clips. Muting keeps shader reactivity active.")
                                    .arg(timecode(frame, fps))
                                    .arg(fps));
        note->setWordWrap(true);
        layout->addWidget(note);
        auto *buttons = new QDialogButtonBox(QDialogButtonBox::Ok | QDialogButtonBox::Cancel);
        layout->addWidget(buttons);
        auto &clips = project.audio_clips;
        bool loading = false;
        auto label = [&](int i) {
            const auto &c = clips[i];
            auto *item = list->item(i);
            const QString duration = c.start >= project.frames() ? "Outside video" : c.frames() > 0 ? timecode(c.frames(), fps) : "Invalid trim";
            item->setText(QString("A%1   %2    %3    /    %4    /    %5").arg(c.lane).arg(timecode(c.start, fps), QFileInfo(c.path).fileName(), c.mute ? "Muted" : QString::number(c.gain) + "%", duration));
            item->setToolTip(c.path);
        };
        auto select = [&] {
            loading = true;
            const int i = list->currentRow();
            box->setEnabled(i >= 0);
            remove->setEnabled(i >= 0);
            duplicate->setEnabled(i >= 0);
            if (i >= 0) {
                const auto &c = clips[i];
                lane->setCurrentIndex(c.lane - 2);
                start->setValue(c.start);
                const int length = std::max(1, qRound(c.seconds * fps));
                in->setRange(0, length - 1);
                out->setRange(1, length);
                in->setValue(c.in);
                out->setValue(c.out);
                gain->setValue(c.gain);
                fade_in->setValue(c.fade_in);
                fade_out->setValue(c.fade_out);
                mute->setChecked(c.mute);
                duration->setText(c.frames() > 0 ? timecode(c.frames(), fps) : "Invalid trim");
            }
            loading = false;
        };
        auto update = [&] {
            const int i = list->currentRow();
            if (loading || i < 0)
                return;
            auto &c = clips[i];
            c.lane = lane->currentIndex() + 2;
            c.start = start->value();
            c.in = in->value();
            c.out = out->value();
            c.gain = gain->value();
            c.fade_in = fade_in->value();
            c.fade_out = fade_out->value();
            c.mute = mute->isChecked();
            duration->setText(c.frames() > 0 ? timecode(c.frames(), fps) : "Invalid trim");
            label(i);
        };
        for (auto *spinbox : {start, in, out, gain, fade_in, fade_out})
            QObject::connect(spinbox, qOverload<int>(&QSpinBox::valueChanged), &dialog, update);
        QObject::connect(lane, qOverload<int>(&QComboBox::currentIndexChanged), &dialog, update);
        QObject::connect(mute, &QCheckBox::toggled, &dialog, update);
        QObject::connect(at_cursor, &QPushButton::clicked, &dialog, [&] { start->setValue(frame); });
        QObject::connect(list, &QListWidget::currentRowChanged, &dialog, select);
        auto rebuild = [&](int row) {
            const QSignalBlocker block(list);
            list->clear();
            for (int i = 0; i < clips.size(); ++i) {
                list->addItem(QString());
                label(i);
            }
            list->setCurrentRow(std::min(row, int(clips.size()) - 1));
            select();
        };
        rebuild(std::max(0, selected));
        QObject::connect(add, &QPushButton::clicked, &dialog, [&] {
            const auto file = QFileDialog::getOpenFileName(&dialog, "Add audio clip", {}, "Audio or video (*.wav *.flac *.mp3 *.ogg *.opus *.m4a *.aac *.aif *.aiff *.wma *.mp4 *.mkv *.mov);;All files (*)");
            if (file.isEmpty())
                return;
            AudioClip c;
            c.path = file;
            const auto issue = check_audio_file(file, &c.seconds);
            if (!issue.isEmpty()) {
                QMessageBox::warning(&dialog, "Audio clip", issue);
                return;
            }
            c.start = frame;
            c.out = std::min(limit - frame, std::max(1, qRound(c.seconds * fps)));
            for (const auto &other : clips)
                if (other.lane == 2 && other.overlaps(frame, c.end()))
                    c.lane = 3;
            clips.append(c);
            rebuild(int(clips.size()) - 1);
        });
        QObject::connect(duplicate, &QPushButton::clicked, &dialog, [&] {
            AudioClip c = clips[list->currentRow()];
            c.start = std::min(c.end(), limit - c.frames());
            clips.append(c);
            rebuild(int(clips.size()) - 1);
        });
        QObject::connect(remove, &QPushButton::clicked, &dialog, [&] {
            const int index = list->currentRow();
            clips.removeAt(index);
            rebuild(index);
        });
        QObject::connect(buttons, &QDialogButtonBox::rejected, &dialog, &QDialog::reject);
        QObject::connect(buttons, &QDialogButtonBox::accepted, &dialog, [&] {
            project.source_gain = source_gain->value();
            project.reactivity.source = driver->currentData().toString();
            const auto error = project.validate_audio();
            if (!error.isEmpty())
                QMessageBox::warning(&dialog, "Audio tracks", error);
            else
                dialog.accept();
        });
        return dialog.exec() == QDialog::Accepted;
    }
} // namespace acmxvk::timeline
