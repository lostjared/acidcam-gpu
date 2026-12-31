#include "timeline-editor.hpp"
#include <QtWidgets>
#include <algorithm>

namespace acmxvk::timeline {
    QString timeline_media_filter() {
        return "Videos and images (*.mp4 *.mov *.mkv *.avi *.webm *.m4v *.mts *.mxf *.png *.jpg *.jpeg *.bmp *.webp *.tif *.tiff);;"
               "Images (*.png *.jpg *.jpeg *.bmp *.webp *.tif *.tiff);;All files (*)";
    }

    bool edit_duration(QWidget *parent, const QString &title, int &duration, int fps, int minimum, int maximum, bool *insert) {
        if (maximum < minimum) {
            QMessageBox::warning(parent, title, "There is no room for another frame within the 24-hour timeline.");
            return false;
        }
        QDialog dialog(parent);
        dialog.setWindowTitle(title);
        dialog.setMinimumWidth(360);
        auto *form = new QFormLayout(&dialog);
        auto *seconds = new QDoubleSpinBox;
        seconds->setDecimals(3);
        seconds->setRange(double(minimum) / fps, double(maximum) / fps);
        seconds->setKeyboardTracking(false);
        auto *frames = new QSpinBox;
        frames->setRange(minimum, maximum);
        frames->setValue(duration);
        frames->setKeyboardTracking(false);
        auto *clock = new QLabel;
        form->addRow("Seconds", seconds);
        form->addRow("Frames", frames);
        form->addRow("Duration", clock);
        QCheckBox *before = nullptr;
        if (insert) {
            before = new QCheckBox("Insert before the playhead");
            before->setChecked(*insert);
            form->addRow(before);
        }
        auto *buttons = new QDialogButtonBox(QDialogButtonBox::Ok | QDialogButtonBox::Cancel);
        form->addRow(buttons);
        const auto update = [&] {
            const QSignalBlocker block(seconds);
            seconds->setValue(double(frames->value()) / fps);
            clock->setText(timecode(frames->value(), fps) + QString("   /   %1 fps").arg(fps));
        };
        QObject::connect(seconds, qOverload<double>(&QDoubleSpinBox::valueChanged), &dialog, [&](double value) {
            frames->setValue(qRound(value * fps));
            update();
        });
        QObject::connect(frames, qOverload<int>(&QSpinBox::valueChanged), &dialog, update);
        QObject::connect(buttons, &QDialogButtonBox::accepted, &dialog, &QDialog::accept);
        QObject::connect(buttons, &QDialogButtonBox::rejected, &dialog, &QDialog::reject);
        update();
        seconds->selectAll();
        if (dialog.exec() != QDialog::Accepted)
            return false;
        duration = frames->value();
        if (insert)
            *insert = before->isChecked();
        return true;
    }

    bool edit_speed(QWidget *parent, ClipTiming &timing, int in, int out, int fps, int minimum, int maximum, bool sequence) {
        QDialog dialog(parent);
        dialog.setWindowTitle("Playback speed and direction");
        dialog.setMinimumWidth(420);
        auto *form = new QFormLayout(&dialog);
        auto *speed = new QSpinBox;
        speed->setRange(25, 400);
        speed->setSuffix("%");
        speed->setValue(timing.percent);
        auto *row = new QHBoxLayout;
        row->addWidget(speed, 1);
        for (int rate : {25, 50, 100, 200, 400}) {
            auto *button = new QPushButton(QString::number(rate) + "%");
            button->setAutoDefault(false);
            row->addWidget(button);
            QObject::connect(button, &QPushButton::clicked, speed, [speed, rate] { speed->setValue(rate); });
        }
        form->addRow("Speed", row);
        auto *reverse = new QCheckBox("Reverse playback");
        reverse->setChecked(timing.reverse);
        form->addRow("", reverse);
        auto *duration = new QLabel;
        form->addRow("Duration", duration);
        auto *hint = new QLabel(sequence ? "Linked audio follows the video and changes pitch. Effect keys scale to the new duration. Other tracks and markers stay on project time."
                                         : "Only this video layer changes. Its start stays fixed.");
        hint->setWordWrap(true);
        form->addRow(hint);
        auto *buttons = new QDialogButtonBox(QDialogButtonBox::Ok | QDialogButtonBox::Cancel);
        form->addRow(buttons);
        const auto update = [&] {
            auto next = timing;
            next.percent = speed->value();
            const int count = next.frames(in, out);
            const bool valid = count >= minimum && count <= maximum;
            buttons->button(QDialogButtonBox::Ok)->setEnabled(valid);
            if (count < minimum)
                duration->setText("Too short for the transitions. Reduce the speed.");
            else if (count > maximum)
                duration->setText("This would exceed the 24-hour timeline limit.");
            else
                duration->setText(QString("%1   /   %2 frames at %3 fps").arg(timecode(count, fps)).arg(count).arg(fps));
        };
        QObject::connect(speed, qOverload<int>(&QSpinBox::valueChanged), &dialog, update);
        QObject::connect(buttons, &QDialogButtonBox::accepted, &dialog, &QDialog::accept);
        QObject::connect(buttons, &QDialogButtonBox::rejected, &dialog, &QDialog::reject);
        update();
        speed->selectAll();
        if (dialog.exec() != QDialog::Accepted || (speed->value() == timing.percent && reverse->isChecked() == timing.reverse))
            return false;
        timing.percent = speed->value();
        timing.reverse = reverse->isChecked();
        return true;
    }

    bool edit_video_tracks(QWidget *parent, Project &project, const Tools &tools, int frame, int selected, int source, bool &preview) {
        QDialog dialog(parent);
        dialog.setWindowTitle("Video tracks");
        dialog.resize(670, 510);
        auto *root = new QVBoxLayout(&dialog);
        auto *note = new QLabel("V3 sits above V2 and the processed V1 edit. V1 sets the duration. "
                                "These layers add picture only. Use Audio tracks for sound and Preview effects to see the composite.");
        note->setWordWrap(true);
        root->addWidget(note);
        auto *tracks = new QGridLayout;
        root->addLayout(tracks);
        for (int row = 0; row < 2; ++row) {
            auto &track = project.video_tracks[1 - row];
            auto *show = new QCheckBox(QString("V%1 visible").arg(3 - row));
            show->setChecked(track.visible);
            auto *blend = new QComboBox;
            blend->addItems(blend_modes());
            blend->setCurrentText(track.blend);
            auto *opacity = new QSpinBox;
            opacity->setRange(0, 100);
            opacity->setSuffix("%");
            opacity->setValue(track.opacity);
            tracks->addWidget(show, row, 0);
            tracks->addWidget(new QLabel("Blend"), row, 1);
            tracks->addWidget(blend, row, 2);
            tracks->addWidget(new QLabel("Opacity"), row, 3);
            tracks->addWidget(opacity, row, 4);
            QObject::connect(show, &QCheckBox::toggled, &dialog, [&track](bool on) { track.visible = on; });
            QObject::connect(blend, &QComboBox::currentTextChanged, &dialog, [&track](const QString &mode) { track.blend = mode; });
            QObject::connect(opacity, qOverload<int>(&QSpinBox::valueChanged), &dialog, [&track](int value) { track.opacity = value; });
        }
        auto *media = new QComboBox;
        media->setSizeAdjustPolicy(QComboBox::AdjustToMinimumContentsLengthWithIcon);
        const auto add_media = [&](const Media &m) {
            media->addItem(QFileInfo(m.path).fileName());
            media->setItemData(media->count() - 1, m.path, Qt::ToolTipRole);
        };
        for (const auto &m : project.media)
            add_media(m);
        media->setCurrentIndex(std::max(0, source));
        auto *import_video = new QPushButton("Import...");
        QObject::connect(import_video, &QPushButton::clicked, &dialog, [&] {
            const auto path = QFileDialog::getOpenFileName(&dialog, "Import video or image layer", {}, timeline_media_filter());
            if (path.isEmpty())
                return;
            for (int i = 0; i < project.media.size(); ++i) {
                if (project.media[i].path == path) {
                    media->setCurrentIndex(i);
                    return;
                }
            }
            Media m;
            const auto error = read_media(path, m);
            if (!error.isEmpty()) {
                QMessageBox::warning(&dialog, "Import media", error);
                return;
            }
            project.media.append(m);
            add_media(m);
            media->setCurrentIndex(media->count() - 1);
        });
        const int duration = project.frames();
        auto *add = new QHBoxLayout;
        root->addWidget(new QLabel(QString("Add at playhead frame %1   /   V1 length %2 frames").arg(frame).arg(duration)));
        root->addLayout(add);
        add->addWidget(media, 1);
        add->addWidget(import_video);
        auto *list = new QListWidget;
        root->addWidget(list, 1);
        auto *fields = new QHBoxLayout;
        root->addLayout(fields);
        auto *lane = new QComboBox;
        lane->addItems({"V2", "V3"});
        fields->addWidget(lane);
        const auto field = [&](const QString &name) {
            fields->addWidget(new QLabel(name));
            auto *spin = new QSpinBox;
            fields->addWidget(spin, 1);
            return spin;
        };
        auto *start = field("Start");
        auto *in = field("In");
        auto *out = field("Out (exclusive)");
        auto *speed = new QPushButton("Speed...");
        fields->addWidget(speed);
        auto *mask = new QPushButton("Mask...");
        mask->setToolTip("Draw a mask or use this video's alpha channel.");
        fields->addWidget(mask);
        auto *remove = new QPushButton("Remove");
        fields->addWidget(remove);
        auto *message = new QLabel;
        message->setWordWrap(true);
        root->addWidget(message);
        auto *buttons = new QDialogButtonBox(QDialogButtonBox::Cancel);
        auto *apply = buttons->addButton("Apply", QDialogButtonBox::AcceptRole);
        auto *play = buttons->addButton("Apply && preview", QDialogButtonBox::ActionRole);
        root->addWidget(buttons);
        auto &clips = project.video_clips;
        const auto validate = [&] {
            auto issue = project.validate_video();
            apply->setEnabled(issue.isEmpty());
            play->setEnabled(issue.isEmpty() && duration > 0);
            if (!duration)
                issue = "Add a clip to V1 to set the project duration.";
            else if (issue.isEmpty() && std::any_of(clips.cbegin(), clips.cend(), [&](const VideoClip &c) { return c.end() > duration; }))
                issue = "Only frames within the duration of V1 will render.";
            message->setText(issue.isEmpty() ? "Drag clips on the timeline to move them. Double-click to edit." : issue);
        };
        const auto label = [&](const VideoClip &c) {
            auto text = QString("V%1    %2 - %3    /    %4 frames    /    %5").arg(c.lane).arg(c.start).arg(c.end() - 1).arg(c.frames()).arg(QFileInfo(project.media[c.source].path).fileName());
            if (c.timing.active())
                text += "    /    " + c.timing.label();
            if (c.mask.active())
                text += "    /    " + c.mask.shape;
            if (c.source_alpha)
                text += "    /    Source alpha";
            return text;
        };
        const auto select = [&](int i) {
            for (int j = 0; j < fields->count(); ++j)
                fields->itemAt(j)->widget()->setEnabled(i >= 0);
            if (i < 0)
                return;
            const QSignalBlocker b1(lane), b2(start), b3(in), b4(out);
            const auto &c = clips[i];
            const int length = project.source_frames(c.source);
            lane->setCurrentIndex(c.lane - 2);
            start->setRange(0, std::max(duration - 1, c.start));
            in->setRange(0, length - 1);
            out->setRange(1, length);
            start->setValue(c.start);
            in->setValue(c.in);
            out->setValue(c.out);
            speed->setEnabled(c.frames() > 0);
            speed->setText(c.timing.hold ? "Duration..." : "Speed...");
            in->setEnabled(!c.timing.hold);
            out->setEnabled(!c.timing.hold);
        };
        const auto update = [&] {
            const int i = list->currentRow();
            if (i < 0)
                return;
            auto &c = clips[i];
            c.lane = lane->currentIndex() + 2;
            c.start = start->value();
            if (c.in != in->value())
                c.timing.low = 0;
            if (c.out != out->value())
                c.timing.high = 0;
            c.in = in->value();
            c.out = out->value();
            speed->setEnabled(c.frames() > 0);
            list->item(i)->setText(label(c));
            validate();
        };
        QObject::connect(lane, qOverload<int>(&QComboBox::currentIndexChanged), &dialog, update);
        for (auto *spin : {start, in, out})
            QObject::connect(spin, qOverload<int>(&QSpinBox::valueChanged), &dialog, update);
        QObject::connect(list, &QListWidget::currentRowChanged, &dialog, select);
        QObject::connect(speed, &QPushButton::clicked, &dialog, [&] {
            const int i = list->currentRow();
            if (i < 0)
                return;
            auto &c = clips[i];
            const int maximum = project.fps * 86400 - c.start;
            if (c.timing.hold ? edit_duration(&dialog, "Image duration", c.timing.hold, project.fps, 1, maximum)
                              : edit_speed(&dialog, c.timing, c.in, c.out, project.fps, 1, maximum, false))
                update();
        });
        QObject::connect(mask, &QPushButton::clicked, &dialog, [&] {
            const int i = list->currentRow();
            if (i < 0)
                return;
            auto &c = clips[i];
            if (edit_mask(&dialog, project, tools, frame, c.mask, &c))
                list->item(i)->setText(label(c));
        });
        const auto refresh = [&](int index) {
            const QSignalBlocker block(list);
            list->clear();
            for (const auto &c : clips)
                list->addItem(label(c));
            list->setCurrentRow(clips.isEmpty() ? -1 : qBound(0, index, int(clips.size()) - 1));
            select(list->currentRow());
            validate();
        };
        for (int track : {2, 3}) {
            auto *button = new QPushButton(QString("Add to V%1").arg(track));
            add->addWidget(button);
            button->setEnabled(duration > 0);
            QObject::connect(button, &QPushButton::clicked, &dialog, [&, track] {
                const int index = media->currentIndex();
                if (index < 0)
                    return;
                int end = duration;
                for (const auto &c : clips)
                    if (c.lane == track && c.start > frame)
                        end = std::min(end, c.start);
                VideoClip added{index, track, frame, 0, std::min(end - frame, project.source_frames(index))};
                if (project.media.at(index).image) {
                    added.source_alpha = true;
                    added.timing.hold = std::min(3 * project.fps, end - frame);
                    if (!edit_duration(&dialog, "Image duration", added.timing.hold, project.fps, 1, end - frame))
                        return;
                }
                clips.append(added);
                refresh(clips.size() - 1);
            });
        }
        QObject::connect(remove, &QPushButton::clicked, &dialog, [&] {
            const int i = list->currentRow();
            if (i >= 0) {
                clips.removeAt(i);
                refresh(i);
            }
        });
        QObject::connect(buttons, &QDialogButtonBox::rejected, &dialog, &QDialog::reject);
        QObject::connect(apply, &QPushButton::clicked, &dialog, &QDialog::accept);
        QObject::connect(play, &QPushButton::clicked, &dialog, [&] {
            preview = true;
            dialog.accept();
        });
        refresh(selected);
        return dialog.exec() == QDialog::Accepted;
    }
} // namespace acmxvk::timeline
