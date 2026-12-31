#include "timeline-editor.hpp"
#include <QtWidgets>
#include <algorithm>

namespace acmxvk::timeline {
    bool edit_transition(QWidget *parent, const Project &project, int &index, Transition &result, bool &preview) {
        QDialog dialog(parent);
        dialog.setWindowTitle("Transitions");
        dialog.setMinimumWidth(460);
        auto *layout = new QVBoxLayout(&dialog);
        auto *form = new QFormLayout;
        layout->addLayout(form);
        auto *cut = new QComboBox;
        cut->setSizeAdjustPolicy(QComboBox::AdjustToMinimumContentsLengthWithIcon);
        const auto name = [&](int i) {
            const auto file = QFileInfo(project.media[project.clips[i].source].path).fileName();
            return QString("%1  %2").arg(i + 1).arg(cut->fontMetrics().elidedText(file, Qt::ElideMiddle, 140));
        };
        for (int i = 0; i + 1 < project.clips.size(); ++i)
            cut->addItem(name(i) + "   >   " + name(i + 1));
        form->addRow("Between clips", cut);
        auto *type = new QComboBox;
        type->addItem("Hard cut (no transition)", QString());
        for (const auto &item : transition_types())
            type->addItem(item.second, item.first);
        form->addRow("Transition", type);
        auto *frames = new QSpinBox;
        frames->setSuffix(" frames");
        form->addRow("Overlap", frames);
        auto *engine = new QComboBox;
        engine->addItems({"CPU", "Vulkan GPU shader"});
        form->addRow("Renderer", engine);
        auto *summary = new QLabel;
        summary->setWordWrap(true);
        summary->setStyleSheet("background:#20344a; color:#e1efff; padding:10px; border-radius:4px;");
        layout->addWidget(summary);
        auto *note = new QLabel;
        note->setWordWrap(true);
        layout->addWidget(note);
        auto *buttons = new QDialogButtonBox(QDialogButtonBox::Cancel);
        auto *apply = buttons->addButton("Apply", QDialogButtonBox::AcceptRole);
        auto *play = buttons->addButton("Apply && preview", QDialogButtonBox::ActionRole);
        layout->addWidget(buttons);
        const auto update = [&] {
            const int i = cut->currentIndex();
            const bool active = type->currentIndex() > 0;
            const bool fits = project.transition_limit(i) >= 2;
            const int n = active ? frames->value() : 0;
            const int length = project.frames() + project.clips[i].transition.frames - n;
            const bool valid = length <= project.fps * 86400 && (!active || fits);
            apply->setEnabled(valid);
            play->setEnabled(valid);
            frames->setEnabled(active && fits);
            engine->setEnabled(active && fits);
            if (length > project.fps * 86400)
                summary->setText("This edit would exceed the 24-hour limit.");
            else if (!fits)
                summary->setText("Leave at least two frames for the overlap and one unshared frame in each clip. Extend a trim or shorten a neighboring transition.");
            else
                summary->setText(QString("Start   %1      /      Overlap   %2 s\nNew timeline length   %3")
                                     .arg(timecode(project.start(i) + project.clips[i].frames() - n, project.fps))
                                     .arg(double(n) / project.fps, 0, 'f', 3).arg(timecode(length, project.fps)));
            QString text = "The overlap shortens the edit and crossfades A1. Independent audio tracks and markers stay at their timeline positions. Use the processed preview to see the transition.";
            if (active && engine->currentIndex())
                text += "\n\nRequires a Vulkan device and FFmpeg with xfade_vulkan.";
            note->setText(text);
        };
        const auto inspect = [&](int i) {
            const auto &t = project.clips[i].transition;
            type->setCurrentIndex(t.frames ? type->findData(t.type) : 0);
            frames->setRange(2, std::max(2, project.transition_limit(i)));
            frames->setValue(t.frames ? t.frames : project.fps / 2);
            engine->setCurrentIndex(t.vulkan ? 1 : 0);
            update();
        };
        cut->setCurrentIndex(index);
        inspect(index);
        QObject::connect(cut, qOverload<int>(&QComboBox::currentIndexChanged), &dialog, inspect);
        for (auto *box : {type, engine})
            QObject::connect(box, qOverload<int>(&QComboBox::currentIndexChanged), &dialog, update);
        QObject::connect(frames, qOverload<int>(&QSpinBox::valueChanged), &dialog, update);
        QObject::connect(buttons, &QDialogButtonBox::rejected, &dialog, &QDialog::reject);
        QObject::connect(apply, &QPushButton::clicked, &dialog, &QDialog::accept);
        QObject::connect(play, &QPushButton::clicked, &dialog, [&] {
            preview = true;
            dialog.accept();
        });
        if (!dialog.exec())
            return false;
        index = cut->currentIndex();
        if (type->currentIndex())
            result = {type->currentData().toString(), frames->value(), engine->currentIndex() == 1};
        return true;
    }
} // namespace acmxvk::timeline
