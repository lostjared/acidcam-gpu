#include "timeline-editor.hpp"
#include "shader-manifest.hpp"
#include <QtWidgets>

namespace acmxvk::timeline {
    bool edit_keyframes(QWidget *parent, const Project &project, int index, int frame, Keyframes &result) {
        const auto &clip = project.clips[index];
        Keyframes edit = clip.animation;
        const int start = project.start(index);
        struct Parameter {
            QString name, title;
            double minimum, maximum, step, initial;
            QString hint;
        };
        QVector<Parameter> params{
            {"strength", "Effect strength", 0, 1, 0.05, 1, "0 shows the original frame. 1 shows the complete effect chain."},
            {"speed", "Shader speed", -100, 100, 0.1, project.processing.speed, "1 runs at normal speed. 0 pauses shader time. Negative values reverse it."},
            {"sensitivity", "Audio sensitivity", 0.1, 5, 0.1, project.reactivity.sensitivity, project.reactivity.source == "off" ? "Enable audio reactivity in Timeline Properties to use this curve." : "Scales the audio response of reactive shaders."},
            {"dream_strength", "Deep Dream strength", 0.0001, 10, 0.01, clip.dream.strength, clip.dream.enabled ? "Controls the gradient ascent step for each frame." : "Enable Deep Dream on this clip to use this curve."}};
        QList<acmx2::CustomUniformDefinition> uniforms;
        QString error;
        if (acmx2::load_custom_uniforms(project.library, uniforms, error)) {
            for (const auto &u : uniforms)
                params.append(Parameter{"uniform." + u.name, u.name, u.minimum, u.maximum, u.step, u.value, "Custom float from library.json. Only shaders using this uniform will respond."});
        }
        for (const auto &name : edit.curves.keys()) {
            if (std::none_of(params.cbegin(), params.cend(), [&](const auto &p) { return p.name == name; }))
                params.append(Parameter{name, name.mid(8), 0, 0, 0, 0, "Missing from this library. Restore the original library or clear this parameter."});
        }

        QDialog dialog(parent);
        dialog.setWindowTitle(QString("Clip %1  /  Keyframes").arg(index + 1));
        dialog.resize(720, 460);
        dialog.setStyleSheet("QDoubleSpinBox {color:#eef3fa; background:#11161d; border:1px solid #405067; padding:4px;}"
                            "QListWidget::item:selected {background:#245681; color:white;} QLabel#heading {font-size:15px; font-weight:bold;}");
        auto *root = new QVBoxLayout(&dialog);
        auto *columns = new QHBoxLayout;
        root->addLayout(columns, 1);
        auto *left = new QVBoxLayout;
        auto *right = new QVBoxLayout;
        columns->addLayout(left, 2);
        columns->addLayout(right, 3);
        auto *search = new QLineEdit;
        search->setPlaceholderText("Find a parameter or uniform...");
        search->setClearButtonEnabled(true);
        left->addWidget(search);
        auto *parameters = new QListWidget;
        left->addWidget(parameters);
        for (const auto &p : params)
            parameters->addItem(p.title);
        if (!error.isEmpty()) {
            auto *notice = new QLabel("Uniforms unavailable. Check library.json.");
            notice->setWordWrap(true);
            notice->setToolTip(error);
            left->addWidget(notice);
        }

        auto *heading = new QLabel;
        heading->setObjectName("heading");
        heading->setTextFormat(Qt::PlainText);
        right->addWidget(heading);
        auto *hint = new QLabel;
        hint->setWordWrap(true);
        right->addWidget(hint);
        auto *position = new QSlider(Qt::Horizontal);
        position->setRange(0, clip.frames() - 1);
        position->setValue(frame - start);
        right->addWidget(position);
        auto *row = new QHBoxLayout;
        right->addLayout(row);
        auto *time = new QSpinBox;
        time->setRange(0, position->maximum());
        time->setPrefix("Frame ");
        time->setValue(position->value());
        time->setToolTip("Frame relative to the start of the clip");
        auto *clock = new QLabel;
        auto *value = new QDoubleSpinBox;
        value->setDecimals(6);
        row->addWidget(time);
        row->addWidget(clock, 1);
        row->addWidget(value);
        auto *actions = new QHBoxLayout;
        right->addLayout(actions);
        auto *set = new QPushButton;
        auto *remove = new QPushButton("Remove");
        auto *clear = new QPushButton("Clear parameter");
        for (auto *button : {set, remove, clear}) {
            button->setAutoDefault(false);
            actions->addWidget(button);
        }
        auto *keys = new QListWidget;
        right->addWidget(keys, 1);
        auto *help = new QLabel("Select a frame and value, then add or update a key. Values change linearly between keys and hold at both ends.");
        help->setWordWrap(true);
        right->addWidget(help);
        auto *buttons = new QDialogButtonBox(QDialogButtonBox::Ok | QDialogButtonBox::Cancel);
        root->addWidget(buttons);
        const auto current = [&]() -> const Parameter & { return params.at(parameters->currentRow()); };
        const auto update_frame = [&] {
            const auto &p = current();
            const int f = time->value();
            const auto curve = edit.curves.constFind(p.name);
            const bool exists = curve != edit.curves.cend() && curve->contains(f);
            clock->setText(timecode(start + f, project.fps));
            value->setValue(curve == edit.curves.cend() ? p.initial : sample(*curve, f));
            set->setText(exists ? "Update key" : "Add key");
            remove->setEnabled(exists);
            keys->clearSelection();
            if (exists)
                for (int i = 0; i < keys->count(); ++i)
                    if (keys->item(i)->data(Qt::UserRole).toInt() == f)
                        keys->setCurrentRow(i);
        };
        const auto refresh = [&] {
            const auto &p = current();
            heading->setText(p.title);
            hint->setText(p.hint);
            value->setEnabled(p.step > 0);
            set->setEnabled(p.step > 0);
            value->setRange(p.minimum, p.maximum);
            value->setSingleStep(p.step);
            keys->clear();
            const auto curve = edit.curves.constFind(p.name);
            if (curve != edit.curves.cend()) {
                for (auto it = curve->cbegin(); it != curve->cend(); ++it) {
                    auto *item = new QListWidgetItem(QString("Frame %1     /     %2     /     %3").arg(it.key()).arg(timecode(start + it.key(), project.fps)).arg(it.value(), 0, 'g', 8), keys);
                    item->setData(Qt::UserRole, it.key());
                }
            }
            clear->setEnabled(keys->count() > 0);
            for (int i = 0; i < params.size(); ++i) {
                const auto n = edit.curves.value(params[i].name).size();
                parameters->item(i)->setText(params[i].title + (n ? QString("   (%1)").arg(n) : QString()));
            }
            update_frame();
        };
        QObject::connect(parameters, &QListWidget::currentRowChanged, &dialog, refresh);
        QObject::connect(search, &QLineEdit::textChanged, &dialog, [&](const QString &text) {
            int first = -1;
            for (int i = 0; i < params.size(); ++i) {
                const bool match = params[i].title.contains(text.trimmed(), Qt::CaseInsensitive);
                parameters->item(i)->setHidden(!match);
                if (match && first < 0)
                    first = i;
            }
            if (first >= 0 && parameters->currentItem()->isHidden())
                parameters->setCurrentRow(first);
        });
        QObject::connect(time, qOverload<int>(&QSpinBox::valueChanged), position, &QSlider::setValue);
        QObject::connect(position, &QSlider::valueChanged, time, &QSpinBox::setValue);
        QObject::connect(time, qOverload<int>(&QSpinBox::valueChanged), &dialog, update_frame);
        QObject::connect(keys, &QListWidget::itemClicked, &dialog, [&](QListWidgetItem *item) { time->setValue(item->data(Qt::UserRole).toInt()); });
        QObject::connect(set, &QPushButton::clicked, &dialog, [&] {
            edit.curves[current().name].insert(time->value(), value->value());
            refresh();
        });
        QObject::connect(remove, &QPushButton::clicked, &dialog, [&] {
            auto &curve = edit.curves[current().name];
            curve.remove(time->value());
            if (curve.isEmpty())
                edit.curves.remove(current().name);
            refresh();
        });
        QObject::connect(clear, &QPushButton::clicked, &dialog, [&] {
            edit.curves.remove(current().name);
            refresh();
        });
        QObject::connect(buttons, &QDialogButtonBox::accepted, &dialog, &QDialog::accept);
        QObject::connect(buttons, &QDialogButtonBox::rejected, &dialog, &QDialog::reject);
        parameters->setCurrentRow(0);
        if (dialog.exec() != QDialog::Accepted || edit.curves == clip.animation.curves)
            return false;
        result = edit;
        return true;
    }
} // namespace acmxvk::timeline
