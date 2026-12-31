#include "timeline-editor.hpp"
#include <QtWidgets>
#include <algorithm>

namespace acmxvk::timeline {
    bool edit_adjustments(QWidget *parent, Project &project, const QStringList &shaders, const Tools &tools, int selected,
                          int &frame, int first, int end, bool &preview) {
        const int duration = project.frames();
        if (!duration)
            return false;
        auto &layers = project.adjustments;
        const bool range = end > first;
        if (!range) {
            first = frame;
            end = duration;
        }
        QDialog dialog(parent);
        dialog.setWindowTitle("Adjustment layers");
        dialog.resize(820, 600);
        auto *root = new QVBoxLayout(&dialog);
        const auto row = [](QBoxLayout *parent) {
            auto *box = new QHBoxLayout;
            parent->addLayout(box);
            return box;
        };
        const auto button = [](QBoxLayout *box, const QString &name) {
            auto *b = new QPushButton(name);
            b->setAutoDefault(false);
            box->addWidget(b);
            return b;
        };
        auto *top = row(root);
        top->addWidget(new QLabel("Layers run from bottom to top over V1, V2 and V3."), 1);
        auto *add = button(top, range ? "+ From selection" : "+ From playhead");
        auto *raise = button(top, "Raise");
        auto *lower = button(top, "Lower");
        auto *remove = button(top, "Remove layer");
        auto *list = new QListWidget;
        list->setAccessibleName("Adjustment layers");
        list->setMinimumHeight(80);
        root->addWidget(list, 1);

        auto *panel = new QWidget;
        root->addWidget(panel, 3);
        auto *body = new QVBoxLayout(panel);
        body->setContentsMargins(0, 0, 0, 0);
        auto *timing = row(body);
        auto *enabled = new QCheckBox("Enabled");
        timing->addWidget(enabled);
        const auto field = [&](const QString &name, int low, int high) {
            timing->addWidget(new QLabel(name));
            auto *spin = new QSpinBox;
            spin->setRange(low, high);
            spin->setKeyboardTracking(false);
            timing->addWidget(spin, 1);
            return spin;
        };
        auto *start = field("Start", 0, duration - 1);
        auto *stop = field("End (exclusive)", 1, duration);
        auto *opacity = field("Opacity", 0, 100);
        opacity->setSuffix("%");
        auto *whole = button(timing, "Full timeline");
        auto *actions = row(body);
        auto *copy = button(actions, "Copy FX from V1 clip");
        copy->setToolTip("Replace this layer's effects with those of the clip at the playhead.");
        const auto &source = project.clips.at(project.at(frame));
        copy->setEnabled(source.processed());
        auto *preset = button(actions, "Load preset...");
        preset->setToolTip("Load .acmxfx effects and fit their keys to the layer. Keep project processing settings.");
        auto *clear = button(actions, "Clear FX");
        actions->addStretch();
        auto *history = new QCheckBox("Texture history");
        actions->addWidget(history);
        auto *mask = button(actions, "Mask...");
        auto *keys = button(actions, "Keyframes...");
        auto *summary = new QLabel;
        summary->setTextFormat(Qt::PlainText);
        summary->setWordWrap(true);
        body->addWidget(summary);
        auto *columns = row(body);
        auto *library = new QVBoxLayout;
        auto *target = new QVBoxLayout;
        columns->addLayout(library, 1);
        columns->addLayout(target, 1);
        auto *matches = new QListView;
        auto *search = shader_search_box(matches);
        search->setPlaceholderText("Search shaders...");
        library->addWidget(search);
        auto *model = new QStringListModel(matches);
        matches->setModel(model);
        matches->setEditTriggers(QAbstractItemView::NoEditTriggers);
        matches->setStyleSheet("QListView {background:#11161d; color:#dfe7f2; border:1px solid #354254;}"
                               "QListView::item {padding:4px;} QListView::item:selected {background:#245681; color:white;}");
        library->addWidget(matches, 1);
        auto *append = button(library, "+ Add pass");
        target->addWidget(new QLabel("Shader chain A"));
        auto *chain = new QListWidget;
        chain->setAccessibleName("Adjustment shader chain");
        target->addWidget(chain, 1);
        auto *order = row(target);
        auto *up = button(order, "Up");
        auto *down = button(order, "Down");
        auto *drop = button(order, "Remove pass");

        auto *status = new QLabel;
        status->setWordWrap(true);
        status->setTextFormat(Qt::PlainText);
        root->addWidget(status);
        auto *buttons = new QDialogButtonBox(QDialogButtonBox::Cancel);
        auto *apply = buttons->addButton("Apply", QDialogButtonBox::AcceptRole);
        auto *play = buttons->addButton("Apply && preview", QDialogButtonBox::ActionRole);
        root->addWidget(buttons);
        const auto current = [&] { return int(layers.size()) - 1 - list->currentRow(); };
        const auto describe = [](const Adjustment &layer) {
            const auto &c = layer.effects;
            QStringList names;
            if (!c.dnn.isEmpty())
                names << c.dnn.toUpper();
            if (c.dream.enabled)
                names << "Deep Dream";
            if (!c.gpu.isEmpty())
                names << "GPU " + c.gpu;
            names << c.shaders;
            if (c.morphing())
                names << "Morph to " + c.morph_shaders.join(" > ");
            if (c.mask.active())
                names << "Mask (" + c.mask.shape + ")";
            return names.isEmpty() ? QString("Choose an effect") : names.join("  >  ");
        };
        const auto update = [&] {
            for (int i = 0; i < layers.size(); ++i) {
                const auto &layer = layers.at(i);
                const auto &c = layer.effects;
                const auto label = QString("FX%1    %2 - %3    /    %4    /    %5").arg(i + 1).arg(c.in).arg(c.out - 1)
                                       .arg(layer.enabled ? QString::number(layer.opacity) + "%" : "Off", describe(layer));
                auto *item = list->item(int(layers.size()) - 1 - i);
                item->setText(label);
                item->setToolTip(label);
                if (i == current())
                    summary->setText(QString("%1 frames    /    %2 keys    /    %3").arg(c.frames()).arg(c.animation.count()).arg(summary->fontMetrics().elidedText(describe(layer), Qt::ElideRight, 470)));
            }
            const auto error = project.validate_adjustments();
            apply->setEnabled(error.isEmpty());
            play->setEnabled(error.isEmpty() && list->currentRow() >= 0 && layers.at(current()).effects.in < duration);
            const bool clipped = std::any_of(layers.cbegin(), layers.cend(), [&](const Adjustment &a) { return a.effects.out > duration; });
            status->setText(!error.isEmpty() ? error : clipped ? "Only frames inside V1 will render." : "Shift-drag on the ruler before opening this dialog to select a new layer's range.");
        };
        const auto refresh = [&](int i) {
            const QSignalBlocker block(list);
            while (list->count() > layers.size())
                delete list->takeItem(list->count() - 1);
            while (list->count() < layers.size())
                list->addItem(QString());
            const bool valid = i >= 0 && i < layers.size();
            panel->setEnabled(valid);
            remove->setEnabled(valid);
            raise->setEnabled(valid && i + 1 < layers.size());
            lower->setEnabled(valid && i > 0);
            chain->clear();
            summary->clear();
            if (valid) {
                list->setCurrentRow(int(layers.size()) - 1 - i);
                const auto &layer = layers.at(i);
                const auto &c = layer.effects;
                const QSignalBlocker b1(enabled), b2(start), b3(stop), b4(opacity), b5(history);
                enabled->setChecked(layer.enabled);
                history->setChecked(c.history);
                start->setMaximum(std::max(duration - 1, c.in));
                stop->setMaximum(std::max(duration, c.out));
                start->setValue(c.in);
                stop->setValue(c.out);
                opacity->setValue(layer.opacity);
                chain->addItems(c.shaders);
                chain->setCurrentRow(chain->count() - 1);
            }
            update();
        };
        const auto add_layer = [&] {
            Adjustment layer;
            layer.effects.in = first;
            layer.effects.out = end;
            layers.append(layer);
            refresh(int(layers.size()) - 1);
            search->setFocus();
        };
        QObject::connect(list, &QListWidget::currentRowChanged, &dialog, [&](int r) {
            if (r >= 0)
                refresh(current());
        });
        QObject::connect(add, &QPushButton::clicked, &dialog, add_layer);
        QObject::connect(remove, &QPushButton::clicked, &dialog, [&] {
            const int i = current();
            layers.removeAt(i);
            refresh(std::min(i, int(layers.size()) - 1));
        });
        for (auto *b : {raise, lower})
            QObject::connect(b, &QPushButton::clicked, &dialog, [&, b] {
                const int i = current(), j = i + (b == raise ? 1 : -1);
                layers.swapItemsAt(i, j);
                refresh(j);
            });
        const auto resize = [&](int a, int b) {
            auto &c = layers[current()].effects;
            const auto old = c;
            c.in = a;
            c.out = b;
            c.copy_effects(old);
            update();
        };
        QObject::connect(start, qOverload<int>(&QSpinBox::valueChanged), &dialog, [&](int value) {
            const QSignalBlocker block(stop);
            stop->setValue(std::max(value + 1, stop->value()));
            resize(value, stop->value());
        });
        QObject::connect(stop, qOverload<int>(&QSpinBox::valueChanged), &dialog, [&](int value) {
            const QSignalBlocker block(start);
            start->setValue(std::min(value - 1, start->value()));
            resize(start->value(), value);
        });
        QObject::connect(whole, &QPushButton::clicked, &dialog, [&] { resize(0, duration); refresh(current()); });
        QObject::connect(enabled, &QCheckBox::toggled, &dialog, [&](bool on) { layers[current()].enabled = on; update(); });
        QObject::connect(history, &QCheckBox::toggled, &dialog, [&](bool on) { layers[current()].effects.history = on; });
        QObject::connect(opacity, qOverload<int>(&QSpinBox::valueChanged), &dialog, [&](int value) { layers[current()].opacity = value; update(); });
        QObject::connect(copy, &QPushButton::clicked, &dialog, [&] { layers[current()].effects.copy_effects(source); refresh(current()); });
        QObject::connect(clear, &QPushButton::clicked, &dialog, [&] { layers[current()].effects.copy_effects(Clip{}); refresh(current()); });
        QObject::connect(preset, &QPushButton::clicked, &dialog, [&] {
            const auto root = QStandardPaths::writableLocation(QStandardPaths::AppDataLocation);
            const auto path = QFileDialog::getOpenFileName(&dialog, "Load adjustment effects", QDir(root).filePath("timeline-presets"), "Timeline effects (*.acmxfx)");
            if (path.isEmpty())
                return;
            EffectPreset loaded;
            auto error = loaded.load(path);
            if (error.isEmpty())
                error = check_effect_assets(loaded.clip, project.library, tools);
            if (!error.isEmpty()) {
                QMessageBox::warning(&dialog, "Adjustment preset", error);
                return;
            }
            layers[current()].effects.copy_effects(loaded.clip);
            refresh(current());
        });
        QObject::connect(mask, &QPushButton::clicked, &dialog, [&] {
            auto &c = layers[current()].effects;
            if (edit_mask(&dialog, project, tools, qBound(c.in, frame, c.out - 1), c.mask))
                update();
        });
        QObject::connect(keys, &QPushButton::clicked, &dialog, [&] {
            auto &c = layers[current()].effects;
            if (edit_effect_keys(&dialog, project, c, c.in, qBound(c.in, frame, c.out - 1), "Adjustment", c.animation))
                update();
        });
        const auto filter = [&] {
            model->setStringList(shaders.filter(search->text().trimmed(), Qt::CaseInsensitive));
            matches->setCurrentIndex(model->index(0, 0));
            append->setEnabled(model->rowCount() > 0);
        };
        QObject::connect(search, &QLineEdit::textChanged, &dialog, filter);
        QObject::connect(search, &QLineEdit::returnPressed, append, &QPushButton::click);
        QObject::connect(matches, &QListView::activated, append, &QPushButton::click);
        QObject::connect(append, &QPushButton::clicked, &dialog, [&] {
            if (!matches->currentIndex().isValid())
                return;
            layers[current()].effects.shaders << matches->currentIndex().data().toString();
            refresh(current());
            search->selectAll();
            search->setFocus();
        });
        for (auto *b : {up, down, drop})
            QObject::connect(b, &QPushButton::clicked, &dialog, [&, b] {
                auto &passes = layers[current()].effects.shaders;
                const int i = chain->currentRow();
                if (i < 0)
                    return;
                int j = i;
                if (b == drop)
                    passes.removeAt(i);
                else {
                    j += b == up ? -1 : 1;
                    if (j < 0 || j >= passes.size())
                        return;
                    passes.swapItemsAt(i, j);
                }
                refresh(current());
                chain->setCurrentRow(std::min(j, chain->count() - 1));
            });
        QObject::connect(buttons, &QDialogButtonBox::rejected, &dialog, &QDialog::reject);
        QObject::connect(apply, &QPushButton::clicked, &dialog, &QDialog::accept);
        QObject::connect(play, &QPushButton::clicked, &dialog, [&] {
            const auto &c = layers.at(current()).effects;
            if (frame < c.in || frame >= c.out)
                frame = c.in;
            preview = true;
            dialog.accept();
        });
        filter();
        if (layers.isEmpty() || (selected < 0 && range))
            add_layer();
        else
            refresh(selected >= 0 ? selected : int(layers.size()) - 1);
        return dialog.exec() == QDialog::Accepted;
    }
} // namespace acmxvk::timeline
