#include "timeline-editor.hpp"
#include <QtWidgets>

namespace acmxvk::timeline {
    namespace {
        QString quantity(int n, const QString &unit) {
            return QString::number(n) + " " + unit + (n == 1 ? "" : "s");
        }

        QString describe(const EffectPreset &preset) {
            const auto &c = preset.clip;
            const auto &p = preset.processing;
            QStringList lines;
            lines << "Shader chain  /  " + (c.shaders.isEmpty() ? QString("Off") : quantity(c.shaders.size(), "shader"));
            for (int i = 0; i < c.shaders.size(); ++i)
                lines << QString("  %1.  %2").arg(i + 1).arg(c.shaders[i]);
            if (!c.morph_shaders.isEmpty()) {
                lines << (c.morphing() ? "Shader morph  /  Chain B" : "Chain B  /  No morph keys");
                for (int i = 0; i < c.morph_shaders.size(); ++i)
                    lines << QString("  %1.  %2").arg(i + 1).arg(c.morph_shaders[i]);
            }
            lines << "" << "DNN  /  " + (c.dnn.isEmpty() ? "Off" : c.dnn.toUpper() + "   " + QDir::toNativeSeparators(c.model));
            lines << "GPU filters  /  " + (c.gpu.isEmpty() ? "Off" : c.gpu);
            const auto &d = c.dream;
            lines << QString("Deep Dream  /  %1").arg(d.enabled ? "On" : "Off");
            if (!d.model_file.isEmpty()) {
                lines << "  " + QDir::toNativeSeparators(d.model_file);
                lines << QString("  %1   /   %2   /   strength %3").arg(d.layer, quantity(d.iterations, "iteration")).arg(d.strength);
            }
            lines << QString("Clip texture history  /  %1").arg(c.history ? "On" : "Off");
            if (c.mask.active())
                lines << QString("Mask  /  %1%2  /  %3% feather").arg(c.mask.shape, c.mask.inverted ? " (inverted)" : "").arg(c.mask.feather);
            lines << quantity(c.animation.count(), "keyframe") + " over " + quantity(c.frames(), "frame");
            if (!c.animation.curves.isEmpty())
                lines << "  " + c.animation.curves.keys().join(", ");
            lines << "" << "Optional timeline processing";
            lines << QString("  History %1   /   %2 layers   /   delay %3%4").arg(p.history).arg(p.layers).arg(p.delay).arg(p.array ? "   /   array" : "");
            lines << QString("  Speed %1   /   CUDA %2   /   GPU buffer %3").arg(p.speed).arg(p.cuda_device < 0 ? "auto" : QString::number(p.cuda_device)).arg(p.gpu_buffer);
            lines << QString("  %1   /   %2 degrees%3").arg(p.fit).arg(p.rotation).arg(p.flip ? "   /   flipped" : "");
            lines << "  Photosensitivity mitigation  /  " + (p.mitigation ? QString::number(p.strength) : "Off");
            return lines.join('\n');
        }
    } // namespace

    bool edit_effect_presets(QWidget *parent, Project &project, int index, const Tools &tools) {
        if (index < 0 || index >= project.clips.size())
            return false;
        const auto root = QStandardPaths::writableLocation(QStandardPaths::AppDataLocation);
        const QDir folder(QDir(root).filePath("timeline-presets"));
        if (root.isEmpty() || !folder.mkpath(".")) {
            QMessageBox::warning(parent, "Effect presets", "Could not open the preset folder.\n" + folder.absolutePath());
            return false;
        }
        const EffectPreset current{project.clips.at(index), project.processing};
        QDialog dialog(parent);
        dialog.setWindowTitle(QString("Effect presets  /  Clip %1").arg(index + 1));
        dialog.resize(790, 510);
        dialog.setStyleSheet("QPlainTextEdit {background:#11161d; color:#dbe4ee; font-size:13px; border:1px solid #364152; padding:6px;}"
                             "QCheckBox {color:#dbe4ee;} QCheckBox:disabled {color:#8999ae;}");
        auto *layout = new QVBoxLayout(&dialog);
        auto *columns = new QHBoxLayout;
        layout->addLayout(columns, 1);
        auto *left = new QVBoxLayout;
        auto *right = new QVBoxLayout;
        columns->addLayout(left, 2);
        columns->addLayout(right, 3);
        const auto button = [](QBoxLayout *row, const QString &title) {
            auto *b = new QPushButton(title);
            b->setAutoDefault(false);
            row->addWidget(b);
            return b;
        };
        auto *save = button(left, QString("Save clip %1 as preset...").arg(index + 1));
        auto *search = new QLineEdit;
        search->setPlaceholderText("Search presets...");
        search->setClearButtonEnabled(true);
        left->addWidget(search);
        auto *list = new QListWidget;
        list->setToolTip(QDir::toNativeSeparators(folder.absolutePath()));
        left->addWidget(list, 1);
        auto *files = new QHBoxLayout;
        left->addLayout(files);
        auto *import_file = button(files, "Import...");
        auto *export_file = button(files, "Export...");
        auto *remove = button(files, "Delete...");
        auto *title = new QLabel;
        title->setTextFormat(Qt::PlainText);
        title->setStyleSheet("font-size:15px; font-weight:bold;");
        title->setSizePolicy(QSizePolicy::Ignored, QSizePolicy::Preferred);
        right->addWidget(title);
        auto *summary = new QPlainTextEdit;
        summary->setReadOnly(true);
        right->addWidget(summary, 1);
        auto *keys = new QCheckBox;
        auto *processing = new QCheckBox("Apply timeline processing to ALL clips");
        right->addWidget(keys);
        right->addWidget(processing);
        auto *notice = new QLabel;
        notice->setTextFormat(Qt::PlainText);
        notice->setWordWrap(true);
        layout->addWidget(notice);
        auto *actions = new QHBoxLayout;
        layout->addLayout(actions);
        actions->addStretch();
        auto *apply = button(actions, QString("Apply to clip %1").arg(index + 1));
        apply->setStyleSheet("QPushButton:enabled {background:#245681; border-color:#5d92c9;}");
        auto *close = button(actions, "Close");
        QObject::connect(close, &QPushButton::clicked, &dialog, &QDialog::reject);

        EffectPreset selected;
        QString issue;
        const auto check = [&] {
            Clip target = current.clip;
            target.copy_effects(selected.clip, keys->isChecked());
            issue = check_effect_assets(target, project.library, tools);
            notice->setStyleSheet(issue.isEmpty() ? "color:#aebfd4;" : "color:#ffc070;");
            notice->setText(issue.isEmpty() ? "Presets reference the current shader library and external model files. Media, trims, audio and export settings stay unchanged." : "Render warning  /  " + issue);
            if (issue.isEmpty() && !target.morph_shaders.isEmpty() && !target.morphing())
                notice->setText("Chain B will be saved on this clip. Add Shader morph keys to blend it with chain A.");
        };
        const auto inspect = [&] {
            auto *item = list->currentItem();
            const auto error = item ? selected.load(item->data(Qt::UserRole).toString()) : QString();
            const bool valid = item && error.isEmpty();
            remove->setEnabled(item != nullptr);
            export_file->setEnabled(valid);
            apply->setEnabled(valid);
            keys->setEnabled(valid);
            processing->setEnabled(valid);
            processing->setChecked(false);
            title->setText(item ? item->text() : "Effect presets");
            title->setToolTip(title->text());
            const QSignalBlocker block(keys);
            keys->setChecked(valid && !selected.clip.animation.curves.isEmpty());
            keys->setText(keys->isChecked() ? "Replace keyframes and fit to " + quantity(current.clip.frames(), "frame") : "Clear the clip's existing keyframes");
            if (valid) {
                summary->setPlainText(describe(selected));
                check();
            } else {
                summary->setPlainText(item ? error : list->count() ? "No matching presets." : "Save the selected clip's effects here to reuse them in other projects, or import an .acmxfx file.");
                notice->clear();
            }
        };
        const auto reload = [&](const QString &name) {
            const QSignalBlocker block(list);
            search->clear();
            list->clear();
            int row = 0;
            for (const auto &file : folder.entryInfoList({"*.acmxfx"}, QDir::Files | QDir::NoSymLinks, QDir::Name | QDir::IgnoreCase)) {
                auto *item = new QListWidgetItem(file.completeBaseName(), list);
                item->setData(Qt::UserRole, file.absoluteFilePath());
                item->setToolTip(file.absoluteFilePath());
                if (item->text() == name)
                    row = list->row(item);
            }
            list->setCurrentRow(row);
            inspect();
        };
        QObject::connect(list, &QListWidget::currentRowChanged, &dialog, inspect);
        QObject::connect(keys, &QCheckBox::toggled, &dialog, check);
        QObject::connect(search, &QLineEdit::textChanged, &dialog, [&](const QString &text) {
            int first = -1;
            for (int i = 0; i < list->count(); ++i) {
                const bool match = list->item(i)->text().contains(text.trimmed(), Qt::CaseInsensitive);
                list->item(i)->setHidden(!match);
                if (match && first < 0)
                    first = i;
            }
            if (!list->currentItem() || list->currentItem()->isHidden())
                list->setCurrentRow(first);
        });
        const auto store = [&](const EffectPreset &preset, const QString &suggestion) {
            bool ok = false;
            const auto name = QInputDialog::getText(&dialog, "Save effect preset", "Preset name", QLineEdit::Normal, suggestion, &ok).trimmed();
            if (!ok)
                return;
            static const QRegularExpression invalid(R"([\\/:*?"<>|\x00-\x1f])");
            if (name.isEmpty() || name.startsWith('.') || name.endsWith('.') || invalid.match(name).hasMatch()) {
                QMessageBox::warning(&dialog, "Invalid preset name", "Choose a file name without path separators, leading or trailing dots or reserved characters.");
                return;
            }
            const auto path = folder.filePath(name + ".acmxfx");
            if (QFileInfo::exists(path) && QMessageBox::question(&dialog, "Replace preset?", "Replace the saved preset '" + name + "'?", QMessageBox::Yes | QMessageBox::No, QMessageBox::No) != QMessageBox::Yes)
                return;
            const auto error = preset.save(path);
            if (!error.isEmpty())
                QMessageBox::warning(&dialog, "Could not save preset", error);
            else
                reload(name);
        };
        QObject::connect(save, &QPushButton::clicked, &dialog, [&] { store(current, {}); });
        QObject::connect(import_file, &QPushButton::clicked, &dialog, [&] {
            const auto path = QFileDialog::getOpenFileName(&dialog, "Import effect preset", {}, "Timeline effects (*.acmxfx)");
            if (path.isEmpty())
                return;
            EffectPreset imported;
            const auto error = imported.load(path);
            if (!error.isEmpty())
                QMessageBox::warning(&dialog, "Could not import preset", error);
            else
                store(imported, QFileInfo(path).completeBaseName());
        });
        QObject::connect(export_file, &QPushButton::clicked, &dialog, [&] {
            QFileDialog picker(&dialog, "Export effect preset", list->currentItem()->text() + ".acmxfx", "Timeline effects (*.acmxfx)");
            picker.setAcceptMode(QFileDialog::AcceptSave);
            picker.setDefaultSuffix("acmxfx");
            if (!picker.exec())
                return;
            const auto error = selected.save(picker.selectedFiles().first());
            if (!error.isEmpty())
                QMessageBox::warning(&dialog, "Could not export preset", error);
        });
        QObject::connect(remove, &QPushButton::clicked, &dialog, [&] {
            auto *item = list->currentItem();
            if (QMessageBox::question(&dialog, "Delete preset?", "Delete '" + item->text() + "' from the preset library? Applied clips will keep their effects.", QMessageBox::Yes | QMessageBox::No, QMessageBox::No) != QMessageBox::Yes)
                return;
            QFile file(item->data(Qt::UserRole).toString());
            if (!file.remove())
                QMessageBox::warning(&dialog, "Could not delete preset", file.errorString());
            reload({});
        });
        QObject::connect(apply, &QPushButton::clicked, &dialog, [&] {
            if (!issue.isEmpty() && QMessageBox::question(&dialog, "Unavailable effects", issue + "\nApply anyway and repair the clip before rendering?", QMessageBox::Yes | QMessageBox::No, QMessageBox::No) != QMessageBox::Yes)
                return;
            if (!selected.apply(project, index, keys->isChecked(), processing->isChecked())) {
                notice->setText("This clip already has the selected settings.");
                return;
            }
            dialog.accept();
        });
        reload({});
        return dialog.exec() == QDialog::Accepted;
    }
} // namespace acmxvk::timeline
