#include "timeline-editor.hpp"
#include <QtWidgets>

namespace acmxvk::timeline {
    namespace {
        class MorphGraph : public QWidget {
          public:
            Curve curve;
            int last = 0;

            void paintEvent(QPaintEvent *) override {
                QPainter p(this);
                p.setRenderHint(QPainter::Antialiasing);
                const QRectF box(26, 11, width() - 38, height() - 22);
                p.fillRect(box, QColor("#11161d"));
                p.setPen(QColor("#afc2d9"));
                p.drawText(5, 15, "B");
                p.drawText(5, height() - 7, "A");
                p.setPen(QPen(QColor("#37485d"), 1, Qt::DashLine));
                p.drawLine(QPointF(box.left(), box.center().y()), QPointF(box.right(), box.center().y()));
                if (curve.isEmpty())
                    return;
                const auto point = [&](int frame, double v) {
                    return QPointF(box.left() + box.width() * frame / qMax(1, last), box.bottom() - box.height() * v);
                };
                QPolygonF line;
                line << point(0, curve.first());
                for (auto it = curve.cbegin(); it != curve.cend(); ++it)
                    line << point(it.key(), it.value());
                line << point(qMax(1, last), curve.last());
                p.setPen(QPen(QColor("#50d8c0"), 2));
                p.drawPolyline(line);
                p.setBrush(QColor("#ffd576"));
                p.setPen(Qt::NoPen);
                for (int i = 1; i + 1 < line.size(); ++i)
                    p.drawEllipse(line[i], 4, 4);
            }
        };
    } // namespace

    bool edit_shader_morph(QWidget *parent, Clip &clip, int index, const QStringList &shaders, bool &preview) {
        QDialog dialog(parent);
        dialog.setWindowTitle(QString("Shader morph  /  Clip %1").arg(index + 1));
        dialog.resize(760, 510);
        auto *root = new QVBoxLayout(&dialog);
        auto *a = new QLabel("Chain A     /     " + (clip.shaders.isEmpty() ? "No shader passes" : clip.shaders.join("  >  ")));
        a->setTextFormat(Qt::PlainText);
        a->setToolTip(a->text());
        a->setWordWrap(true);
        a->setMaximumHeight(64);
        a->setStyleSheet("background:#20344a; padding:8px; color:#e1efff; border-radius:4px;");
        root->addWidget(a);
        auto *columns = new QHBoxLayout;
        root->addLayout(columns, 1);
        auto *library = new QVBoxLayout;
        auto *target = new QVBoxLayout;
        columns->addLayout(library, 1);
        columns->addLayout(target, 1);
        auto *matches = new QListView;
        auto *search = shader_search_box(matches);
        search->setPlaceholderText("Search shaders for chain B...");
        library->addWidget(search);
        matches->setEditTriggers(QAbstractItemView::NoEditTriggers);
        matches->setUniformItemSizes(true);
        matches->setStyleSheet("QListView {background:#11161d; color:#dfe7f2; border:1px solid #354254;}"
                               "QListView::item {padding:4px;} QListView::item:selected {background:#245681; color:white;}");
        auto *model = new QStringListModel(matches);
        matches->setModel(model);
        library->addWidget(matches, 1);
        const auto button = [](QBoxLayout *layout, const QString &title) {
            auto *b = new QPushButton(title);
            b->setAutoDefault(false);
            layout->addWidget(b);
            return b;
        };
        auto *add = button(library, "+ Add pass to B");
        auto *heading = new QHBoxLayout;
        target->addLayout(heading);
        heading->addWidget(new QLabel("Chain B"), 1);
        auto *copy = button(heading, "Copy A to B");
        copy->setEnabled(!clip.shaders.isEmpty());
        auto *chain = new QListWidget;
        chain->setAccessibleName("Chain B");
        const auto populate = [&](const QStringList &passes) {
            chain->clear();
            for (const auto &name : passes) {
                auto *item = new QListWidgetItem(name, chain);
                if (!shaders.contains(name)) {
                    item->setForeground(QColor("#ff8466"));
                    item->setToolTip("Missing from this library");
                    item->setData(Qt::UserRole, true);
                }
            }
            chain->setCurrentRow(chain->count() - 1);
        };
        target->addWidget(chain, 1);
        auto *order = new QHBoxLayout;
        target->addLayout(order);
        auto *up = button(order, "Up");
        auto *down = button(order, "Down");
        auto *remove = button(order, "Remove");
        auto *timing = new QHBoxLayout;
        root->addLayout(timing);
        const int last = clip.frames() - 1;
        const auto existing = clip.animation.curves.value("morph");
        enum Mode { Keep, Forward, Reverse, Return, Fixed };
        auto *mode = new QComboBox;
        if (!existing.isEmpty())
            mode->addItem("Keep existing keys", Keep);
        if (last > 0) {
            mode->addItem("A to B", Forward);
            mode->addItem("B to A", Reverse);
            if (last >= 2)
                mode->addItem("A to B to A", Return);
        }
        mode->addItem("Fixed mix", Fixed);
        timing->addWidget(mode, 1);
        auto *start = new QSpinBox;
        auto *end = new QSpinBox;
        start->setPrefix("Start frame  ");
        end->setPrefix("End frame  ");
        start->setRange(0, qMax(0, last - 1));
        end->setRange(qMin(1, last), last);
        end->setValue(last);
        if (existing.size() >= 2) {
            start->setValue(existing.firstKey());
            end->setValue(existing.lastKey());
        }
        auto *amount = new QSpinBox;
        amount->setRange(0, 100);
        amount->setValue(existing.size() == 1 ? qRound(100 * existing.first()) : 50);
        amount->setSuffix("% B");
        for (auto *spin : {start, end, amount})
            timing->addWidget(spin);
        auto *graph = new MorphGraph;
        graph->last = last;
        graph->setFixedHeight(76);
        root->addWidget(graph);
        auto *note = new QLabel;
        note->setWordWrap(true);
        root->addWidget(note);
        auto *buttons = new QDialogButtonBox(QDialogButtonBox::Cancel);
        auto *clear = buttons->addButton("Remove morph", QDialogButtonBox::DestructiveRole);
        clear->setEnabled(!clip.morph_shaders.isEmpty() || !existing.isEmpty());
        auto *apply = buttons->addButton("Apply", QDialogButtonBox::AcceptRole);
        auto *play = buttons->addButton("Apply && preview", QDialogButtonBox::ActionRole);
        root->addWidget(buttons);
        const auto update = [&] {
            const int direction = mode->currentData().toInt();
            const bool ramp = direction != Fixed && direction != Keep;
            start->setVisible(ramp);
            end->setVisible(ramp);
            amount->setVisible(direction == Fixed);
            const int lo = start->value(), hi = end->value();
            auto &curve = graph->curve;
            curve.clear();
            if (direction == Keep)
                curve = existing;
            else if (direction == Fixed)
                curve.insert(0, amount->value() / 100.0);
            else if (hi - lo >= (direction == Return ? 2 : 1)) {
                curve.insert(lo, direction == Reverse ? 1 : 0);
                if (direction == Return)
                    curve.insert((hi + lo) / 2, 1);
                curve.insert(hi, direction == Forward ? 1 : 0);
            }
            graph->update();
            const int row = chain->currentRow();
            up->setEnabled(row > 0);
            down->setEnabled(row >= 0 && row + 1 < chain->count());
            remove->setEnabled(row >= 0);
            bool missing = false;
            for (int i = 0; i < chain->count(); ++i)
                missing |= chain->item(i)->data(Qt::UserRole).toBool();
            bool ready = false;
            if (shaders.isEmpty())
                note->setText("Choose a compiled shader library in the clip inspector first.");
            else if (!chain->count())
                note->setText("Add a shader to chain B. Both chains process the same clip and share its audio and effect settings.");
            else if (missing)
                note->setText("Chain B contains missing shaders. Remove the highlighted passes or restore their library.");
            else if (curve.isEmpty())
                note->setText("Move the end frame later. A round trip needs at least three frames.");
            else {
                ready = true;
                note->setText(QString("Clip frames 0 to %1. Edit the Shader morph curve in Keyframes or Automation for precise control.").arg(last));
            }
            apply->setEnabled(ready);
            play->setEnabled(ready);
        };
        const auto filter = [&] {
            const auto query = search->text().trimmed();
            model->setStringList(query.isEmpty() ? shaders : shaders.filter(query, Qt::CaseInsensitive));
            matches->setCurrentIndex(model->index(0));
            add->setEnabled(model->rowCount() > 0);
        };
        QObject::connect(search, &QLineEdit::textChanged, &dialog, filter);
        QObject::connect(search, &QLineEdit::returnPressed, add, &QPushButton::click);
        QObject::connect(matches, &QListView::activated, add, &QPushButton::click);
        QObject::connect(add, &QPushButton::clicked, &dialog, [&] {
            if (!matches->currentIndex().isValid())
                return;
            chain->addItem(matches->currentIndex().data().toString());
            chain->setCurrentRow(chain->count() - 1);
            search->setFocus();
            search->selectAll();
        });
        QObject::connect(copy, &QPushButton::clicked, &dialog, [&] { populate(clip.shaders); });
        for (int delta : {-1, 1})
            QObject::connect(delta < 0 ? up : down, &QPushButton::clicked, &dialog, [&, delta] {
                const int row = chain->currentRow();
                chain->insertItem(row + delta, chain->takeItem(row));
                chain->setCurrentRow(row + delta);
                update();
            });
        QObject::connect(remove, &QPushButton::clicked, &dialog, [&] {
            delete chain->takeItem(chain->currentRow());
            update();
        });
        QObject::connect(chain, &QListWidget::currentRowChanged, &dialog, update);
        QObject::connect(mode, qOverload<int>(&QComboBox::currentIndexChanged), &dialog, update);
        for (auto *spin : {start, end, amount})
            QObject::connect(spin, qOverload<int>(&QSpinBox::valueChanged), &dialog, update);
        QObject::connect(buttons, &QDialogButtonBox::rejected, &dialog, &QDialog::reject);
        QObject::connect(clear, &QPushButton::clicked, &dialog, [&] {
            chain->clear();
            dialog.accept();
        });
        QObject::connect(apply, &QPushButton::clicked, &dialog, &QDialog::accept);
        QObject::connect(play, &QPushButton::clicked, &dialog, [&] {
            preview = true;
            dialog.accept();
        });
        populate(clip.morph_shaders);
        filter();
        update();
        if (dialog.exec() != QDialog::Accepted)
            return false;
        clip.morph_shaders.clear();
        for (int i = 0; i < chain->count(); ++i)
            clip.morph_shaders << chain->item(i)->text();
        if (clip.morph_shaders.isEmpty())
            clip.animation.curves.remove("morph");
        else
            clip.animation.curves["morph"] = graph->curve;
        return true;
    }
} // namespace acmxvk::timeline
