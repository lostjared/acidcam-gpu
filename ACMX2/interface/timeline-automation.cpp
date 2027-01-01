#include "timeline-automation.hpp"
#include <QtWidgets>
#include <algorithm>
#include <cmath>

namespace acmxvk::timeline {
    namespace {
        QString number(double value) { return QString::number(value, 'g', 6); }
    }

    AutomationLanes::AutomationLanes(const Project &edit, QWidget *parent) : QWidget(parent), project(edit) {
        setObjectName("automationLanes");
        setFocusPolicy(Qt::ClickFocus);
        setMouseTracking(true);
        setAttribute(Qt::WA_NoMousePropagation);
        rows = new QVBoxLayout(labels);
        rows->setSpacing(0);
        rows->setContentsMargins(0, 0, 0, 0);
        auto *bar = new QHBoxLayout(controls);
        bar->setContentsMargins(0, 0, 0, 0);
        picker = new QComboBox;
        picker->setEditable(true);
        picker->setInsertPolicy(QComboBox::NoInsert);
        picker->setFixedWidth(212);
        picker->setAccessibleName("Automation parameter");
        picker->completer()->setFilterMode(Qt::MatchContains);
        picker->completer()->setCaseSensitivity(Qt::CaseInsensitive);
        picker->lineEdit()->setClearButtonEnabled(true);
        picker->lineEdit()->setPlaceholderText("Find a parameter...");
        bar->addWidget(picker);
        auto *add_lane = new QPushButton(QIcon(":/icons/timeline/lane.png"), "+ Add lane");
        add_lane->setAutoDefault(false);
        bar->addWidget(add_lane);
        connect(add_lane, &QPushButton::clicked, this, [this] {
            const auto query = picker->currentText().trimmed();
            int index = picker->findText(query, Qt::MatchFixedString);
            if (index < 0 && !query.isEmpty())
                index = picker->findText(query, Qt::MatchContains);
            if (index < 0) {
                picker->setFocus();
                picker->showPopup();
                return;
            }
            picker->setCurrentIndex(index);
            add(index);
        });
        full_range = new QCheckBox("Full range");
        full_range->setToolTip("Use the full shader speed and Deep Dream strength ranges.");
        full_range->setStyleSheet("color:#dbe4ee;");
        bar->addWidget(full_range);
        connect(full_range, &QCheckBox::toggled, this, [this] { refresh(); });
        auto *help = new QLabel("Click to add a key. Drag to move it. Shift locks the frame. Right-click to remove.");
        help->setStyleSheet("color:#afc2d9;");
        help->setWordWrap(true);
        bar->addWidget(help, 1);
        controls->hide();
        labels->hide();
        hide();
    }

    void AutomationLanes::load_library() {
        QString error;
        parameters = keyframe_parameters(project, Clip{}, error);
        picker->clear();
        picker->setToolTip(error.isEmpty() ? "Type to find a parameter or shader uniform." : error);
        for (const auto &p : parameters)
            picker->addItem(p.title, p.name);
        for (int i = lanes.size() - 1; i >= 0; --i) {
            const int index = picker->findData(lanes[i].parameter.name);
            if (index < 0)
                remove(i);
            else
                lanes[i].parameter = parameters[index];
        }
    }

    void AutomationLanes::set_expanded(bool visible) {
        expanded = visible;
        controls->setVisible(visible);
        if (visible && lanes.isEmpty()) {
            int index = 0;
            const int current = project.at(head);
            if (current >= 0) {
                const auto &curves = project.clips[current].animation.curves;
                for (int i = 0; i < parameters.size(); ++i)
                    if (curves.contains(parameters[i].name)) {
                        index = i;
                        break;
                    }
            }
            picker->setCurrentIndex(index);
            add(index);
        } else {
            resize_lanes(visible);
        }
    }

    void AutomationLanes::add(int index) {
        const auto &p = parameters.at(index);
        for (const auto &lane : lanes) {
            if (lane.parameter.name == p.name) {
                QToolTip::showText(picker->mapToGlobal(QPoint(0, picker->height())), "This lane is already open.", picker);
                return;
            }
        }
        static const QColor colors[] = {QColor("#50d8c0"), QColor("#ffa962"), QColor("#8cafff"), QColor("#dca3ff")};
        const QColor color = colors[next_color++ % 4];
        auto *header = new QWidget;
        header->setFixedHeight(row_height);
        auto *column = new QVBoxLayout(header);
        column->setContentsMargins(5, 6, 2, 6);
        column->setSpacing(2);
        auto *top = new QHBoxLayout;
        column->addLayout(top);
        auto *name = new QLabel;
        name->setStyleSheet("color:" + color.name() + "; font-weight:bold;");
        name->setTextFormat(Qt::PlainText);
        name->setText(name->fontMetrics().elidedText(p.title, Qt::ElideMiddle, 148));
        name->setToolTip(p.title);
        top->addWidget(name, 1);
        auto *close = new QPushButton(QIcon(":/icons/timeline/cancel.png"), QString());
        close->setStyleSheet("padding:0;");
        close->setFixedSize(23, 23);
        close->setAutoDefault(false);
        close->setToolTip("Hide this lane and keep its keyframes.");
        close->setAccessibleName("Hide " + p.title);
        top->addWidget(close);
        auto *readout = new QLabel;
        readout->setStyleSheet("font-weight:bold; font-size:14px;");
        auto *limits = new QLabel;
        limits->setStyleSheet("color:#9caec4;");
        column->addWidget(readout);
        column->addWidget(limits);
        rows->addWidget(header);
        lanes.append(Lane{p, {}, color, header, limits, readout});
        connect(close, &QPushButton::clicked, this, [this, header] { remove(rows->indexOf(header)); });
        resize_lanes(true);
    }

    void AutomationLanes::remove(int index) {
        const auto lane = lanes.takeAt(index);
        rows->removeWidget(lane.header);
        lane.header->hide();
        lane.header->deleteLater();
        resize_lanes(false);
    }

    void AutomationLanes::resize_lanes(bool reveal) {
        const int h = expanded ? row_height * lanes.size() : 0;
        setFixedHeight(h);
        labels->setFixedHeight(h);
        labels->setVisible(h > 0);
        setVisible(h > 0);
        refresh();
        layout_changed(reveal);
    }

    void AutomationLanes::refresh() {
        cancel_drag();
        if (!expanded)
            return;
        for (auto &lane : lanes) {
            lane.range = lane_range(lane.parameter, project, full_range->isChecked());
            lane.limits->setText(number(lane.range.low) + "  to  " + number(lane.range.high));
        }
        readouts();
        update();
    }

    void AutomationLanes::set_view(int frame, double pixels_per_frame) {
        if (scale != pixels_per_frame)
            cancel_drag();
        scale = pixels_per_frame;
        head = frame;
        if (expanded) {
            readouts();
            update();
        }
    }

    void AutomationLanes::readouts() {
        const int index = project.at(head);
        const int local = index < 0 ? 0 : head - project.start(index);
        for (int i = 0; i < lanes.size(); ++i) {
            auto &lane = lanes[i];
            if (moving.lane == i) {
                lane.readout->setText(number(moving.value) + "  /  F" + QString::number(moving.frame));
            } else if (index >= 0) {
                const auto &clip = project.clips[index];
                const auto curve = clip.animation.curves.constFind(lane.parameter.name);
                const bool base = curve == clip.animation.curves.cend();
                lane.readout->setText(number(base ? lane.parameter.default_value(project, clip) : sample(*curve, local)) + (base ? "   default" : ""));
            } else {
                lane.readout->clear();
            }
        }
    }

    double AutomationLanes::ordinate(int lane, double value) const {
        return lane * row_height + margin + (1 - lanes[lane].range.fraction(value)) * (row_height - 2 * margin);
    }

    double AutomationLanes::value_at(int lane, int y) const {
        const double f = 1 - double(y - lane * row_height - margin) / (row_height - 2 * margin);
        const auto &range = lanes[lane].range;
        const double v = range.value(f);
        if (f <= 0 || f >= 1)
            return v;
        const auto &p = lanes[lane].parameter;
        if (p.name.startsWith("uniform."))
            return std::clamp(p.minimum + std::round((v - p.minimum) / p.step) * p.step, range.low, range.high);
        const double precision = p.name == "dream_strength" ? 10000 : 100;
        return std::clamp(std::round(v * precision) / precision, range.low, range.high);
    }

    AutomationLanes::Point AutomationLanes::locate(QPoint pos) const {
        Point result;
        if (!rect().contains(pos) || project.clips.isEmpty())
            return result;
        const int lane = pos.y() / row_height;
        const int absolute = int(pos.x() / scale);
        // The handle at a cut straddles both clips. Pick the closest visible
        // point first, then use the clip under the cursor for a new key.
        double best = 7;
        int start = 0;
        for (int i = 0; i < project.clips.size(); ++i) {
            const auto &clip = project.clips[i];
            const int end = start + clip.frames();
            if (start * scale > pos.x() + 7)
                break;
            if (end * scale >= pos.x() - 7) {
                const auto curve = clip.animation.curves.constFind(lanes[lane].parameter.name);
                if (curve != clip.animation.curves.cend()) {
                    for (auto key = curve->lowerBound(int((pos.x() - 7) / scale) - start); key != curve->cend(); ++key) {
                        const double x = (start + key.key()) * scale;
                        if (x > pos.x() + 7)
                            break;
                        const double d = std::hypot(x - pos.x(), ordinate(lane, key.value()) - pos.y());
                        if (d < best) {
                            best = d;
                            result = {lane, i, start, key.key(), key.value(), true};
                        }
                    }
                }
                if (!result.existing && absolute >= start && absolute < end)
                    result = {lane, i, start, absolute - start, value_at(lane, pos.y()), false};
            }
            start += clip.span();
        }
        return result;
    }

    void AutomationLanes::mousePressEvent(QMouseEvent *event) {
        if (anchor.lane >= 0 || (event->button() != Qt::LeftButton && event->button() != Qt::RightButton))
            return;
        const Point hit = locate(event->pos());
        if (hit.lane < 0 || (event->button() == Qt::RightButton && !hit.existing))
            return;
        begin_edit();
        const auto &name = lanes[hit.lane].parameter.name;
        draft = project.clips[hit.clip].animation.curves.value(name);
        if (event->button() == Qt::RightButton) {
            draft.remove(hit.frame);
            commit(hit.clip, hit.frame, name, draft);
            return;
        }
        anchor = moving = hit;
        press = event->pos();
        draft.insert(hit.frame, hit.value);
        readouts();
        update();
    }

    void AutomationLanes::mouseMoveEvent(QMouseEvent *event) {
        if (anchor.lane < 0) {
            const Point hit = locate(event->pos());
            setCursor(hit.existing ? Qt::SizeAllCursor : Qt::CrossCursor);
            if (hit.lane >= 0)
                setToolTip(QString("%1   /   Clip %2   /   Frame %3   /   %4").arg(lanes[hit.lane].parameter.title).arg(hit.clip + 1).arg(hit.frame).arg(number(hit.value)));
            else
                setToolTip({});
            return;
        }
        const auto &clip = project.clips[anchor.clip];
        const auto original = clip.animation.curves.value(lanes[anchor.lane].parameter.name);
        const QPoint delta = event->pos() - press;
        const int shift = event->modifiers().testFlag(Qt::ShiftModifier) ? 0 : qRound(delta.x() / scale);
        draft.remove(moving.frame);
        moving.frame = constrain_key(original, anchor.frame, anchor.frame + shift, clip.frames());
        moving.value = delta.y() ? value_at(anchor.lane, qRound(ordinate(anchor.lane, anchor.value)) + delta.y()) : anchor.value;
        draft.insert(moving.frame, moving.value);
        readouts();
        update();
    }

    void AutomationLanes::mouseReleaseEvent(QMouseEvent *event) {
        if (anchor.lane < 0 || event->button() != Qt::LeftButton)
            return;
        mouseMoveEvent(event);
        const Point end = moving;
        const auto curve = draft;
        cancel_drag();
        commit(end.clip, end.frame, lanes[end.lane].parameter.name, curve);
    }

    void AutomationLanes::cancel_drag() {
        if (anchor.lane < 0)
            return;
        anchor = moving = {};
        draft.clear();
        readouts();
        update();
    }

    void AutomationLanes::keyPressEvent(QKeyEvent *event) {
        if (event->key() == Qt::Key_Escape && anchor.lane >= 0)
            cancel_drag();
        else
            QWidget::keyPressEvent(event);
    }

    void AutomationLanes::focusOutEvent(QFocusEvent *event) {
        cancel_drag();
        QWidget::focusOutEvent(event);
    }

    void AutomationLanes::paintEvent(QPaintEvent *event) {
        QPainter painter(this);
        painter.fillRect(event->rect(), QColor("#111722"));
        painter.setRenderHint(QPainter::Antialiasing);
        for (int i = 0; i < lanes.size(); ++i) {
            const auto &lane = lanes[i];
            const int top = i * row_height;
            if (top > event->rect().bottom() || top + row_height < event->rect().top())
                continue;
            int start = 0;
            for (int j = 0; j < project.clips.size(); ++j) {
                const auto &clip = project.clips[j];
                const int first = start;
                start += clip.span();
                const double left = first * scale, right = (first + clip.frames()) * scale;
                if (left > event->rect().right() + 6)
                    break;
                if (right < event->rect().left() - 6)
                    continue;
                const QRectF box(left, top + 1, right - left, row_height - 2);
                // Leave the outgoing curve and its editable handles visible
                // through the overlap with the new clip.
                const int overlap = j ? project.clips[j - 1].transition.frames : 0;
                painter.fillRect(box.adjusted(overlap * scale, 0, 0, 0), QColor(head >= first && head < start ? "#1c293a" : "#161e2b"));
                if (overlap)
                    painter.fillRect(QRectF(left, top + 1, overlap * scale, row_height - 2), QColor(255, 175, 90, 28));
                painter.setPen(QColor("#394960"));
                painter.drawLine(box.topLeft(), box.bottomLeft());
                painter.setPen(QColor("#2d3b4d"));
                for (int grid = 0; grid <= 4; ++grid) {
                    const double y = top + margin + (row_height - 2 * margin) * grid / 4.0;
                    painter.drawLine(QPointF(left, y), QPointF(right, y));
                }
                const bool active = moving.lane == i && moving.clip == j;
                const Curve curve = active ? draft : clip.animation.curves.value(lane.parameter.name);
                if (curve.isEmpty()) {
                    const double y = ordinate(i, lane.parameter.default_value(project, clip));
                    painter.setPen(QPen(lane.color.darker(150), 1.5, Qt::DashLine));
                    painter.drawLine(QPointF(left, y), QPointF(right, y));
                    continue;
                }
                QPolygonF line;
                line << QPointF(left, ordinate(i, curve.first()));
                for (auto key = curve.cbegin(); key != curve.cend(); ++key)
                    line << QPointF((first + key.key()) * scale, ordinate(i, key.value()));
                line << QPointF(right, ordinate(i, curve.last()));
                QPolygonF area = line;
                area << box.bottomRight() << box.bottomLeft();
                QColor tint = lane.color;
                tint.setAlpha(24);
                painter.setBrush(tint);
                painter.setPen(Qt::NoPen);
                painter.drawPolygon(area);
                painter.setPen(QPen(lane.color, 2));
                painter.drawPolyline(line);
                painter.setPen(QPen(QColor("#101720"), 1.5));
                painter.setBrush(lane.color);
                for (int n = 1; n < line.size() - 1; ++n)
                    painter.drawEllipse(line.at(n), 4.5, 4.5);
            }
        }
        const auto &markers = project.beat_markers;
        painter.setPen(QPen(project.peak_markers ? QColor(243, 154, 222, 110) : QColor(255, 206, 100, 110), 1, Qt::DashLine));
        auto marker = std::lower_bound(markers.cbegin(), markers.cend(), event->rect().left() / scale);
        while (marker != markers.cend() && *marker * scale <= event->rect().right()) {
            const double x = *marker * scale;
            painter.drawLine(QPointF(x, 0), QPointF(x, height()));
            ++marker;
            if (marker != markers.cend() && *marker * scale < x + 5)
                marker = std::lower_bound(marker, markers.cend(), (x + 5) / scale);
        }
        if (!project.clips.isEmpty()) {
            painter.setPen(QPen(QColor("#ff635d"), 1.5));
            painter.drawLine(QPointF(head * scale, 0), QPointF(head * scale, height()));
        }
        if (moving.lane >= 0) {
            painter.setBrush(Qt::white);
            painter.setPen(QPen(lanes[moving.lane].color, 2));
            painter.drawEllipse(QPointF((moving.start + moving.frame) * scale, ordinate(moving.lane, moving.value)), 6, 6);
        }
    }
} // namespace acmxvk::timeline
