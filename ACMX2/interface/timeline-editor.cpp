#include "timeline-editor.hpp"
#include "deep-dream-settings.hpp"
#include "shader-manifest.hpp"
#include "timeline-automation.hpp"
#include "timeline-playback.hpp"
#include "timeline-preview.hpp"
#include "timeline-queue-dialog.hpp"
#include "timeline-recovery.hpp"
#include "timeline-relink.hpp"
#include "timeline-shortcuts.hpp"
#include "timeline-waveform.hpp"
#include "timeline-workspace.hpp"
#include <QtConcurrent>
#include <QtWidgets>
#include <algorithm>
#include <cmath>
#include <memory>
#include <optional>

namespace acmxvk::timeline {
    QLineEdit *shader_search_box(QListView *results) {
        class Search : public QLineEdit {
            QListView *results;

          public:
            explicit Search(QListView *view) : results(view) {
                setClearButtonEnabled(true);
                setToolTip("Use Up and Down to select a match, Enter to add it, and Esc to clear the search.");
            }

          protected:
            void keyPressEvent(QKeyEvent *event) override {
                const int key = event->key();
                if (key == Qt::Key_Escape && !text().isEmpty()) {
                    clear();
                    return;
                }
                if (key == Qt::Key_Up || key == Qt::Key_Down) {
                    auto *model = results->model();
                    if (model && model->rowCount()) {
                        const int row = results->currentIndex().row() + (key == Qt::Key_Up ? -1 : 1);
                        results->setCurrentIndex(model->index(qBound(0, row, model->rowCount() - 1), 0));
                    }
                    return;
                }
                QLineEdit::keyPressEvent(event);
                // Keep Enter from also activating the dialog's default button.
                if (key == Qt::Key_Return || key == Qt::Key_Enter)
                    event->accept();
            }
        };
        return new Search(results);
    }

    namespace {
        QString basename(const QString &path) { return QFileInfo(path).fileName(); }

        QString effects(const Clip &clip) {
            QStringList names;
            if (clip.mask.active())
                names << "Mask";
            if (!clip.dnn.isEmpty())
                names << clip.dnn.toUpper();
            if (clip.dream.enabled && !clip.dream.gpu_filter_first)
                names << "Dream " + clip.dream.layer;
            if (!clip.gpu.isEmpty())
                names << "GPU " + clip.gpu;
            if (clip.dream.enabled && clip.dream.gpu_filter_first)
                names << "Dream " + clip.dream.layer;
            for (const auto &shader : clip.shaders)
                names << QFileInfo(shader).completeBaseName();
            if (clip.morphing()) {
                QStringList target;
                for (const auto &shader : clip.morph_shaders)
                    target << QFileInfo(shader).completeBaseName();
                return "Morph   " + (names.isEmpty() ? "Original" : names.join(" > ")) + "   /   " + target.join(" > ");
            }
            return names.isEmpty() ? "Original" : names.join("  >  ");
        }

        class LaneScroll : public QScrollArea {
          public:
            QSize sizeHint() const override { return QSize(420, widget() ? std::min(460, widget()->height() + 26) : 220); }
            void follow(int x) { ensureVisible(x, verticalScrollBar()->value() + viewport()->height() / 2, 20, 0); }
        };

        class Tracks : public QWidget {
            // Pin the ruler to the viewport while audio and automation scroll
            // underneath. Local pointer coordinates still use the track scale.
            class Ruler : public QWidget {
                Tracks &tracks;
                bool label_press = false;

              public:
                explicit Ruler(Tracks &owner) : QWidget(&owner), tracks(owner) {
                    setFixedHeight(31);
                    setMouseTracking(true);
                    setObjectName("timelineRuler");
                    setToolTip("Shift-drag or use I and O to select a range. Ctrl+M adds a marker. Ctrl+Shift+M names the range.");
                }
                void paintEvent(QPaintEvent *event) override { tracks.paint_ruler(event); }
                void mousePressEvent(QMouseEvent *event) override {
                    tracks.setFocus(Qt::MouseFocusReason);
                    const int index = tracks.mark_at(event->pos());
                    label_press = index >= 0 && event->button() == Qt::LeftButton && !(event->modifiers() & Qt::ShiftModifier);
                    if (label_press)
                        tracks.activate_mark(index, false);
                    else
                        tracks.mousePressEvent(event);
                }
                void mouseDoubleClickEvent(QMouseEvent *event) override {
                    const int index = tracks.mark_at(event->pos());
                    if (index >= 0 && event->button() == Qt::LeftButton)
                        tracks.activate_mark(index, true);
                }
                void mouseMoveEvent(QMouseEvent *event) override {
                    if (!event->buttons()) {
                        const int index = tracks.mark_at(event->pos());
                        setCursor(index >= 0 ? Qt::PointingHandCursor : Qt::ArrowCursor);
                        if (index >= 0) {
                            const auto &mark = tracks.project.marks[index];
                            QString text = mark.name.toHtmlEscaped() + "<br>" + timecode(mark.first, tracks.project.fps);
                            if (mark.region())
                                text += " to " + timecode(mark.end, tracks.project.fps) + " (Out excluded)";
                            setToolTip("<qt>" + text + "<br>Click to select. Double-click to edit.</qt>");
                            return;
                        }
                        setToolTip("Shift-drag or use I and O to select a range. Ctrl+M adds a marker. Ctrl+Shift+M names the range.");
                    }
                    if (!label_press)
                        tracks.mouseMoveEvent(event);
                }
                void mouseReleaseEvent(QMouseEvent *event) override {
                    if (!label_press)
                        tracks.mouseReleaseEvent(event);
                    label_press = false;
                }
            };

          public:
            const Project &project;
            AutomationLanes *automation = new AutomationLanes(project, this);
            QWidget *ruler = new Ruler(*this);
            QHash<QString, QPixmap> thumbnails;
            WaveformCache waveforms;
            PreviewCache previews;
            static constexpr int audio_top = 132;
            static constexpr int audio_height = 64;
            static constexpr int extra_top = audio_top + audio_height;
            static constexpr int extra_height = 52;
            static constexpr int adjustment_row = 36;
            int head = 0;
            int selected = -1;
            int range_first = 0;
            int range_end = 0;
            bool pinned_range = false;
            double scale = 1;
            std::function<void(int)> seek;
            std::function<void(int, bool)> activate_mark;
            std::function<void()> begin_trim;
            std::function<void(const Trim &)> commit_trim;
            bool snapping = true;
            std::function<void(int, int)> move_clip;
            std::function<void(int, int, int)> move_video;
            std::function<void(int)> edit_video;
            std::function<void(int)> edit_adjustment;
            std::function<void(int, int)> move_adjustment;
            std::function<void(int, int, int)> move_audio;
            std::function<void(int)> edit_audio;
            std::function<void(int)> edit_join;

            explicit Tracks(const Project &edit) : project(edit) {
                setFocusPolicy(Qt::ClickFocus);
                setFixedHeight(audio_top + audio_height);
                connect(&waveforms, &WaveformCache::changed, this, [this] { update(0, audio_top + video_height(), width(), height() - audio_top - video_height()); });
                setMouseTracking(true);
                setToolTip("Drag the ruler or A1 to scrub. Drag a clip edge to trim or its center to move.");
            }

            int adjustment_height() const { return int(project.adjustments.size()) * adjustment_row; }
            int video_height() const { return ruler->height() - 31 + adjustment_height() + (project.video_clips.isEmpty() ? 0 : 2 * extra_height); }

            void layout_marks() {
                const auto &marks = project.marks;
                const bool points = std::any_of(marks.cbegin(), marks.cend(), [](const TimelineMark &m) { return !m.region(); });
                const bool regions = std::any_of(marks.cbegin(), marks.cend(), [](const TimelineMark &m) { return m.region(); });
                region_top = 31 + (points ? 23 : 0);
                ruler->setFixedHeight(region_top + (regions ? 23 : 0));
            }

            void fit(int width, int zoom) {
                scale = double(std::max(1, width - 10)) * zoom / (100.0 * std::max(1, project.frames()));
                setFixedWidth(std::max(width, qRound(project.frames() * scale) + 10));
                ruler->setFixedWidth(this->width());
                mark_boxes.clear();
                for (const auto &mark : project.marks) {
                    const int x = qRound(mark.first * scale);
                    if (mark.region())
                        mark_boxes.append(QRect(x, region_top + 1, std::max(4, qRound(mark.end * scale) - x), 21));
                    else {
                        const int w = std::min(170, ruler->fontMetrics().horizontalAdvance(mark.name) + 16);
                        mark_boxes.append(QRect(std::max(0, std::min(x, this->width() - w)), 32, w, 21));
                    }
                }
                ruler->update();
                automation->setFixedWidth(this->width());
                automation->set_view(head, scale);
                update();
            }

            bool cancel_trim() {
                const bool active = trim.has_value();
                trim.reset();
                hover = {};
                unsetCursor();
                ruler->update();
                update();
                return active;
            }

          private:
            int region_top = 31;
            QVector<QRect> mark_boxes;
            int mark_at(QPoint point) const {
                for (int i = int(mark_boxes.size()) - 1; i >= 0; --i)
                    if (mark_boxes[i].contains(point))
                        return i;
                return -1;
            }
            struct Handle {
                TrimTrack track = TrimTrack::Sequence;
                int index = -1;
                bool left = false;
                int x = 0, top = 0, height = 0;
            };
            Handle hover;
            std::optional<Trim> trim;
            int press_x = 0;
            bool trimming = false;
            int drag = -1;
            int range_anchor = -1;
            int target = -1;
            int audio_drag = -1;
            int video_drag = -1;
            int adjustment_drag = -1;
            int grab_offset = 0;
            int drop_frame = 0;
            int drop_lane = 2;
            void mark_range(int pos) {
                pinned_range = false;
                range_first = std::min(range_anchor, pos);
                range_end = std::max(range_anchor, pos) + 1;
                ruler->update();
                update();
            }
            int adjustment_at(int y) const {
                const int offset = y - ruler->height();
                return offset >= 0 && offset < adjustment_height() ? int(project.adjustments.size()) - 1 - offset / adjustment_row : -1;
            }
            int video_lane(int y) const {
                const int top = ruler->height() + adjustment_height();
                return y >= top && y < 31 + video_height() ? 3 - (y - top) / extra_height : -1;
            }
            int video_at(int pos, int lane) const {
                if (lane >= 2)
                    for (int i = 0; i < project.video_clips.size(); ++i) {
                        const auto &c = project.video_clips[i];
                        if (c.lane == lane && c.overlaps(pos, pos + 1))
                            return i;
                    }
                return -1;
            }
            int lane_at(int y) const { return y < extra_top ? -1 : 2 + (y - extra_top) / extra_height; }
            int audio_at(int pos, int lane) const {
                for (int i = 0; i < project.audio_clips.size(); ++i) {
                    const auto &c = project.audio_clips[i];
                    if (c.lane == lane && c.overlaps(pos, pos + 1))
                        return i;
                }
                return -1;
            }
            int frame(int x) const { return qBound(0, int(x / scale), std::max(0, project.frames() - 1)); }

            Handle edge_at(QPoint point) const {
                const int x = point.x(), row = point.y();
                if (row < ruler->height() || project.clips.isEmpty())
                    return {};
                const int total = project.frames();
                const int y = row - video_height();
                Handle result;
                int nearest = 5;
                // Match the rounded pixel boundaries used for painting. Prefer
                // the side under the pointer at shared cuts, but allow a few
                // extra pixels in gaps. Keep a center for moving short clips.
                const auto hit = [&](TrimTrack track, int index, int first, int end, int top, int height) {
                    if (first >= total)
                        return;
                    const int a = qRound(first * scale);
                    const int b = qRound(std::min(end, total) * scale);
                    const int distance = std::max({0, a - x, x - b + 1});
                    if (distance >= nearest || a >= b)
                        return;
                    nearest = distance;
                    const int grip = qBound(1, (b - a) / 3, 7);
                    const bool left = x < a + grip;
                    if (left || x >= b - grip)
                        result = {track, index, left, left ? a : b, top, height};
                    else
                        result = {};
                };
                if (const int i = adjustment_at(row); i >= 0) {
                    const auto &c = project.adjustments[i].effects;
                    hit(TrimTrack::Adjustment, i, c.in, c.out, ruler->height() + adjustment_height() - (i + 1) * adjustment_row, adjustment_row - 4);
                } else if (const int lane = video_lane(row); lane >= 2) {
                    for (int i = 0; i < project.video_clips.size(); ++i) {
                        const auto &c = project.video_clips[i];
                        if (c.lane == lane)
                            hit(TrimTrack::Video, i, c.start, c.end(), ruler->height() + adjustment_height() + (3 - lane) * extra_height, extra_height - 4);
                    }
                } else if (y >= extra_top) {
                    for (int i = 0; i < project.audio_clips.size(); ++i) {
                        const auto &c = project.audio_clips[i];
                        if (c.lane == lane_at(y))
                            hit(TrimTrack::Audio, i, c.start, c.end(), video_height() + extra_top + (c.lane - 2) * extra_height, extra_height - 4);
                    }
                } else if (y >= 31 && y < audio_top) {
                    int first = 0;
                    for (int i = 0; i < project.clips.size() && nearest > 0; ++i) {
                        const int end = first + project.clips[i].span();
                        hit(TrimTrack::Sequence, i, first, end, video_height() + 31, extra_top - 35);
                        first = end;
                    }
                }
                return result;
            }
            void update_trim(QMouseEvent *event) {
                const int dx = event->pos().x() - press_x;
                if (!trimming && std::abs(dx) < 2)
                    return;
                trimming = true;
                const bool snap = snapping && !(event->modifiers() & Qt::AltModifier);
                const int base = std::min(project.frames(), trim->origin);
                // An independent track can extend past the visible sequence.
                // A drag back into view trims off its hidden tail too.
                if (dx == 0 || (base < trim->origin && dx > 0))
                    trim->move(project, trim->origin, 0);
                else
                    trim->move(project, base + dx / scale, snap ? 8.0 / scale : 0);
                ruler->update();
                update();
            }

            void leaveEvent(QEvent *event) override {
                if (!trim) {
                    hover = {};
                    unsetCursor();
                    update();
                }
                QWidget::leaveEvent(event);
            }

            int marker_at(const QPoint &point) const {
                const auto &markers = project.beat_markers;
                if (markers.isEmpty() || point.y() >= 31)
                    return -1;
                const double pos = point.x() / scale;
                auto it = std::lower_bound(markers.cbegin(), markers.cend(), pos);
                if (it != markers.cbegin() && (it == markers.cend() || pos - *(it - 1) < *it - pos))
                    --it;
                return std::abs(*it * scale - point.x()) <= 5 ? *it : -1;
            }

            void mousePressEvent(QMouseEvent *event) override {
                if (event->button() != Qt::LeftButton || project.clips.isEmpty())
                    return;
                setFocus(Qt::MouseFocusReason);
                const int pos = frame(event->pos().x());
                const int y = event->pos().y() - video_height();
                if (event->pos().y() < ruler->height() && event->modifiers().testFlag(Qt::ShiftModifier)) {
                    range_anchor = pos;
                    mark_range(pos);
                    seek(pos);
                    return;
                }
                if (!pinned_range)
                    range_first = range_end = 0;
                ruler->update();
                hover = edge_at(event->pos());
                if (hover.index >= 0) {
                    begin_trim();
                    trim.emplace(project, hover.track, hover.index, hover.left);
                    press_x = event->pos().x();
                    trimming = false;
                    setCursor(Qt::SizeHorCursor);
                    update();
                    return;
                }
                const int layer = adjustment_at(event->pos().y());
                if (layer >= 0 && project.adjustments[layer].overlaps(pos, pos + 1)) {
                    adjustment_drag = layer;
                    drop_frame = project.adjustments[layer].effects.in;
                    grab_offset = pos - drop_frame;
                }
                video_drag = video_at(pos, video_lane(event->pos().y()));
                if (video_drag >= 0) {
                    drop_frame = project.video_clips[video_drag].start;
                    drop_lane = project.video_clips[video_drag].lane;
                    grab_offset = pos - drop_frame;
                }
                audio_drag = audio_at(pos, lane_at(y));
                if (audio_drag >= 0) {
                    drop_frame = project.audio_clips[audio_drag].start;
                    drop_lane = lane_at(y);
                    grab_offset = pos - drop_frame;
                }
                drag = y >= 31 && y < audio_top ? project.at(pos) : -1;
                const int marker = marker_at(event->pos());
                seek(marker < 0 ? pos : marker);
            }

            void mouseDoubleClickEvent(QMouseEvent *event) override {
                const int y = event->pos().y() - video_height();
                const int lane = lane_at(y);
                const int pos = frame(event->pos().x());
                const int video = video_lane(event->pos().y());
                const int layer = adjustment_at(event->pos().y());
                if (layer >= 0 && event->button() == Qt::LeftButton) {
                    adjustment_drag = -1;
                    edit_adjustment(layer);
                    return;
                }
                if (video >= 2 && event->button() == Qt::LeftButton) {
                    video_drag = -1;
                    edit_video(video_at(pos, video));
                    return;
                }
                const int i = project.at(pos);
                if (event->button() == Qt::LeftButton && y >= 31 && y < audio_top &&
                    i > 0 && pos - project.start(i) < project.clips[i - 1].transition.frames) {
                    drag = target = -1;
                    edit_join(i - 1);
                    return;
                }
                if (lane >= 2 && event->button() == Qt::LeftButton) {
                    audio_drag = -1;
                    edit_audio(audio_at(frame(event->pos().x()), lane));
                }
            }

            void mouseMoveEvent(QMouseEvent *event) override {
                if (trim) {
                    if (event->buttons() & Qt::LeftButton)
                        update_trim(event);
                    return;
                }
                const int pos = frame(event->pos().x());
                const int y = event->pos().y() - video_height();
                const int video = video_lane(event->pos().y());
                if (event->buttons() & Qt::LeftButton) {
                    if (range_anchor >= 0)
                        mark_range(pos);
                    else if (adjustment_drag >= 0 && adjustment_drag < project.adjustments.size()) {
                        drop_frame = qBound(0, pos - grab_offset, 86400 * project.fps - project.adjustments[adjustment_drag].effects.frames());
                        update();
                    } else if (video_drag >= 0 && video_drag < project.video_clips.size()) {
                        drop_frame = std::max(0, pos - grab_offset);
                        if (video >= 2)
                            drop_lane = video;
                        update();
                    } else if (audio_drag >= 0 && audio_drag < project.audio_clips.size()) {
                        drop_frame = std::max(0, pos - grab_offset);
                        drop_lane = qBound(2, lane_at(y), 3);
                        update();
                    } else if (drag < 0)
                        seek(pos);
                    else {
                        target = project.at(pos);
                        update();
                    }
                } else {
                    const bool had_handle = hover.index >= 0;
                    hover = edge_at(event->pos());
                    if (had_handle || hover.index >= 0)
                        update();
                    if (hover.index >= 0) {
                        setCursor(Qt::SizeHorCursor);
                        setToolTip(hover.track == TrimTrack::Sequence
                            ? "Drag to trim V1 and linked A1. Later clips shift. Hold Alt to ignore snapping."
                            : "Drag to trim. The opposite edge stays fixed. Hold Alt to ignore snapping.");
                        return;
                    }
                    unsetCursor();
                    const int marker = marker_at(event->pos());
                    if (marker >= 0) {
                        setToolTip((project.peak_markers ? "Peak  " : "Beat  ") + timecode(marker, project.fps) + "\nClick to move the playhead here.");
                        return;
                    }
                    const int i = project.at(pos);
                    if (i >= 0) {
                        const auto &c = project.clips[i];
                        const int layer = adjustment_at(event->pos().y());
                        if (layer >= 0) {
                            setToolTip(effects(project.adjustments[layer].effects) + "\nDrag to move. Double-click to edit the adjustment.");
                        } else if (video >= 2) {
                            const int index = video_at(pos, video);
                            setToolTip(index < 0 ? "Double-click to open Video tracks." : basename(project.media[project.video_clips[index].source].path) + "\nDrag to move. Double-click to trim or blend.");
                        } else if (y >= extra_top) {
                            const int index = audio_at(pos, lane_at(y));
                            setToolTip(index < 0 ? "Double-click to open Audio tracks." : basename(project.audio_clips[index].path) + "\nDrag to move. Double-click to trim, fade or mix.");
                        } else if (y >= audio_top) {
                            const auto track = soundtrack(project, c, project.start(i));
                            const QString label = track.path.isEmpty() ? "Silent" : basename(track.path);
                            setToolTip(timecode(pos, project.fps) + "  " + label + "\nDrag here to scrub the timeline.");
                        } else if (i && pos - project.start(i) < project.clips[i - 1].transition.frames) {
                            const auto &t = project.clips[i - 1].transition;
                            setToolTip(t.label() + QString("  /  %1 frames\nDouble-click to edit the transition.").arg(t.frames));
                        } else {
                            const QString speed = c.timing.active() ? "\n" + c.timing.label() : QString();
                            setToolTip(timecode(pos, project.fps) + "  " + basename(project.media[c.source].path) + speed + "\n" + effects(c));
                        }
                    }
                }
            }

            void mouseReleaseEvent(QMouseEvent *event) override {
                if (event->button() != Qt::LeftButton)
                    return;
                if (trim) {
                    update_trim(event);
                    const auto edit = *trim;
                    cancel_trim();
                    if (edit.position != edit.origin)
                        commit_trim(edit);
                    else if (!trimming)
                        seek(frame(press_x));
                    return;
                }
                if (range_anchor >= 0) {
                    mark_range(frame(event->pos().x()));
                    range_anchor = -1;
                    seek(range_first);
                    return;
                }
                if (adjustment_drag >= 0 && adjustment_drag < project.adjustments.size())
                    move_adjustment(adjustment_drag, drop_frame);
                adjustment_drag = -1;
                if (video_drag >= 0 && video_drag < project.video_clips.size())
                    move_video(video_drag, drop_frame, drop_lane);
                video_drag = -1;
                if (audio_drag >= 0 && audio_drag < project.audio_clips.size())
                    move_audio(audio_drag, drop_frame, drop_lane);
                audio_drag = -1;
                if (drag >= 0 && target >= 0 && target != drag)
                    move_clip(drag, target);
                drag = target = -1;
                update();
            }

            void draw_waveform(QPainter &p, const QRect &visible, int x, int w, int start, int end, const Soundtrack &track, const WaveformCache::Entry *entry, const AudioClip *clip = nullptr, const Clip *source = nullptr) const {
                const int top = clip ? extra_top + (clip->lane - 2) * extra_height + 20 : audio_top + 22;
                const int half = clip ? 14 : 18;
                const int mid = top + half;
                const bool audible = !track.path.isEmpty() && (!clip || (!clip->mute && clip->gain && project.output.audio != "none"));
                p.fillRect(x, top, w, 2 * half, audible ? QColor("#103c35") : QColor("#1d252d"));
                p.setPen(audible ? QColor("#438779") : QColor("#465160"));
                p.drawLine(x, mid, x + w - 1, mid);
                if (!entry || entry->failed)
                    return;
                const int left = std::max(x, visible.left());
                const int right = std::min(x + w, visible.right() + 1);
                const int per_frame = Waveform::rate / project.fps;
                const qint64 offset = qint64(track.first) * per_frame;
                // Include peaks at both clip edges, even when the separator
                // leaves only one drawable column for a short clip.
                const auto sample = [&](int pixel) {
                    const double local = pixel == x ? 0.0 : pixel == x + w ? double(end - start) : pixel / scale - start;
                    if (!source)
                        return offset + qint64(local * per_frame);
                    const auto &t = source->timing;
                    const int a = source->in * 100 + t.low, b = source->out * 100 - t.high;
                    const double ticks = qBound(0.0, local * t.percent, double(b - a));
                    return qint64((t.reverse ? b - ticks : a + ticks) * per_frame / 100);
                };
                p.setPen(audible ? QColor("#62dfbe") : QColor("#758493"));
                for (int pixel = left; pixel < right; ++pixel) {
                    const auto a = sample(pixel), b = sample(pixel + 1);
                    const auto first = std::min(a, b);
                    const int level = entry->waveform.peak(first, std::max(first + 1, std::max(a, b)), track.loop && entry->ready);
                    if (level) {
                        double gain = (clip ? clip->gain : project.source_gain) / 100.0;
                        if (clip) {
                            const double pos = std::max(0.0, pixel / scale - start);
                            if (clip->fade_in && pos < clip->fade_in)
                                gain *= pos / clip->fade_in;
                            if (clip->fade_out && pos > clip->frames() - clip->fade_out)
                                gain *= std::max(0.0, (clip->frames() - pos) / clip->fade_out);
                        }
                        const int h = qBound(0, qRound(level * (half - 1) * std::sqrt(gain) / 255), half - 1);
                        p.drawLine(pixel, mid - h, pixel, mid + h);
                    }
                }
            }

            void paintEvent(QPaintEvent *event) override {
                QPainter p(this);
                p.fillRect(rect(), QColor("#12161d"));
                p.setFont(QFontDatabase::systemFont(QFontDatabase::FixedFont));
                if (project.clips.isEmpty()) {
                    p.setPen(QColor("#adb9c6"));
                    p.drawText(rect(), Qt::AlignCenter, "Drop videos or images here to begin");
                    return;
                }

                draw_video(p, event->rect());
                p.save();
                p.translate(0, video_height());
                int start = 0;
                const QColor colors[] = {QColor("#245681"), QColor("#206065"), QColor("#5a467f"), QColor("#80434a"), QColor("#426239")};
                for (int i = 0; i < project.clips.size(); ++i) {
                    const Clip &c = project.clips[i];
                    const Media &m = project.media[c.source];
                    const int x = qRound(start * scale);
                    start += c.span();
                    const int w = std::max(1, qRound(start * scale) - x - 2);
                    if (x + w < event->rect().left() || x > event->rect().right())
                        continue;
                    const QPixmap thumb = thumbnails.value(m.path);
                    const int overlap = i ? project.clips[i - 1].transition.frames : 0;
                    const int strip_width = overlap ? std::max(3, qRound(overlap * scale)) : 0;
                    const int inset = w > 205 && !thumb.isNull() ? (overlap ? 54 : 100) : 0;
                    const auto band = [&](int y, int h, QColor color, const QString &text) {
                        p.fillRect(x, y, w, h, color);
                        p.setPen(Qt::white);
                        const int padding = y == 63 && overlap ? strip_width : y < 90 ? inset : 0;
                        if (w > padding + 14)
                            p.drawText(QRect(x + 7 + padding, y, w - 12 - padding, h), Qt::AlignLeft | Qt::AlignVCenter, p.fontMetrics().elidedText(text, Qt::ElideRight, w - 12 - padding));
                    };
                    const QColor color = colors[c.source % 5];
                    band(31, 32, color, QString::number(i + 1) + "  " + basename(m.path));
                    const auto timing = c.timing.hold && !m.image ? QString("Freeze  /  ") :
                                        c.timing.active() ? c.timing.label() + "  /  " : QString();
                    band(63, 27, color.darker(120), timing + timecode(c.frames(), project.fps));
                    if (inset && overlap)
                        p.drawPixmap(x + 4, 34, 46, 26, thumb);
                    else if (inset)
                        p.drawPixmap(x + 4, 34, 94, 53, thumb);
                    band(93, 36, c.processed() ? QColor("#704078") : QColor("#303341"), effects(c));
                    const auto &r = project.reactivity;
                    const bool muted = c.mute || !project.source_gain || project.output.audio == "none";
                    const int clip_start = start - c.span();
                    if (!c.animation.curves.isEmpty()) {
                        p.save();
                        p.setBrush(QColor("#ffd576"));
                        p.setPen(Qt::NoPen);
                        for (const auto &curve : c.animation.curves) {
                            for (auto point = curve.cbegin(); point != curve.cend(); ++point) {
                                const int px = qRound((clip_start + point.key()) * scale);
                                p.drawPolygon(QPolygon({{px, 120}, {px + 4, 124}, {px, 128}, {px - 4, 124}}));
                            }
                        }
                        p.restore();
                    }
                    const auto track = soundtrack(project, c, clip_start);
                    const bool audible = !track.path.isEmpty();
                    const auto *entry = waveforms.find(track.path);
                    QString sound = muted ? "Muted" : r.replace_audio() ? basename(r.file) : c.linked_audio(m) ? "Source audio" : "Silent";
                    if (audible && project.source_gain != 100)
                        sound = QString::number(project.source_gain) + "%  " + sound;
                    if (c.has_shaders() && r.external())
                        sound += r.replace_audio() && audible ? "  /  Reactive" : "  /  FX: " + basename(r.file);
                    else if (c.has_shaders() && r.source == "video" && c.linked_audio(m))
                        sound += "  /  FX: source";
                    else if (c.has_shaders() && r.lane())
                        sound += "  /  FX: " + r.source.toUpper();
                    if (audible && (!entry || entry->failed))
                        sound += "  /  Waveform unavailable";
                    else if (entry && !entry->ready)
                        sound += "  /  Loading waveform...";
                    band(audio_top, 22, audible ? QColor("#186050") : QColor("#272d35"), sound);
                    draw_waveform(p, event->rect(), x, w, clip_start, start, track, entry, nullptr, r.replace_audio() ? nullptr : &c);
                    if (overlap) {
                        const auto &t = project.clips[i - 1].transition;
                        const int width = strip_width;
                        const QRect strip(x, 64, width, 26);
                        p.fillRect(strip, QColor("#86522d"));
                        p.setPen(QColor("#ffc47e"));
                        p.drawLine(strip.topLeft(), strip.bottomRight());
                        p.drawLine(strip.bottomLeft(), strip.topRight());
                        if (width > 44) {
                            p.fillRect(strip.adjusted(4, 4, -4, -4), QColor("#55341f"));
                            p.setPen(Qt::white);
                            p.drawText(strip, Qt::AlignCenter, p.fontMetrics().elidedText(t.label(), Qt::ElideRight, width - 10));
                        }
                        p.setPen(QColor("#ffc47e"));
                        p.drawLine(x, audio_top + audio_height - 6, x + width, audio_top + 23);
                        p.drawLine(x, audio_top + 23, x + width, audio_top + audio_height - 6);
                    }
                    if (i == selected || i == target) {
                        p.setPen(QPen(i == target ? QColor("#66e7db") : QColor("#ffd36b"), 2));
                        p.drawRect(x + 1, 32, std::max(0, w - 2), extra_top - 39);
                    }
                }
                const int length = start;
                for (const auto &c : project.audio_clips) {
                    if (c.start >= length)
                        continue;
                    const int x = qRound(c.start * scale);
                    const int y = extra_top + (c.lane - 2) * extra_height;
                    const int w = std::max(1, qRound(std::min(c.end(), length) * scale) - x - 2);
                    if (x + w < event->rect().left() || x > event->rect().right())
                        continue;
                    const auto *entry = waveforms.find(c.path);
                    const bool muted = c.mute || !c.gain || project.output.audio == "none";
                    QString title = project.reactivity.lane() == c.lane ? "FX  /  " : "";
                    title += (muted ? "Muted" : QString::number(c.gain) + "%") + "  " + basename(c.path);
                    if (!entry || entry->failed)
                        title += "  /  Waveform unavailable";
                    p.fillRect(x, y, w, 20, QColor(muted ? "#374050" : c.lane == 2 ? "#246577" : "#425a88"));
                    p.setPen(Qt::white);
                    if (w > 14)
                        p.drawText(QRect(x + 6, y, w - 12, 20), Qt::AlignVCenter | Qt::AlignLeft, p.fontMetrics().elidedText(title, Qt::ElideRight, w - 12));
                    draw_waveform(p, event->rect(), x, w, c.start, std::min(c.end(), length), {c.path, c.in, false}, entry, &c);
                }
                if (audio_drag >= 0 && audio_drag < project.audio_clips.size()) {
                    p.setPen(QPen(QColor("#ffd36b"), 2));
                    p.drawRect(qRound(drop_frame * scale), extra_top + (drop_lane - 2) * extra_height, qRound(project.audio_clips[audio_drag].frames() * scale), extra_height - 4);
                }
                p.restore();
                draw_guides(p, event);
            }

            void draw_video(QPainter &p, const QRect &area) {
                const int end = project.frames();
                for (int i = 0; i < project.adjustments.size(); ++i) {
                    const int y = ruler->height() + adjustment_height() - (i + 1) * adjustment_row;
                    const auto &layer = project.adjustments[i];
                    const auto &c = layer.effects;
                    p.fillRect(0, y, width(), adjustment_row - 4, QColor("#221d31"));
                    if (c.in >= end)
                        continue;
                    const int x = qRound(c.in * scale);
                    const int w = std::max(1, qRound(std::min(end, c.out) * scale) - x - 2);
                    const QRect box(x, y, w, adjustment_row - 4);
                    p.fillRect(box, layer.active() ? QColor("#784975") : QColor("#383d45"));
                    p.setPen(Qt::white);
                    const auto label = (layer.enabled ? QString::number(layer.opacity) + "%   " : "Off   ") + effects(c);
                    if (w > 14)
                        p.drawText(box.adjusted(6, 0, -6, 0), Qt::AlignVCenter | Qt::AlignLeft, p.fontMetrics().elidedText(label, Qt::ElideRight, w - 12));
                    if (adjustment_drag == i) {
                        p.setPen(QPen(QColor("#ffd36b"), 2));
                        p.drawRect(qRound(drop_frame * scale), y, qRound(c.frames() * scale), adjustment_row - 4);
                    }
                }
                if (project.video_clips.isEmpty())
                    return;
                const auto top = [this](int lane) { return ruler->height() + adjustment_height() + (3 - lane) * extra_height; };
                for (int lane : {2, 3})
                    p.fillRect(0, top(lane), width(), extra_height - 4, QColor("#1b2331"));
                for (const auto &c : project.video_clips) {
                    if (c.start >= end)
                        continue;
                    const auto &track = project.video_tracks[c.lane - 2];
                    const int x = qRound(c.start * scale);
                    const int w = std::max(1, qRound(std::min(c.end(), end) * scale) - x - 2);
                    const QRect box(x, top(c.lane), w, extra_height - 4);
                    if (!area.intersects(box))
                        continue;
                    p.fillRect(box, !track.active() ? QColor("#383d45") : c.lane == 3 ? QColor("#66467d") : QColor("#206065"));
                    const auto &path = project.media[c.source].path;
                    const auto thumb = thumbnails.value(path);
                    const int inset = w > 205 && !thumb.isNull() ? 80 : 0;
                    if (inset)
                        p.drawPixmap(x + 4, box.top() + 3, 74, 42, thumb);
                    p.setPen(Qt::white);
                    const auto text = box.adjusted(6 + inset, 3, -5, -3);
                    auto mode = track.visible ? QString("%1%  %2").arg(track.opacity).arg(track.blend) : QString("Hidden");
                    if (c.timing.active())
                        mode = c.timing.label() + "  /  " + mode;
                    if (c.mask.active())
                        mode += "  Mask";
                    if (c.source_alpha)
                        mode += "  Alpha";
                    if (text.width() > 0) {
                        p.drawText(text, Qt::AlignTop, p.fontMetrics().elidedText(basename(path), Qt::ElideRight, text.width()));
                        p.drawText(text, Qt::AlignBottom, p.fontMetrics().elidedText(mode, Qt::ElideRight, text.width()));
                    }
                }
                if (video_drag >= 0 && video_drag < project.video_clips.size()) {
                    p.setPen(QPen(QColor("#ffd36b"), 2));
                    p.drawRect(qRound(drop_frame * scale), top(drop_lane), qRound(project.video_clips[video_drag].frames() * scale), extra_height - 4);
                }
            }

            void paint_ruler(QPaintEvent *event) {
                QPainter p(ruler);
                p.fillRect(ruler->rect(), QColor("#12161d"));
                if (project.clips.isEmpty())
                    return;
                p.setFont(QFontDatabase::systemFont(QFontDatabase::FixedFont));
                const int tick = std::max(1, int(std::ceil(124 / (project.fps * scale)))) * project.fps;
                for (int i = frame(event->rect().left()) / tick * tick; i <= project.frames() && i * scale < event->rect().right(); i += tick) {
                    const int x = qRound(i * scale);
                    p.setPen(QColor("#58687a"));
                    p.drawLine(x, 17, x, 29);
                    p.setPen(QColor("#b2c0d1"));
                    p.drawText(x + 5, 18, timecode(i, project.fps));
                }
                const auto indicator = [&](const Preview &span, QColor color) {
                    const int left = qRound(span.first * scale);
                    p.fillRect(left, 26, std::max(1, qRound(span.end * scale) - left), 4, color);
                };
                for (const auto &span : previews.ready)
                    indicator(span, QColor("#62df9a"));
                if (previews.busy())
                    indicator(previews.active, QColor("#ffad52"));
                draw_guides(p, event);
            }

            void draw_guides(QPainter &p, QPaintEvent *event) {
                if (range_end > range_first) {
                    const int x = qRound(range_first * scale);
                    const int w = std::max(1, qRound(range_end * scale) - x);
                    p.fillRect(x, 0, w, audio_top + video_height(), QColor(69, 217, 235, 44));
                    p.setPen(QColor("#67dbed"));
                    p.drawRect(x, 1, w, audio_top + video_height() - 3);
                }
                const auto &markers = project.beat_markers;
                if (!markers.isEmpty()) {
                    const QColor color(project.peak_markers ? "#f39ade" : "#ffce64");
                    QColor guide = color;
                    guide.setAlpha(145);
                    auto it = std::lower_bound(markers.cbegin(), markers.cend(), frame(event->rect().left() - 5));
                    while (it != markers.cend() && *it * scale <= event->rect().right() + 5) {
                        const int at = qRound(*it * scale);
                        p.setPen(QPen(guide, 1, Qt::DashLine));
                        p.drawLine(at, 31, at, height());
                        p.setBrush(color);
                        p.setPen(Qt::NoPen);
                        p.drawPolygon(QPolygon() << QPoint(at - 4, 19) << QPoint(at + 4, 19) << QPoint(at, 26));
                        // At fit zoom many events can occupy one column.
                        ++it;
                        if (it != markers.cend() && *it * scale < at + 5)
                            it = std::lower_bound(it, markers.cend(), (at + 5) / scale);
                    }
                }
                p.save();
                p.setFont(ruler->font());
                for (int i = 0; i < project.marks.size() && i < mark_boxes.size(); ++i) {
                    const auto &mark = project.marks[i];
                    const auto box = mark_boxes[i];
                    const QColor color(mark.region() ? "#6ce6d0" : "#c5a8ff");
                    const int at = qRound(mark.first * scale);
                    if (p.device() == ruler) {
                        if (!box.intersects(event->rect()))
                            continue;
                        const bool active = mark.region() ? range_first == mark.first && range_end == mark.end : head == mark.first;
                        p.fillRect(box, active ? color : mark.region() ? QColor("#174b49") : QColor("#453563"));
                        p.fillRect(at, box.y(), 3, box.height(), color);
                        if (mark.region())
                            p.fillRect(box.right() - 1, box.y(), 2, box.height(), color);
                        const auto label = box.adjusted(7, 0, -4, 0);
                        if (label.width() > 6) {
                            p.setPen(active ? QColor("#12161d") : QColor("#f2f5ff"));
                            p.drawText(label, Qt::AlignLeft | Qt::AlignVCenter, p.fontMetrics().elidedText(mark.name, Qt::ElideRight, label.width()));
                        }
                    } else {
                        p.setPen(QPen(color, 1, Qt::DotLine));
                        p.drawLine(at, ruler->height(), at, height());
                        if (mark.region()) {
                            const int end = qRound(mark.end * scale);
                            p.drawLine(end, ruler->height(), end, height());
                        }
                    }
                }
                p.restore();
                const int x = qRound(head * scale);
                p.setPen(QPen(QColor("#ff635d"), 2));
                p.drawLine(x, 1, x, height());
                p.setBrush(QColor("#ff635d"));
                p.drawPolygon(QPolygon() << QPoint(x - 6, 0) << QPoint(x + 6, 0) << QPoint(x, 8));
                if (hover.index < 0)
                    return;
                const bool active = trim && trimming;
                const bool snapped = active && trim->snapped;
                const QColor color(snapped ? "#60f3ca" : "#ffda7e");
                const int edge = active && trim->origin != trim->position ? qRound(trim->position * scale) : hover.x;
                if (p.device() == this) {
                    if (active) {
                        const bool shorter = hover.left ? edge > hover.x : edge < hover.x;
                        p.fillRect(std::min(edge, hover.x), hover.top, std::abs(edge - hover.x), hover.height,
                                   shorter ? QColor(20, 14, 23, 172) : QColor(72, 213, 200, 80));
                        p.setPen(QPen(color, 1, Qt::DashLine));
                        p.drawLine(edge, 0, edge, height());
                    }
                    p.fillRect(edge - (hover.left ? 0 : 4), hover.top, 4, hover.height, color);
                } else if (active) {
                    const auto text = QString("%1%2  %3  /  %4 frames")
                        .arg(snapped ? "Snap  " : "").arg(hover.left ? "In" : "Out")
                        .arg((trim->position < 0 ? "-" : "") + timecode(std::abs(trim->position), project.fps)).arg(trim->duration());
                    const int w = p.fontMetrics().horizontalAdvance(text) + 16;
                    const auto view = ruler->visibleRegion().boundingRect();
                    const int at = qBound(view.left(), edge + w + 8 <= view.right() ? edge + 6 : edge - w - 6, std::max(view.left(), view.right() - w));
                    const QRect badge(at, 2, w, 26);
                    p.fillRect(edge - 1, 0, 2, 31, color);
                    p.fillRect(badge, color);
                    p.setPen(QColor("#101a22"));
                    p.drawText(badge, Qt::AlignCenter, text);
                }
            }
        };

        struct State {
            Project project;
            int frame = 0;
        };

        QIcon timeline_icon(const QString &name) {
            return QIcon(":/icons/timeline/" + name + ".png");
        }

        class Console : public QDialog {
            QPlainTextEdit *output = new QPlainTextEdit;
            QCheckBox *follow = new QCheckBox("Auto-scroll");

            void showEvent(QShowEvent *event) override {
                QDialog::showEvent(event);
                // The scroll range is recalculated when hidden blocks are laid out.
                QTimer::singleShot(0, this, [this] {
                    if (follow->isChecked())
                        output->verticalScrollBar()->setValue(output->verticalScrollBar()->maximum());
                });
            }

          public:
            explicit Console(QWidget *owner) : QDialog(owner, Qt::Tool | Qt::WindowCloseButtonHint | Qt::WindowMaximizeButtonHint) {
                setWindowTitle("ACMXVK Timeline Log");
                resize(820, 420);
                auto *layout = new QVBoxLayout(this);
                output->setReadOnly(true);
                output->setMaximumBlockCount(5000);
                output->setFont(QFontDatabase::systemFont(QFontDatabase::FixedFont));
                output->setStyleSheet("QPlainTextEdit {background:#0b1016; color:#b8efc9; font-size:13px; border:1px solid #364152; padding:6px;}");
                output->setPlaceholderText("Commands and output from FFmpeg and ACMXVK will appear here.");
                layout->addWidget(output);
                auto *actions = new QHBoxLayout;
                layout->addLayout(actions);
                actions->addWidget(follow);
                follow->setChecked(true);
                connect(follow, &QCheckBox::toggled, this, [this](bool on) {
                    if (on)
                        output->verticalScrollBar()->setValue(output->verticalScrollBar()->maximum());
                });
                actions->addStretch();
                auto *copy = new QPushButton(timeline_icon("duplicate"), "Copy all");
                auto *save = new QPushButton(timeline_icon("save"), "Save log...");
                auto *clear = new QPushButton(timeline_icon("clear"), "Clear");
                actions->addWidget(copy);
                actions->addWidget(save);
                actions->addWidget(clear);
                connect(copy, &QPushButton::clicked, this, [this] { QApplication::clipboard()->setText(output->toPlainText()); });
                connect(clear, &QPushButton::clicked, output, &QPlainTextEdit::clear);
                connect(save, &QPushButton::clicked, this, [this] {
                    const auto path = QFileDialog::getSaveFileName(this, "Save timeline log", "timeline.log", "Log files (*.log);;Text files (*.txt)");
                    if (path.isEmpty())
                        return;
                    QSaveFile file(path);
                    const auto data = output->toPlainText().toUtf8();
                    if (!file.open(QIODevice::WriteOnly) || file.write(data) != data.size() || !file.commit())
                        QMessageBox::warning(this, "Save timeline log", file.errorString());
                });
                auto *toggle = new QShortcut(QKeySequence("Ctrl+L"), this);
                connect(toggle, &QShortcut::activated, this, &QDialog::reject);
            }

            void append(const QString &text) {
                auto *scroll = output->verticalScrollBar();
                const int position = scroll->value();
                output->appendPlainText(text);
                scroll->setValue(follow->isChecked() ? scroll->maximum() : position);
            }
        };

        // Wrap at a group boundary before Qt starts clipping button labels.
        class ControlBar : public QWidget {
            QBoxLayout *line = new QHBoxLayout(this);

          public:
            QHBoxLayout *first = new QHBoxLayout;
            QHBoxLayout *second = new QHBoxLayout;
            explicit ControlBar(int first_stretch = 0) {
                line->setContentsMargins(0, 0, 0, 0);
                line->addLayout(first, first_stretch);
                line->addLayout(second, 1);
                setSizePolicy(QSizePolicy::Expanding, QSizePolicy::Fixed);
            }
            QSize minimumSizeHint() const override {
                return {std::max(first->sizeHint().width(), second->sizeHint().width()), line->minimumSize().height()};
            }
            bool event(QEvent *event) override {
                if (event->type() == QEvent::Resize || event->type() == QEvent::LayoutRequest) {
                    const int needed = first->sizeHint().width() + second->sizeHint().width() + line->spacing();
                    line->setDirection(width() < needed ? QBoxLayout::TopToBottom : QBoxLayout::LeftToRight);
                }
                return QWidget::event(event);
            }
        };

        class Editor : public QDialog {
          public:
            Editor(QWidget *parent, Tools tools, const QString &library, const QString &video, const QStringList &chain, const QString &performance);
            ~Editor() override {
                finish_autosave();
                cancelled = true;
                worker.waitForFinished();
                stop_monitor();
                thumbnailer.disconnect(this);
                thumbnailer.kill();
                thumbnailer.waitForFinished();
            }

          private:
            Tools tools;
            const QStringList session;
            State state;
            Project &project = state.project;
            QVector<State> undo_stack, redo_stack;
            QString filename;
            bool dirty = false;
            QString recovered_from;
            std::unique_ptr<Recovery> draft;
            QTimer autosave_timer;
            QFutureWatcher<QString> *writer = nullptr;
            QLabel *draft_status = new QLabel;
            bool updating = false;
            Tracks *tracks = new Tracks(project);
            LaneScroll *scroll = new LaneScroll;
            QLabel *video_labels[2] = {new QLabel("V3"), new QLabel("V2")};
            QVBoxLayout *adjustment_labels = new QVBoxLayout;
            QPushButton *adjustments = nullptr;
            QLabel *audio_labels[2] = {new QLabel("A2"), new QLabel("A3")};
            QWidget *gutter = new QWidget;
            QWidget *headers = new QWidget(gutter);
            QLabel *time_header = new QLabel("TIME", gutter);
            QWidget *ruler_gap = new QWidget;
            QSlider *zoom = new QSlider(Qt::Horizontal);
            QLabel *clock = new QLabel;
            QWidget *viewer = new QWidget;
            QLabel *monitor = new QLabel;
            QImage monitor_frame;
            QLabel *status = new QLabel;
            Console *console = new Console(this);
            QPushButton *log_toggle = nullptr;
            QWidget *workspace = new QWidget;
            TimelineWorkspace *panels = nullptr;
            TimelineShortcuts *keys = new TimelineShortcuts(this);
            Transport transport_mode;
            QProgressBar *progress = new QProgressBar;
            QPushButton *cancel = nullptr;
            QListWidget *bin = new QListWidget;
            QListWidget *chain = new QListWidget;
            QStringList shaders;
            QListView *shader_results = new QListView;
            QLineEdit *shader_search = shader_search_box(shader_results);
            QStringListModel *matches = new QStringListModel(this);
            QLabel *match_count = new QLabel;
            QPushButton *add_pass = nullptr;
            QPushButton *morph = nullptr;
            QComboBox *dnn = new QComboBox;
            QComboBox *fps = new QComboBox;
            QComboBox *size = new QComboBox;
            QLineEdit *model = new QLineEdit;
            QLineEdit *gpu = new QLineEdit;
            QCheckBox *dream_enabled = new QCheckBox("Enable Deep Dream");
            QLabel *dream_summary = new QLabel;
            QPushButton *clear_dream = nullptr;
            QCheckBox *mute = new QCheckBox("Mute clip");
            QCheckBox *history = new QCheckBox("Texture history");
            QPushButton *keyframes = nullptr;
            QPushButton *effect_mask = nullptr;
            QPushButton *speed = nullptr;
            QPushButton *freeze = nullptr;
            QSpinBox *in = new QSpinBox;
            QSpinBox *out = new QSpinBox;
            QWidget *inspector = new QWidget;
            QPushButton *play = nullptr;
            QPushButton *export_video = nullptr;
            QPushButton *undo = nullptr;
            QPushButton *redo = nullptr;
            QPushButton *paste_fx = nullptr;
            QPushButton *presets = nullptr;
            QPushButton *random_fx = nullptr;
            QPushButton *transitions = nullptr;
            QPushButton *beats = nullptr;
            QPushButton *marks = nullptr;
            QPushButton *previous_marker = nullptr;
            QPushButton *next_marker = nullptr;
            Clip copied;
            QTimer debounce;
            QProcess thumbnailer;
            QString thumbnail_path;
            QFuture<QString> worker;
            QProcess *decoder = nullptr;
            Playback *playback = nullptr;
            PreviewCache &previews = tracks->previews;
            QTimer preview_timer;
            QCheckBox *auto_preview = new QCheckBox("Auto preview");
            QPushButton *cached_play = nullptr;
            bool autoplay = false;
            bool pending_preview = false;
            QueueDialog *queue_window = new QueueDialog(this);
            RenderQueue &queue = queue_window->queue;
            std::optional<RenderRequest> pending_export;
            bool playing = false;
            bool exporting = false;
            std::atomic_bool cancelled{false};

            void snapshot();
            void restore(QVector<State> &from, QVector<State> &to);
            void refresh();
            void layout_tracks(bool reveal);
            void select(int pos, bool decode = true);
            void jump_marker(bool forward);
            void manage_marks(MarkAction action, int index = -1);
            void select_mark(int index);
            void load_library();
            void filter_shaders();
            void inspect();
            void configure_dream();
            void alter(const std::function<void(Clip &)> &action);
            void add_media(const QStringList &paths);
            void next_thumbnail();
            void append(int source);
            void shift(int src, int dst);
            void cut();
            void bind_shortcuts(QTabWidget *tabs, QCheckBox *snap);
            void set_range(int first, int end);
            void play_source(Transport mode = {});
            void shuttle(int direction);
            void set_playing(bool active) {
                if (playing == active)
                    return;
                playing = active;
                play->setText(playing ? "Pause" : "Play");
                play->setIcon(timeline_icon(playing ? "pause" : "play"));
            }
            void stop_monitor();
            void show_video(const QString &file = {}, int origin = -1);
            void show_log();
            void refresh_previews();
            enum class PreviewMode { Automatic, FromPlayhead, Cached };
            void request_preview(PreviewMode mode);
            void play_cached();
            void export_project(bool region = false, bool enqueue = false);
            void begin_export(RenderRequest request);
            void start_job(RenderRequest request, bool preview);
            void preview_finished(const QString &error);
            void mark_dirty();
            void autosave();
            void finish_autosave();
            void clear_draft();
            bool recover(bool startup);
            void open(const QString &recording = {});
            bool save(bool choose);
            bool confirm();
            void reject() override;
            bool eventFilter(QObject *watched, QEvent *event) override;
            void dragEnterEvent(QDragEnterEvent *event) override;
            void dropEvent(QDropEvent *event) override;
        };

        Editor::Editor(QWidget *parent, Tools config, const QString &library, const QString &video, const QStringList &current, const QString &performance) : QDialog(parent, Qt::Window), tools(config), session(current) {
            setWindowFlags(windowFlags() | Qt::WindowMaximizeButtonHint);
            const auto *screen = parent ? parent->screen() : QGuiApplication::primaryScreen();
            resize(QSize(1320, 840).boundedTo(screen->availableGeometry().size() - QSize(32, 64)));
            setAcceptDrops(true);
            setStyleSheet("QDialog {background:#141820;} QGroupBox {background:#1b212b; border:1px solid #364152; padding:18px 7px 6px; margin-top:9px;}"
                          "QLabel,QCheckBox,QComboBox,QLineEdit {font-size:12px;} QTabWidget::pane, QTabWidget QWidget#effectsPage {background:#1b212b; border:0;}"
                          "QTabBar::tab {background:#12161d; color:#a1b3c9;} QTabBar::tab:selected {background:#245681; color:white; border-color:#5d92c9;}"
                          "QScrollArea {border:0; background:#141820;} QListWidget#media::item {height:50px;}"
                          "QGroupBox::title {color:#b5c6da;} QLabel {color:#dbe4ee; background:transparent;} QPushButton {min-width:0; font-size:12px; padding:4px; background:#303b4c; border:1px solid #455368; border-radius:4px;}"
                          "QPushButton:hover {background:#465a72;} QPushButton:disabled {color:#7c8795;} QListWidget {background:#11161d; color:#dfe7f2; border:1px solid #354254;}"
                          "QListWidget::item {padding:5px;} QListWidget::item:selected {background:#245681;} QSpinBox,QComboBox,QLineEdit {min-height:23px; color:#eef3fa; background:#11161d; border:1px solid #405067; padding:2px;}");
            project.library = library;
            auto *layout = new QVBoxLayout(this);
            layout->addWidget(workspace, 1);
            auto *root = new QVBoxLayout(workspace);
            root->setContentsMargins(0, 0, 0, 0);
            const auto row = [](QBoxLayout *box) {
                auto *layout = new QHBoxLayout;
                box->addLayout(layout);
                return layout;
            };
            const auto button = [this](QBoxLayout *box, const QString &text, const QString &icon, const std::function<void()> &action,
                                       QKeySequence key = {}, const QString &group = "Project", TimelineShortcuts::Scope scope = TimelineShortcuts::Command) {
                auto *b = new QPushButton(timeline_icon(icon), text);
                b->setAutoDefault(false);
                box->addWidget(b);
                connect(b, &QPushButton::clicked, this, action);
                if (!key.isEmpty()) {
                    keys->bind(group, text, {key.toString()}, [b] { b->click(); }, scope);
                    b->setToolTip(key.toString(QKeySequence::NativeText));
                }
                return b;
            };
            auto *project_bar = new ControlBar;
            root->addWidget(project_bar);
            auto *top = project_bar->first;
            top->addWidget(new QLabel("<b>ACMXVK &nbsp; / &nbsp; TIMELINE</b>"));
            button(
                top,
                "New", "new",
                [this] {
                    if (!confirm())
                        return;
                    clear_draft();
                    Project empty;
                    empty.library = project.library;
                    state = {empty, 0};
                    filename.clear();
                    dirty = false;
                    undo_stack.clear();
                    redo_stack.clear();
                    refresh();
                },
                QKeySequence::New);
            button(top, "Open", "open", [this] { open(); }, QKeySequence::Open)->setToolTip("Open a timeline or a live take from Run > Record performance...");
            button(top, "Save", "save", [this] { save(false); }, QKeySequence::Save);
            button(top, "Save as", "save-as", [this] { save(true); }, QKeySequence::SaveAs);
            button(top, "Recover...", "recover", [this] { recover(false); })->setToolTip("Restore an unsaved timeline from an interrupted session.");
            undo = button(top, "Undo", "undo", [this] { restore(undo_stack, redo_stack); }, QKeySequence::Undo, "Edit", TimelineShortcuts::Edit);
            redo = button(top, "Redo", "redo", [this] { restore(redo_stack, undo_stack); });
            keys->bind("Edit", "Redo", {"Ctrl+Y", "Ctrl+Shift+Z"}, [this] { redo->click(); });
            redo->setToolTip("Ctrl+Y or Ctrl+Shift+Z");
            auto *workspace_menu = new QPushButton(timeline_icon("workspace"), "Workspace");
            workspace_menu->setAutoDefault(false);
            workspace_menu->setToolTip("Show panels or save a layout. Drag panel titles to rearrange or double-click to float.");
            top->addWidget(workspace_menu);
            top = project_bar->second;
            top->addStretch();
            size->addItems({"1280x720", "1920x1080", "3840x2160", "1080x1920", "720x1280", "1080x1080"});
            fps->addItems({"24", "25", "30", "50", "60"});
            fps->setToolTip("Project frame rate. Cuts are rounded to the nearest frame.");
            top->addWidget(size);
            top->addWidget(fps);
            top->addWidget(new QLabel("fps"));
            button(top, "Timeline Properties...", "properties", [this] {
                stop_monitor();
                Project edited = project;
                if (!edit_properties(this, edited, tools.ffmpeg, [this](const QString &text) { console->append(text); }) || edited.json(QDir::currentPath()) == project.json(QDir::currentPath()))
                    return;
                snapshot();
                state.frame = qRound(double(state.frame) * edited.fps / project.fps);
                project = edited;
                refresh();
                status->setText("Timeline properties updated. Save to keep them with this project.");
            });
            button(top, "Render region...", "render-region", [this] { export_project(true); }, QKeySequence("Ctrl+Shift+R"), "Export")
                ->setToolTip("Export the selection, a named region or an exact frame range (Ctrl+Shift+R).");
            export_video = button(top, "Render...", "render", [this] { export_project(); });
            keys->bind("Export", "Render timeline", {"Ctrl+Return", "Ctrl+Enter"}, [this] { export_video->click(); });
            export_video->setStyleSheet("background:#9b352f; border:1px solid #f27866; font-weight:bold;");
            auto *sources = new QWidget;
            sources->setMinimumWidth(202);
            auto *left = new QVBoxLayout(sources);
            left->setContentsMargins(5, 4, 5, 4);
            bin->setMinimumWidth(150);
            bin->setObjectName("media");
            bin->setIconSize(QSize(72, 41));
            bin->setHorizontalScrollBarPolicy(Qt::ScrollBarAlwaysOff);
            bin->setTextElideMode(Qt::ElideMiddle);
            left->addWidget(bin);
            button(left, "+ Add videos / images", "media", [this] {
                stop_monitor();
                add_media(QFileDialog::getOpenFileNames(this, "Add to timeline", {}, timeline_media_filter()));
            }, QKeySequence("Ctrl+I"));
            button(left, "Append selected again", "append", [this] { append(bin->currentRow()); });
            button(left, "Relink media...", "link", [this] {
                stop_monitor();
                MediaLinks links(project);
                if (links.entries().isEmpty()) {
                    status->setText("Add media to the timeline first.");
                    return;
                }
                const auto selected = project.media.value(bin->currentRow()).path;
                if (!edit_media_links(this, links, false, selected))
                    return;
                Project edited = project;
                if (const auto error = links.apply(edited); !error.isEmpty()) {
                    QMessageBox::warning(this, "Relink media", error);
                    return;
                }
                snapshot();
                project = edited;
                load_library();
                refresh();
                status->setText("Media relinked. Save the project to keep the new paths.");
            })->setToolTip("Locate moved files or replace a source across all tracks. Undo restores the previous paths.");
            tracks->edit_audio = [this](int selected) {
                stop_monitor();
                Project edited = project;
                if (!edit_audio_tracks(this, edited, state.frame, selected) || edited.json(QDir::currentPath()) == project.json(QDir::currentPath()))
                    return;
                snapshot();
                project = edited;
                refresh();
                status->setText("Drag audio clips to move them. Double-click to edit volume, trim and fades.");
            };
            tracks->edit_video = [this](int selected) {
                stop_monitor();
                Project edited = project;
                bool preview = false;
                if (!edit_video_tracks(this, edited, tools, state.frame, selected, bin->currentRow(), preview))
                    return;
                if (edited.json(QDir::currentPath()) != project.json(QDir::currentPath())) {
                    snapshot();
                    project = edited;
                    refresh();
                    status->setText("Drag video layers to move them. Double-click to trim or blend. Preview effects shows the composite.");
                }
                if (preview)
                    request_preview(PreviewMode::FromPlayhead);
            };
            auto *track_buttons = new ControlBar(1);
            left->addWidget(track_buttons);
            button(track_buttons->first, "Video tracks...", "video", [this] { tracks->edit_video(-1); });
            button(track_buttons->second, "Audio tracks...", "audio", [this] { tracks->edit_audio(-1); });
            tracks->edit_adjustment = [this](int selected) {
                stop_monitor();
                Project edited = project;
                bool preview = false;
                int frame = state.frame;
                if (!edit_adjustments(this, edited, shaders, tools, selected, frame, tracks->range_first, tracks->range_end, preview))
                    return;
                if (edited.json(QDir::currentPath()) != project.json(QDir::currentPath())) {
                    snapshot();
                    project = edited;
                    state.frame = frame;
                    refresh();
                    scroll->verticalScrollBar()->setValue(0);
                    status->setText("Drag adjustment layers to move them. Double-click to edit. Preview effects shows the composite.");
                } else if (preview && frame != state.frame) {
                    select(frame);
                }
                if (preview)
                    request_preview(PreviewMode::FromPlayhead);
            };
            tracks->move_adjustment = [this](int index, int start) {
                if (project.adjustments.at(index).effects.in == start)
                    return;
                snapshot();
                auto &c = project.adjustments[index].effects;
                c.out = start + c.frames();
                c.in = start;
                state.frame = start;
                refresh();
            };
            adjustments = button(left, "Adjustment layers...", "layers", [this] { tracks->edit_adjustment(-1); });
            adjustments->setToolTip("Apply effects over multiple tracks and clips. Shift-drag the ruler to set a range.");
            tracks->move_video = [this](int index, int start, int lane) {
                Project edited = project;
                auto &clip = edited.video_clips[index];
                if (clip.start == start && clip.lane == lane)
                    return;
                clip.start = start;
                clip.lane = lane;
                const auto issue = edited.validate_video();
                if (!issue.isEmpty()) {
                    status->setText(issue);
                    return;
                }
                snapshot();
                project = edited;
                state.frame = start;
                refresh();
            };
            tracks->move_audio = [this](int index, int start, int lane) {
                Project edited = project;
                auto &clip = edited.audio_clips[index];
                if (clip.start == start && clip.lane == lane)
                    return;
                clip.start = start;
                clip.lane = lane;
                const auto issue = edited.validate_audio();
                if (!issue.isEmpty()) {
                    status->setText(issue);
                    return;
                }
                snapshot();
                project = edited;
                state.frame = start;
                refresh();
            };
            connect(bin, &QListWidget::itemDoubleClicked, this, [this] { append(bin->currentRow()); });
            button(left, "FFmpeg path...", "terminal", [this] {
                const QString path = QFileDialog::getOpenFileName(this, "Select the FFmpeg executable", tools.ffmpeg);
                if (!path.isEmpty()) {
                    tools.ffmpeg = path;
                    QSettings("LostSideDead", "acmx2").setValue("timeline/ffmpeg", path);
                    tracks->thumbnails.clear();
                    tracks->waveforms.refresh(project, tools.ffmpeg);
                    next_thumbnail();
                    select(state.frame);
                    refresh_previews();
                }
            });
            auto *center = new QVBoxLayout(viewer);
            center->setContentsMargins(5, 4, 5, 4);
            viewer->setMinimumWidth(355);
            monitor->setMinimumSize(260, 146);
            monitor->installEventFilter(this);
            monitor->setAlignment(Qt::AlignCenter);
            monitor->setSizePolicy(QSizePolicy::Ignored, QSizePolicy::Ignored);
            monitor->setStyleSheet("background:#07090d; color:#aab6c7;");
            monitor->setWordWrap(true);
            center->addWidget(monitor, 1);
            clock->setFont(QFontDatabase::systemFont(QFontDatabase::FixedFont));
            clock->setAlignment(Qt::AlignCenter);
            center->addWidget(clock);
            auto *transport = row(center);
            transport->addStretch();
            button(transport, "-1 frame", "previous-frame", [this] { select(state.frame - 1); });
            play = button(transport, "Play", "play", [this] {
                if (playing)
                    stop_monitor();
                else
                    play_source();
            });
            play->setToolTip("Space to play or pause. J / K / L to rewind, pause or play forward.");
            play->setMinimumWidth(play->fontMetrics().horizontalAdvance("Pause") + play->iconSize().width() + 24);
            button(transport, "+1 frame", "next-frame", [this] { select(state.frame + 1); });
            transport->addStretch();
            auto *preview_row = row(center);
            button(preview_row, "Preview effects  /  5 s", "preview", [this] { request_preview(PreviewMode::FromPlayhead); })->setToolTip("Render from the playhead and play when ready. You can keep editing.");
            cached_play = button(preview_row, "Play cached", "cached", [this] { request_preview(PreviewMode::Cached); });
            cached_play->setToolTip("Play from the playhead inside a green section. At its last frame, replay the section.");
            preview_row->addWidget(auto_preview);
            auto_preview->setToolTip("Prepare a preview after editing or scrubbing stops. Orange shows work in progress. Green shows cached video.");
            preview_timer.setSingleShot(true);
            preview_timer.setInterval(900);
            connect(&preview_timer, &QTimer::timeout, this, [this] { request_preview(PreviewMode::Automatic); });
            connect(auto_preview, &QCheckBox::toggled, this, [this](bool on) {
                if (on)
                    preview_timer.start();
                else {
                    preview_timer.stop();
                    if (previews.busy() && !autoplay && !pending_preview)
                        cancelled = true;
                }
            });
            auto *right = new QVBoxLayout(inspector);
            inspector->setMinimumWidth(365);
            right->setContentsMargins(4, 4, 4, 4);
            right->setSpacing(4);
            auto *trim = row(right);
            for (auto *spin : {in, out}) {
                spin->setKeyboardTracking(false);
                spin->setMinimumWidth(80);
                trim->addWidget(spin);
            }
            in->setPrefix("In  ");
            out->setPrefix("Out  ");
            in->setToolTip("First frame in source, measured at the project frame rate");
            out->setToolTip("First excluded frame in source, measured at the project frame rate");
            speed = button(trim, "Speed...", "speed", [this] {
                const int i = tracks->selected;
                if (i < 0)
                    return;
                stop_monitor();
                const auto &clip = project.clips.at(i);
                auto timing = clip.timing;
                const int minimum = 1 + clip.transition.frames + (i ? project.clips[i - 1].transition.frames : 0);
                const int maximum = project.fps * 86400 - project.frames() + clip.frames();
                if (timing.hold) {
                    if (!edit_duration(this, "Still duration", timing.hold, project.fps, minimum, maximum) || timing.hold == clip.frames())
                        return;
                } else if (!edit_speed(this, timing, clip.in, clip.out, project.fps, minimum, maximum, true))
                    return;
                const int start = project.start(i);
                const double position = double(state.frame - start) / clip.frames();
                snapshot();
                auto &edited = project.clips[i];
                if (timing.hold) {
                    edited.timing = timing;
                    edited.animation = edited.animation.slice(0, timing.hold);
                } else
                    edited.retime(timing.percent, timing.reverse);
                state.frame = start + std::min(edited.span() - 1, qRound(position * edited.frames()));
                refresh();
            });
            freeze = button(trim, "Freeze frame...", "freeze", [this] {
                stop_monitor();
                int duration = 3 * project.fps;
                if (!edit_duration(this, "Freeze frame", duration, project.fps, 1, 86400 * project.fps - project.frames()))
                    return;
                Project edited = project;
                if (const auto error = edited.insert_hold(state.frame, duration); !error.isEmpty()) {
                    status->setText(error);
                    return;
                }
                snapshot();
                project = edited;
                refresh();
                status->setText("Freeze inserted. Drag its edges or use Duration to change the hold.");
            });
            keys->bind("Edit", "Freeze frame", {"Ctrl+Shift+F"}, [this] {
                if (!freeze->isHidden())
                    freeze->click();
            });
            freeze->setToolTip("Insert a hold before the current frame. Clip effects keep running and linked audio pauses. (Ctrl+Shift+F)");
            auto *flags = row(right);
            flags->addWidget(mute);
            flags->addWidget(history);
            effect_mask = button(flags, "Mask...", "mask", [this] {
                stop_monitor();
                const int i = tracks->selected;
                if (i < 0)
                    return;
                auto mask = project.clips.at(i).mask;
                if (edit_mask(this, project, tools, state.frame, mask))
                    alter([&](Clip &clip) { clip.mask = mask; });
            });
            effect_mask->setToolTip("Limit clip effects to a region. Use Preview effects to see the result.");
            keyframes = button(flags, "Keyframes...", "keyframes", [this] {
                stop_monitor();
                Keyframes edited;
                if (edit_keyframes(this, project, tracks->selected, state.frame, edited))
                    alter([&](Clip &c) { c.animation = edited; });
            });
            auto *tabs = new QTabWidget;
            auto *fx = new QWidget;
            fx->setObjectName("effectsPage");
            auto *stack = new QVBoxLayout(fx);
            stack->setContentsMargins(4, 4, 4, 4);
            stack->setSpacing(4);
            auto *search = row(stack);
            shader_search->setPlaceholderText("Search shaders  /  Ctrl+F");
            search->addWidget(shader_search, 1);
            search->addWidget(match_count);
            shader_results->setModel(matches);
            shader_results->setEditTriggers(QAbstractItemView::NoEditTriggers);
            shader_results->setUniformItemSizes(true);
            shader_results->setMinimumHeight(44);
            shader_results->setAccessibleName("Matching shaders");
            shader_results->setStyleSheet("QListView {background:#11161d; color:#dfe7f2; border:1px solid #354254; font-size:12px;}"
                                          "QListView::item {padding:2px 5px;} QListView::item:selected {background:#245681; color:white;}");
            stack->addWidget(shader_results, 1);
            connect(shader_search, &QLineEdit::textChanged, this, &Editor::filter_shaders);
            auto *apply = row(stack);
            add_pass = button(apply, "+ Add pass", "effect", [this] {
                const auto index = shader_results->currentIndex();
                if (!index.isValid())
                    return;
                const QString name = index.data().toString();
                alter([&](Clip &c) { c.shaders << name; });
                shader_search->setFocus();
                shader_search->selectAll();
            });
            connect(shader_search, &QLineEdit::returnPressed, add_pass, &QPushButton::click);
            connect(shader_results, &QListView::activated, add_pass, &QPushButton::click);
            button(apply, "Thumbnails...", "thumbnails", [this] {
                stop_monitor();
                QStringList passes;
                if (browse_shaders(this, project, state.frame, tools, shaders, [this](const QString &text) { console->append(text); }, passes))
                    alter([&](Clip &clip) { clip.shaders = passes; });
            })->setToolTip("Compare shader passes on the current source frame.");
            button(apply, "Use live chain", "link", [this] {
                for (const auto &name : session)
                    if (!shaders.contains(name)) {
                        status->setText("Live pass missing in this library: " + name);
                        return;
                    }
                alter([&](Clip &c) { c.shaders = session; });
            })->setEnabled(!session.isEmpty());
            chain->setMinimumHeight(44);
            chain->setStyleSheet("QListWidget {font-size:12px;} QListWidget::item {padding:2px 5px;}");
            chain->setAccessibleName("Selected shader passes");
            stack->addWidget(chain, 1);
            auto *order = row(stack);
            for (int delta : {-1, 1})
                button(order, delta < 0 ? "Up" : "Down", delta < 0 ? "up" : "down", [this, delta] {
                    const int src = chain->currentRow(), dst = src + delta;
                    if (src >= 0 && dst >= 0 && dst < chain->count()) {
                        alter([&](Clip &c) { c.shaders.move(src, dst); });
                        chain->setCurrentRow(dst);
                    }
                });
            button(order, "Remove", "delete", [this] {
                const int index = chain->currentRow();
                if (index >= 0)
                    alter([&](Clip &c) { c.shaders.removeAt(index); });
            });
            auto *library_actions = row(stack);
            morph = button(library_actions, "Shader morph...", "morph", [this] {
                stop_monitor();
                const int i = tracks->selected;
                if (i < 0)
                    return;
                Clip edited = project.clips[i];
                bool preview = false;
                if (!edit_shader_morph(this, edited, i, shaders, preview))
                    return;
                const auto &current = project.clips.at(i);
                if (edited.morph_shaders != current.morph_shaders || edited.animation.curves != current.animation.curves)
                    alter([&](Clip &clip) { clip = edited; });
                if (preview) {
                    const auto curve = edited.animation.curves.value("morph");
                    select(project.start(i) + (curve.isEmpty() ? 0 : curve.firstKey()));
                    request_preview(PreviewMode::FromPlayhead);
                }
            });
            morph->setToolTip("Blend this chain with a second shader chain on the same clip.");
            button(library_actions, "Choose shader library...", "library", [this] {
                QString path = QFileDialog::getExistingDirectory(this, "Select compiled ACMXVK library", project.library);
                if (path.isEmpty())
                    return;
                if (acmx2::shader_manifest_exists(QDir(path).filePath(".acmxvk-build")))
                    path = QDir(path).filePath(".acmxvk-build");
                QStringList names;
                QString error;
                if (!acmx2::load_shader_manifest(path, names, error) || names.isEmpty() || !names.first().endsWith(".spv")) {
                    QMessageBox::warning(this, "Shader library", error.isEmpty() ? "Choose a compiled SPIR-V library. Build sources with Playback > Build first." : error);
                    return;
                }
                snapshot();
                project.library = path;
                load_library();
                refresh();
            })->setToolTip("Change the compiled library for the whole timeline");
            tabs->addTab(fx, "Shader chain");
            auto *neural = new QWidget;
            neural->setObjectName("effectsPage");
            auto *settings = new QVBoxLayout(neural);
            dnn->addItem("No DNN", "");
            dnn->addItem("DexiNed edges", "edge");
            dnn->addItem("Human segmentation", "human");
            dnn->addItem("Background only", "background");
            dnn->addItem("ONNX pipeline (YAML)", "onnx");
            settings->addWidget(dnn);
            model->setReadOnly(true);
            model->setPlaceholderText("Model or configuration file");
            settings->addWidget(model);
            button(settings, "Choose model...", "model", [this] {
                if (dnn->currentIndex() == 0) {
                    status->setText("Choose a DNN mode first.");
                    return;
                }
                const QString path = QFileDialog::getOpenFileName(this, "Choose model", model->text(), dnn->currentData() == "onnx" ? "Configuration (*.yaml *.yml)" : "Model (*.onnx)");
                if (!path.isEmpty())
                    alter([&](Clip &c) { c.model = path; });
            });
            settings->addWidget(new QLabel("CUDA filter indices"));
            gpu->setPlaceholderText("Example: 2,5,12");
            gpu->setValidator(new QRegularExpressionValidator(QRegularExpression("[0-9]+(,[0-9]+)*|"), gpu));
            settings->addWidget(gpu);
            settings->addStretch();
            tabs->addTab(neural, "DNN / GPU");
            auto *dream_page = new QWidget;
            dream_page->setObjectName("effectsPage");
            auto *dream_layout = new QVBoxLayout(dream_page);
            dream_enabled->setStyleSheet("color:#dbe4ee;");
            dream_layout->addWidget(dream_enabled);
            dream_summary->setWordWrap(true);
            dream_summary->setTextFormat(Qt::PlainText);
            dream_layout->addWidget(dream_summary);
            button(dream_layout, "Configure Deep Dream...", "dream", [this] { configure_dream(); });
            clear_dream = button(dream_layout, "Clear settings", "clear", [this] { alter([](Clip &c) { c.dream = {}; }); });
            auto *note = new QLabel(tools.dream_available ? "Feedback restarts at each cut and at the start of a processed preview." : "Rendering Deep Dream requires ACMXVK built with WITH_DEEP_DREAM=ON.");
            note->setWordWrap(true);
            dream_layout->addWidget(note);
            dream_layout->addStretch();
            tabs->addTab(dream_page, "Deep Dream");
            connect(dream_enabled, &QCheckBox::clicked, this, [this](bool checked) {
                if (checked && project.clips[tracks->selected].dream.model_file.isEmpty())
                    configure_dream();
                else
                    alter([checked](Clip &c) { c.dream.enabled = checked; });
            });
            right->addWidget(tabs);
            auto *timeline = new QWidget;
            auto *sequence = new QVBoxLayout(timeline);
            sequence->setContentsMargins(4, 4, 4, 4);
            auto *bar = new ControlBar;
            sequence->addWidget(bar);
            auto *edit = bar->first;
            button(edit, "Split at playhead", "split", [this] { cut(); })->setToolTip("Ctrl+K or Shift+R");
            keys->bind("Edit", "Split at playhead", {"Ctrl+K", "Shift+R"}, [this] { cut(); });
            button(edit, "Earlier", "earlier", [this] { shift(tracks->selected, tracks->selected - 1); });
            button(edit, "Later", "later", [this] { shift(tracks->selected, tracks->selected + 1); });
            button(edit, "Duplicate", "duplicate", [this] {
                const int i = tracks->selected;
                if (i < 0 || project.frames() + project.clips[i].frames() > project.fps * 86400)
                    return;
                snapshot();
                const Clip copy = project.clips[i];
                project.clips[i].transition = {};
                project.clips.insert(i + 1, copy);
                state.frame = project.start(i + 1);
                refresh();
            }, QKeySequence("Ctrl+D"), "Edit", TimelineShortcuts::Edit);
            button(edit, "Delete clip", "delete", [this] {
                if (tracks->selected >= 0) {
                    snapshot();
                    if (tracks->selected > 0)
                        project.clips[tracks->selected - 1].transition = {};
                    project.clips.removeAt(tracks->selected);
                    refresh();
                }
            }, QKeySequence("Delete"), "Edit", TimelineShortcuts::Edit);
            button(edit, "Copy FX", "copy-fx", [this] {
                if (tracks->selected >= 0) {
                    copied = project.clips[tracks->selected];
                    paste_fx->setEnabled(true);
                    status->setText("Copied effects from clip " + QString::number(tracks->selected + 1));
                }
            }, QKeySequence("Ctrl+Shift+C"), "Edit", TimelineShortcuts::Edit);
            paste_fx = button(edit, "Paste FX", "paste-fx", [this] { alter([&](Clip &c) { c.copy_effects(copied); }); }, QKeySequence("Ctrl+Shift+V"), "Edit", TimelineShortcuts::Edit);
            paste_fx->setEnabled(false);
            presets = button(edit, "FX presets...", "presets", [this] {
                stop_monitor();
                Project edited = project;
                if (!edit_effect_presets(this, edited, tracks->selected, tools))
                    return;
                snapshot();
                project = edited;
                refresh();
                status->setText(QString("Applied effect preset to clip %1. Undo restores the previous settings.").arg(tracks->selected + 1));
            });
            presets->setToolTip("Save the selected clip's effects or apply a saved preset.");
            random_fx = button(edit, "Random FX...", "random", [this] {
                stop_monitor();
                Project edited = project;
                int first = tracks->range_first;
                bool preview = false;
                if (!edit_random_effects(this, edited, tracks->selected, shaders, first, tracks->range_end, preview))
                    return;
                snapshot();
                project = edited;
                state.frame = first;
                refresh();
                status->setText("Generated shader chains. Undo restores the entire edit.");
                if (preview)
                    request_preview(PreviewMode::FromPlayhead);
            });
            random_fx->setToolTip("Generate shader chains for a clip or range. Shift-drag the ruler to select frames.");
            tracks->edit_join = [this](int i) {
                if (i < 0 || i + 1 >= project.clips.size())
                    return;
                stop_monitor();
                Transition t;
                bool preview = false;
                if (!edit_transition(this, project, i, t, preview))
                    return;
                const auto old = project.clips[i].transition;
                if (t.frames != old.frames || t.type != old.type || t.vulkan != old.vulkan) {
                    snapshot();
                    project.clips[i].transition = t;
                }
                const int start = project.start(i + 1);
                state.frame = preview ? std::max(0, start - project.fps / 2) : start;
                refresh();
                status->setText((t.frames ? t.label() : "Hard cut") + " at " + timecode(start, project.fps));
                if (preview)
                    request_preview(PreviewMode::FromPlayhead);
            };
            edit = bar->second;
            transitions = button(edit, "Transitions...", "transitions", [this] {
                int i = tracks->selected;
                if (i > 0 && (i + 1 == project.clips.size() || state.frame - project.start(i) < project.clips[i - 1].transition.frames))
                    --i;
                tracks->edit_join(i);
            });
            transitions->setToolTip("Overlap two clips, crossfade their sound and preview the transition.");
            beats = button(edit, "Beats...", "beats", [this] {
                stop_monitor();
                Project edited = project;
                if (!edit_beats(this, edited, tools.ffmpeg, [this](const QString &text) { console->append(text); }))
                    return;
                if (edited.beat_markers == project.beat_markers && edited.peak_markers == project.peak_markers)
                    return;
                snapshot();
                project = edited;
                refresh();
                status->setText(project.beat_markers.isEmpty() ? "Beat and peak markers cleared." : "Click a marker or use Alt+Left / Alt+Right to navigate. Ctrl+K splits at the playhead.");
            });
            beats->setToolTip("Detect or clear beats and audio peaks. Named markers and regions stay in place.");
            marks = button(edit, "Markers...", "marker", [this] { manage_marks(MarkAction::Manage); });
            marks->setToolTip("Ctrl+M adds a marker. Shift-drag the ruler and press Ctrl+Shift+M to name the range.");
            keys->bind("Markers", "Name a marker", {"Ctrl+M", "G"}, [this] { manage_marks(MarkAction::AddPoint); });
            keys->bind("Markers", "Name a region", {"Ctrl+Shift+M"}, [this] { manage_marks(MarkAction::AddRegion); });
            tracks->activate_mark = [this](int index, bool edit) {
                if (edit)
                    manage_marks(MarkAction::Edit, index);
                else
                    select_mark(index);
            };
            previous_marker = button(edit, "", "previous-marker", [this] { jump_marker(false); });
            next_marker = button(edit, "", "next-marker", [this] { jump_marker(true); });
            keys->bind("Markers", "Previous marker or beat", {"Alt+Left"}, [this] { jump_marker(false); }, TimelineShortcuts::Repeat);
            keys->bind("Markers", "Next marker or beat", {"Alt+Right"}, [this] { jump_marker(true); }, TimelineShortcuts::Repeat);
            previous_marker->setAccessibleName("Previous marker or beat");
            next_marker->setAccessibleName("Next marker or beat");
            previous_marker->setToolTip("Previous marker (Alt+Left)");
            next_marker->setToolTip("Next marker (Alt+Right)");
            auto *automation = tracks->automation;
            auto *toggle = new QPushButton(timeline_icon("automation"), "Automation");
            toggle->setAutoDefault(false);
            toggle->setCheckable(true);
            toggle->setStyleSheet("QPushButton:checked {background:#245681; border-color:#5d92c9;}");
            toggle->setToolTip("Show or hide editable keyframe curves below the audio tracks.");
            edit->addWidget(toggle);
            connect(toggle, &QPushButton::toggled, automation, &AutomationLanes::set_expanded);
            edit->addStretch();
            auto *snap = new QCheckBox("Snap");
            snap->setChecked(tracks->snapping);
            snap->setToolTip("Snap trims to clip edges, markers and region boundaries. Hold Alt to bypass. Escape cancels a trim.");
            edit->addWidget(snap);
            edit->addSpacing(8);
            connect(snap, &QCheckBox::toggled, this, [this](bool on) { tracks->snapping = on; });
            edit->addWidget(new QLabel("Zoom"));
            zoom->setRange(100, 5000);
            zoom->setToolTip("Ctrl+wheel zooms at the pointer. Ctrl+0 fits the timeline.");
            zoom->setMaximumWidth(160);
            edit->addWidget(zoom);
            button(edit, "Fit", "fit", [this] { zoom->setValue(100); });
            sequence->addWidget(automation->controls);
            auto *lanes = row(sequence);
            auto *labels = new QVBoxLayout(headers);
            labels->setContentsMargins(0, 0, 0, 0);
            labels->setSpacing(0);
            time_header->setAlignment(Qt::AlignCenter);
            time_header->setStyleSheet("background:#141820;");
            labels->addWidget(ruler_gap);
            adjustment_labels->setSpacing(0);
            labels->addLayout(adjustment_labels);
            for (auto *label : video_labels) {
                label->setFixedHeight(Tracks::extra_height);
                label->setAlignment(Qt::AlignCenter);
                labels->addWidget(label);
            }
            for (const auto &entry : QList<QPair<QString, int>>{{"V1", 62}, {"FX", 39}, {"A1", Tracks::audio_height}}) {
                auto *label = new QLabel(entry.first);
                label->setFixedHeight(entry.second);
                label->setAlignment(Qt::AlignCenter);
                labels->addWidget(label);
            }
            for (auto *label : audio_labels) {
                label->setFixedHeight(Tracks::extra_height);
                label->setAlignment(Qt::AlignCenter);
                labels->addWidget(label);
            }
            labels->addWidget(automation->labels);
            lanes->addWidget(gutter);
            connect(scroll->verticalScrollBar(), &QScrollBar::valueChanged, this, [this](int value) {
                headers->move(0, -value);
                tracks->ruler->move(0, value);
            });
            automation->layout_changed = [this](bool reveal) { layout_tracks(reveal); };
            automation->begin_edit = [this] { stop_monitor(); };
            automation->commit = [this](int index, int frame, const QString &name, const Curve &curve) {
                const int pos = project.start(index) + frame;
                if (project.clips.at(index).animation.curves.value(name) == curve) {
                    select(pos);
                    return;
                }
                snapshot();
                auto &curves = project.clips[index].animation.curves;
                if (curve.isEmpty())
                    curves.remove(name);
                else
                    curves.insert(name, curve);
                state.frame = pos;
                refresh();
            };
            scroll->setWidget(tracks);
            scroll->viewport()->setStyleSheet("background:#141820;");
            scroll->setMinimumHeight(155);
            scroll->setSizePolicy(QSizePolicy::Expanding, QSizePolicy::Preferred);
            scroll->viewport()->installEventFilter(this);
            lanes->addWidget(scroll);
            panels = new TimelineWorkspace(sources, viewer, inspector, timeline);
            root->addWidget(panels, 1);
            workspace_menu->setMenu(panels->create_menu(status));
            auto *footer = row(layout);
            footer->addWidget(status, 1);
            footer->addWidget(draft_status);
            autosave_timer.setSingleShot(true);
            connect(&autosave_timer, &QTimer::timeout, this, &Editor::autosave);
            footer->addWidget(progress);
            progress->setFixedWidth(200);
            progress->hide();
            cancel = button(footer, "Cancel", "cancel", [this] {
                preview_timer.stop();
                autoplay = pending_preview = false;
                cancelled = true;
                cancel->setEnabled(false);
                if (queue.running())
                    queue_window->cancelling();
                status->setText("Cancelling...");
            });
            cancel->hide();
            button(footer, "Shortcuts", "keyboard", [this] {
                if (playing)
                    stop_monitor();
                keys->show_reference();
            }, QKeySequence("F1"), "Workspace");
            bind_shortcuts(tabs, snap);
            auto *queue_button = button(footer, "Render queue...", "queue", [this] {
                queue_window->show();
                queue_window->raise();
                queue_window->activateWindow();
            }, QKeySequence("Ctrl+Shift+Q"), "Export", TimelineShortcuts::Always);
            queue_button->setToolTip("Queue full timelines and regions for export (Ctrl+Shift+Q).");
            queue_window->changed = [this, queue_button] {
                const int count = queue.waiting() + int(queue.running());
                queue_button->setText(count ? QString("Render queue (%1)...").arg(count) : "Render queue...");
            };
            queue_window->add_job = [this](bool region) { export_project(region, true); };
            queue_window->start_queue = [this] {
                if (!exporting && queue.start())
                    begin_export(queue.entries().at(queue.current()).request);
            };
            queue_window->cancel_job = [this] { cancel->click(); };
            log_toggle = button(
                footer,
                "Show log", "log",
                [this] {
                    if (console->isVisible())
                        console->close();
                    else
                        show_log();
                },
                QKeySequence("Ctrl+L"), "Export", TimelineShortcuts::Always);
            connect(console, &QDialog::finished, this, [this] { log_toggle->setText("Show log"); });
            status->setSizePolicy(QSizePolicy::Ignored, QSizePolicy::Preferred);
            status->setText("Add or drop videos and images. Space plays, Ctrl+K splits and F1 lists shortcuts.");
            connect(zoom, &QSlider::valueChanged, this, [this] {
                tracks->fit(scroll->viewport()->width(), zoom->value());
                scroll->follow(qRound(state.frame * tracks->scale));
            });
            tracks->seek = [this](int frame) { select(frame); };
            tracks->begin_trim = [this] { stop_monitor(); };
            tracks->commit_trim = [this](const Trim &edit) {
                snapshot();
                state.frame = edit.apply(project);
                refresh();
                status->setText(QString("Trimmed to %1 frames.%2").arg(edit.duration())
                    .arg(edit.track == TrimTrack::Sequence ? " V1 and linked A1 shifted together." : ""));
            };
            connect(&tracks->waveforms, &WaveformCache::message, console, &Console::append);
            tracks->move_clip = [this](int src, int dst) { shift(src, dst); };
            connect(fps, &QComboBox::currentTextChanged, this, [this](const QString &value) {
                if (updating)
                    return;
                Project converted = project;
                if (converted.change_fps(value.toInt())) {
                    snapshot();
                    state.frame = qRound(double(state.frame) * converted.fps / project.fps);
                    project = converted;
                } else
                    status->setText("That frame rate would invalidate a clip, fade or track position.");
                refresh();
            });
            connect(size, &QComboBox::currentTextChanged, this, [this](const QString &value) {
                if (!updating) {
                    snapshot();
                    project.size = QSize(value.section('x', 0, 0).toInt(), value.section('x', 1, 1).toInt());
                    refresh();
                }
            });
            for (auto *spin : {in, out})
                connect(spin, qOverload<int>(&QSpinBox::valueChanged), this, [this] {
                    if (updating || tracks->selected < 0)
                        return;
                    const int i = tracks->selected;
                    auto edited = project.clips.at(i);
                    edited.trim(in->value(), out->value());
                    if (project.frames() - project.clips.at(i).frames() + edited.frames() > project.fps * 86400 ||
                        edited.span() <= (i ? project.clips.at(i - 1).transition.frames : 0)) {
                        inspect();
                        return;
                    }
                    snapshot();
                    project.clips[i] = edited;
                    state.frame = project.start(i);
                    refresh();
                });
            connect(history, &QCheckBox::clicked, this, [this](bool value) { alter([&](Clip &c) { c.history = value; }); });
            connect(mute, &QCheckBox::clicked, this, [this](bool value) { alter([&](Clip &c) { c.mute = value; }); });
            connect(dnn, qOverload<int>(&QComboBox::activated), this, [this] {
                alter([&](Clip &c) {
                    const QString mode = dnn->currentData().toString();
                    if (mode != c.dnn)
                        c.model.clear();
                    c.dnn = mode;
                    if (!mode.isEmpty())
                        c.dream.gpu_filter_first = false;
                });
            });
            connect(gpu, &QLineEdit::editingFinished, this, [this] {
                if (tracks->selected >= 0 && gpu->text() != project.clips[tracks->selected].gpu)
                    alter([&](Clip &c) {
                        c.gpu = gpu->text();
                        if (c.gpu.isEmpty())
                            c.dream.gpu_filter_first = false;
                    });
            });
            debounce.setSingleShot(true);
            connect(&debounce, &QTimer::timeout, this, [this] { show_video(); });
            connect(&thumbnailer, &QProcess::errorOccurred, this, [this](QProcess::ProcessError error) {
                if (error == QProcess::FailedToStart)
                    console->append("Thumbnail: " + thumbnailer.errorString());
            });
            connect(&thumbnailer, qOverload<int, QProcess::ExitStatus>(&QProcess::finished), this, [this] {
                const auto errors = thumbnailer.readAllStandardError();
                if (!errors.isEmpty())
                    console->append("Thumbnail: " + QString::fromLocal8Bit(errors).trimmed());
                QPixmap image;
                image.loadFromData(thumbnailer.readAllStandardOutput(), "PNG");
                tracks->thumbnails.insert(thumbnail_path, image);
                for (int i = 0; i < project.media.size(); ++i)
                    if (project.media[i].path == thumbnail_path)
                        bin->item(i)->setIcon(image);
                tracks->update();
                next_thumbnail();
            });
            load_library();
            refresh();
            panels->restore_editor_geometry();
            if (!performance.isEmpty())
                open(performance);
            else
                QTimer::singleShot(0, this, [this, video] {
                    if (!recover(true) && !video.isEmpty() && QFileInfo(video).isFile())
                        add_media({video});
                });
        }

        void Editor::next_thumbnail() {
            if (tools.ffmpeg.isEmpty() || thumbnailer.state() != QProcess::NotRunning)
                return;
            for (const auto &m : project.media) {
                if (tracks->thumbnails.contains(m.path))
                    continue;
                thumbnail_path = m.path;
                const QStringList args{"-nostdin", "-v", "error", "-i", m.path, "-map", "0:V:0", "-frames:v", "1", "-vf", "scale=160:90:force_original_aspect_ratio=decrease,pad=160:90:(ow-iw)/2:(oh-ih)/2", "-f", "image2pipe", "-c:v", "png", "pipe:1"};
                console->append(tool_command(tools.ffmpeg, args));
                thumbnailer.start(tools.ffmpeg, args);
                break;
            }
        }

        void Editor::snapshot() {
            stop_monitor();
            if (undo_stack.size() >= 100)
                undo_stack.removeFirst();
            undo_stack.append(state);
            redo_stack.clear();
            mark_dirty();
        }

        void Editor::restore(QVector<State> &from, QVector<State> &to) {
            if (from.isEmpty())
                return;
            to.append(state);
            const QString library = project.library;
            state = from.takeLast();
            if (library != project.library)
                load_library();
            mark_dirty();
            refresh();
            status->setText(&from == &undo_stack ? "Edit undone." : "Edit restored.");
        }

        void Editor::layout_tracks(bool reveal) {
            auto *automation = tracks->automation;
            tracks->layout_marks();
            ruler_gap->setFixedHeight(tracks->ruler->height());
            const bool show_audio = !project.audio_clips.isEmpty();
            while (adjustment_labels->count() > project.adjustments.size()) {
                auto *item = adjustment_labels->takeAt(0);
                delete item->widget();
                delete item;
            }
            while (adjustment_labels->count() < project.adjustments.size()) {
                auto *label = new QLabel(QString("FX%1").arg(adjustment_labels->count() + 1));
                label->setAlignment(Qt::AlignCenter);
                label->setFixedHeight(Tracks::adjustment_row);
                adjustment_labels->insertWidget(0, label);
            }
            for (auto *label : video_labels)
                label->setVisible(!project.video_clips.isEmpty());
            for (auto *label : audio_labels)
                label->setVisible(show_audio);
            const int top = Tracks::extra_top + tracks->video_height() + (show_audio ? 2 * Tracks::extra_height : 0);
            automation->move(0, top);
            const int extra = automation->isHidden() ? 0 : automation->height();
            gutter->setFixedWidth(extra ? 192 : 34);
            time_header->setFixedSize(gutter->width(), tracks->ruler->height());
            headers->setFixedSize(gutter->width(), top + extra);
            tracks->setFixedHeight(top + extra);
            // Keep the viewport aligned with the track labels in a tall dock.
            scroll->updateGeometry();
            if (reveal)
                QTimer::singleShot(0, this, [this] { scroll->verticalScrollBar()->setValue(scroll->verticalScrollBar()->maximum()); });
        }

        void Editor::refresh() {
            updating = true;
            tracks->cancel_trim();
            if (tracks->pinned_range && status->text().startsWith("In "))
                status->clear();
            tracks->pinned_range = false;
            tracks->range_first = tracks->range_end = 0;
            // Markers are timeline positions. Keep them when video clips are
            // reordered, but drop positions beyond a shortened edit.
            auto &markers = project.beat_markers;
            const auto last = std::lower_bound(markers.cbegin(), markers.cend(), project.frames());
            if (last != markers.cend())
                markers.resize(int(last - markers.cbegin()));
            if (markers.isEmpty())
                project.peak_markers = false;
            project.constrain_marks();
            marks->setEnabled(!project.clips.isEmpty());
            queue_window->set_has_clips(!project.clips.isEmpty());
            beats->setEnabled(!project.clips.isEmpty());
            random_fx->setEnabled(!project.clips.isEmpty());
            adjustments->setEnabled(!project.clips.isEmpty());
            transitions->setEnabled(project.clips.size() >= 2);
            beats->setText(markers.isEmpty() ? "Beats..." : QString(project.peak_markers ? "Beats (%1 peaks)..." : "Beats (%1)...").arg(markers.size()));
            previous_marker->setVisible(!markers.isEmpty() || !project.marks.isEmpty());
            next_marker->setVisible(!markers.isEmpty() || !project.marks.isEmpty());
            setWindowTitle("ACMXVK Timeline  /  " + (filename.isEmpty() ? QString("Untitled") : basename(filename)) + (dirty ? " *" : ""));
            undo->setEnabled(!undo_stack.isEmpty());
            redo->setEnabled(!redo_stack.isEmpty());
            const auto set = [](QComboBox *box, const QString &text) {
                if (box->findText(text) < 0)
                    box->addItem(text);
                box->setCurrentText(text);
            };
            set(size, QString("%1x%2").arg(project.size.width()).arg(project.size.height()));
            set(fps, QString::number(project.fps));
            export_video->setText("Render " + project.output.container.toUpper() + "...");
            export_video->setToolTip("Render the full timeline   /   " + project.output.encoder + " / " + project.output.audio);
            const int current = bin->currentRow();
            bin->clear();
            for (const auto &m : project.media) {
                auto *entry = new QListWidgetItem(basename(m.path) + "\n" + (m.image ? QString("Still image") : timecode(qRound(m.seconds * project.fps), project.fps)), bin);
                entry->setToolTip(m.path);
                entry->setIcon(tracks->thumbnails.value(m.path));
            }
            next_thumbnail();
            tracks->waveforms.refresh(project, tools.ffmpeg);
            tracks->automation->refresh();
            layout_tracks(false);
            bin->setCurrentRow(current >= 0 && current < bin->count() ? current : bin->count() - 1);
            tracks->fit(scroll->viewport()->width(), zoom->value());
            updating = false;
            tracks->selected = -1;
            select(state.frame);
            refresh_previews();
        }

        void Editor::load_library() {
            tracks->automation->load_library();
            QStringList entries;
            QString error;
            shaders.clear();
            shader_results->setToolTip(project.library);
            if (!acmx2::load_shader_manifest(project.library, entries, error)) {
                status->setText("Choose a compiled shader library. " + error);
            } else {
                for (const auto &name : entries)
                    if (name.endsWith(".spv", Qt::CaseInsensitive))
                        shaders.append(name);
                if (shaders.isEmpty())
                    status->setText("Build the source library with Playback > Build or choose an existing compiled library.");
            }
            const QSignalBlocker block(shader_search);
            shader_search->clear();
            filter_shaders();
        }

        void Editor::filter_shaders() {
            const QString query = shader_search->text().trimmed();
            matches->setStringList(query.isEmpty() ? shaders : shaders.filter(query, Qt::CaseInsensitive));
            const int count = matches->rowCount();
            match_count->setText(count ? QString("%1 / %2").arg(count).arg(shaders.size()) : "No matches");
            shader_results->setCurrentIndex(matches->index(0));
            add_pass->setEnabled(count > 0);
        }

        void Editor::configure_dream() {
            stop_monitor();
            const auto &clip = project.clips.at(tracks->selected);
            auto settings = clip.dream;
            if (settings.model_file.isEmpty()) {
                settings.enabled = true;
                const auto bundled = QDir(tools.assets).filePath("models/deep-dream-vgg16.pt");
                if (QFileInfo(bundled).isFile())
                    settings.model_file = bundled;
            }
            DeepDreamSettingsDialog dialog(!clip.gpu.isEmpty() && clip.dnn.isEmpty(), this, &settings);
            dialog.setWindowTitle(QString("Clip %1  /  Deep Dream").arg(tracks->selected + 1));
            if (dialog.exec() == QDialog::Accepted) {
                const auto result = dialog.configuration();
                alter([&](Clip &c) { c.dream = result; });
            } else {
                inspect();
            }
        }

        void Editor::inspect() {
            updating = true;
            const int i = tracks->selected;
            inspector->setEnabled(i >= 0);
            presets->setEnabled(i >= 0);
            const int count = i >= 0 ? project.clips[i].animation.count() : 0;
            keyframes->setText(count ? QString("Keyframes (%1)...").arg(count) : "Keyframes...");
            chain->clear();
            if (i >= 0) {
                const Clip &c = project.clips[i];
                const bool held = c.timing.hold > 0;
                const auto kind = project.media.at(c.source).image ? "Still image" : "Freeze frame";
                inspector->setWindowTitle(QString("Clip %1   /   ").arg(i + 1) + (held ? kind + QString("   /   %1 frames").arg(c.frames()) :
                                    "Source frames" + (c.timing.active() ? "   /   " + c.timing.label() : QString())));
                freeze->setVisible(!held);
                speed->setText(held ? "Duration..." : "Speed...");
                speed->setIcon(timeline_icon(held ? "duration" : "speed"));
                speed->setToolTip(held ? "Set the length of this still in seconds or frames." : "Change the clip playback speed or play it backwards.");
                in->setEnabled(!held);
                out->setEnabled(!held);
                const auto morph_keys = c.animation.curves.value("morph").size();
                effect_mask->setText(c.mask.active() ? "Mask on..." : "Mask...");
                effect_mask->setStyleSheet(c.mask.active() ? "QPushButton {background:#245681; border-color:#5d92c9;}" : "");
                morph->setText(c.morphing() ? QString("Morph (%1 %2)...").arg(morph_keys).arg(morph_keys == 1 ? "key" : "keys") : "Shader morph...");
                morph->setStyleSheet(c.morphing() ? "QPushButton {background:#245681; border-color:#5d92c9;}" : "");
                const int minimum = 1 + c.transition.frames + (i ? project.clips[i - 1].transition.frames : 0);
                const int ticks = (minimum - 1) * c.timing.percent;
                in->setRange(0, held ? c.in : c.out - (ticks + c.timing.high) / 100 - 1);
                out->setRange(held ? c.out : c.in + (ticks + c.timing.low) / 100 + 1, project.source_frames(c.source));
                in->setValue(c.in);
                out->setValue(c.out);
                mute->setChecked(c.mute);
                history->setEnabled(project.processing.history == "clip");
                history->setChecked(history->isEnabled() ? c.history : project.processing.history == "all");
                history->setToolTip(history->isEnabled() ? "Use the history size and delay from Timeline Properties." : "Overridden by Timeline Properties. Select Follow each clip to edit this setting.");
                dnn->setCurrentIndex(dnn->findData(c.dnn));
                model->setText(c.model);
                model->setToolTip(c.model);
                gpu->setText(c.gpu);
                const auto &d = c.dream;
                dream_enabled->setChecked(d.enabled);
                clear_dream->setEnabled(!d.model_file.isEmpty());
                dream_summary->setToolTip(d.model_file);
                if (d.model_file.isEmpty()) {
                    dream_summary->setText("Choose a TorchScript model and layer for this clip.");
                } else {
                    const auto temporal = d.deep_original ? QString("Independent frames") : QString("Feedback %1").arg(d.feedback);
                    dream_summary->setText(QString("%1\nLayer %2  /  Iterations %3\nStrength %4  /  %5").arg(basename(d.model_file), d.layer).arg(d.iterations).arg(d.strength).arg(temporal));
                }
                for (const QString &name : c.shaders) {
                    auto *item = new QListWidgetItem(name, chain);
                    if (!shaders.contains(name)) {
                        item->setForeground(QColor("#ff8466"));
                        item->setToolTip("Missing from this library");
                    }
                }
                chain->setCurrentRow(chain->count() - 1);
            } else {
                inspector->setWindowTitle("Select a clip");
                dream_enabled->setChecked(false);
                dream_summary->clear();
                dream_summary->setToolTip({});
            }
            updating = false;
        }

        void Editor::manage_marks(MarkAction action, int index) {
            if (project.clips.isEmpty() || exporting)
                return;
            stop_monitor();
            Project edited = project;
            if (!edit_marks(this, edited, state.frame, tracks->range_first, tracks->range_end, action, index))
                return;
            if (edited.marks != project.marks) {
                snapshot();
                project.marks = edited.marks;
                refresh();
            }
            if (index >= 0)
                select_mark(index);
            else
                status->setText("Label deleted. Undo restores it.");
        }

        void Editor::select_mark(int index) {
            tracks->pinned_range = false;
            const auto &mark = project.marks.at(index);
            tracks->range_first = mark.region() ? mark.first : 0;
            tracks->range_end = mark.region() ? mark.end : 0;
            select(mark.first);
            status->setText((mark.region() ? "Region   " : "Marker   ") + mark.name + "   /   " + timecode(mark.first, project.fps) +
                            (mark.region() ? " to " + timecode(mark.end, project.fps) : QString()));
        }

        void Editor::jump_marker(bool forward) {
            const auto markers = project.marker_positions();
            if (markers.isEmpty())
                return;
            int frame;
            if (forward) {
                const auto it = std::upper_bound(markers.cbegin(), markers.cend(), state.frame);
                frame = it == markers.cend() ? markers.first() : *it;
            } else {
                const auto it = std::lower_bound(markers.cbegin(), markers.cend(), state.frame);
                frame = it == markers.cbegin() ? markers.last() : *(it - 1);
            }
            // Keep an In point while the user seeks to a marker to set Out.
            if (tracks->pinned_range) {
                select(frame);
                return;
            }
            for (int i = 0; i < project.marks.size(); ++i) {
                if (project.marks[i].first == frame) {
                    select_mark(i);
                    return;
                }
            }
            tracks->range_first = tracks->range_end = 0;
            select(frame);
        }

        void Editor::select(int pos, bool decode) {
            if (decode)
                stop_monitor();
            tracks->head = state.frame = qBound(0, pos, std::max(0, project.frames() - 1));
            tracks->ruler->update();
            if (decode && (status->text().startsWith("Marker   ") || status->text().startsWith("Region   ")))
                status->clear();
            tracks->automation->set_view(state.frame, tracks->scale);
            if (decode && !project.beat_markers.isEmpty()) {
                const auto &markers = project.beat_markers;
                const auto it = std::lower_bound(markers.cbegin(), markers.cend(), state.frame);
                if (it != markers.cend() && *it == state.frame)
                    status->setText(QString(project.peak_markers ? "Peak %1 of %2" : "Beat %1 of %2").arg(it - markers.cbegin() + 1).arg(markers.size()));
                else if (status->text().startsWith("Beat ") || status->text().startsWith("Peak "))
                    status->clear();
            }
            const int current = project.at(state.frame);
            cached_play->setEnabled(previews.find(state.frame) != nullptr);
            if (decode && current >= 0 && auto_preview->isChecked())
                preview_timer.start();
            if (tracks->selected != current || current < 0) {
                tracks->selected = current;
                inspect();
            }
            tracks->update();
            scroll->follow(qRound(state.frame * tracks->scale));
            clock->setText(timecode(state.frame, project.fps) + "   /   " + timecode(project.frames(), project.fps));
            if (current < 0)
                monitor->setText("Add videos or images to the media bin");
            else if (decode)
                debounce.start(85);
        }

        void Editor::alter(const std::function<void(Clip &)> &action) {
            if (updating || tracks->selected < 0)
                return;
            snapshot();
            action(project.clips[tracks->selected]);
            refresh();
        }

        void Editor::add_media(const QStringList &paths) {
            if (paths.isEmpty())
                return;
            stop_monitor();
            QVector<Media> imported;
            int images = 0;
            qint64 available = project.fps * 86400 - project.frames();
            QStringList errors;
            for (const QString &path : paths) {
                Media media;
                const QString error = read_media(path, media);
                if (!error.isEmpty()) {
                    errors << error;
                    continue;
                }
                if (media.image)
                    ++images;
                else
                    available -= std::max(1, qRound(media.seconds * project.fps));
                imported.append(media);
            }
            if (!errors.isEmpty())
                QMessageBox::warning(this, "Import media", errors.join("\n"));
            if (imported.isEmpty())
                return;
            if (available < images) {
                QMessageBox::warning(this, "Import media", "The selected files would exceed the 24-hour timeline limit.");
                return;
            }
            bool insert = false;
            int duration = 3 * project.fps;
            if (images && !edit_duration(this, images == 1 ? "Image duration" : "Duration per image", duration, project.fps, 1,
                                         int(available / images), !project.clips.isEmpty() && images == imported.size() ? &insert : nullptr))
                return;
            Project edited = project;
            const int first = insert ? state.frame : project.frames();
            int position = first;
            for (const auto &media : imported) {
                int index = 0;
                while (index < edited.media.size() && edited.media.at(index).path != media.path)
                    ++index;
                if (index == edited.media.size())
                    edited.media.append(media);
                if (media.image) {
                    if (const auto error = edited.insert_hold(position, duration, index); !error.isEmpty()) {
                        QMessageBox::warning(this, "Insert image", error);
                        return;
                    }
                    position += duration;
                } else {
                    const int length = edited.source_frames(index);
                    edited.clips.append(Clip{index, 0, length});
                    position += length;
                }
            }
            snapshot();
            project = edited;
            state.frame = first;
            refresh();
        }

        void Editor::append(int source) {
            if (source < 0 || source >= project.media.size() || project.frames() + project.source_frames(source) > project.fps * 86400)
                return;
            stop_monitor();
            Project edited = project;
            const int first = project.frames();
            if (project.media.at(source).image) {
                int duration = 3 * project.fps;
                if (!edit_duration(this, "Image duration", duration, project.fps, 1, project.fps * 86400 - first))
                    return;
                if (const auto error = edited.insert_hold(first, duration, source); !error.isEmpty()) {
                    status->setText(error);
                    return;
                }
            } else
                edited.clips.append(Clip{source, 0, project.source_frames(source)});
            snapshot();
            state.frame = first;
            project = edited;
            refresh();
        }

        void Editor::shift(int src, int dst) {
            if (src < 0 || dst < 0 || dst >= project.clips.size() || src == dst)
                return;
            // A transition belongs to the pair. Remove only broken joins.
            Project edited = project;
            for (int left : {src - 1, src, dst < src ? dst - 1 : dst})
                if (left >= 0)
                    edited.clips[left].transition = {};
            const bool removed = edited.frames() != project.frames();
            if (edited.frames() > 86400 * project.fps) {
                status->setText("Moving this clip would exceed 24 hours.");
                return;
            }
            snapshot();
            project = edited;
            project.clips.move(src, dst);
            state.frame = project.start(dst);
            refresh();
            if (removed)
                status->setText("Removed transitions between clips that are no longer adjacent. Undo restores them.");
        }

        void Editor::cut() {
            if (tracks->selected < 0 || state.frame == project.start(tracks->selected)) {
                status->setText("Place the playhead inside a clip to split it.");
                return;
            }
            Project edited = project;
            if (!edited.split(state.frame)) {
                status->setText("Leave at least one frame after the transition before splitting.");
                return;
            }
            snapshot();
            project = edited;
            refresh();
            status->setText("Split at " + timecode(state.frame, project.fps) + ". The right section is selected.");
        }

        void Editor::bind_shortcuts(QTabWidget *tabs, QCheckBox *snap) {
            using Keys = TimelineShortcuts;
            keys->bind("Playback", "Play or pause", {"Space"}, [this] { play->click(); });
            keys->bind("Playback", "Rewind at 1x, 2x or 4x", {"J"}, [this] { shuttle(-1); });
            keys->bind("Playback", "Pause", {"K"}, [this] {
                if (playing)
                    stop_monitor();
            });
            keys->bind("Playback", "Forward at 1x, 2x or 4x", {"L"}, [this] { shuttle(1); });
            keys->bind("Playback", "Preview effects from playhead", {"P"}, [this] { request_preview(PreviewMode::FromPlayhead); });
            const auto seek = [this](const QString &label, const QString &key, std::function<int(int)> position) {
                keys->bind("Navigate", label, {key}, [this, position] {
                    if (tracks->selected >= 0)
                        select(position(tracks->selected));
                }, Keys::Repeat);
            };
            seek("Back one frame", "Left", [this](int) { return state.frame - 1; });
            seek("Forward one frame", "Right", [this](int) { return state.frame + 1; });
            seek("Back one second", "Shift+Left", [this](int) { return state.frame - project.fps; });
            seek("Forward one second", "Shift+Right", [this](int) { return state.frame + project.fps; });
            seek("Clip start", "Home", [this](int i) { return project.start(i); });
            seek("Clip last frame", "End", [this](int i) { return project.start(i + 1) - 1; });
            seek("Timeline start", "Ctrl+Home", [](int) { return 0; });
            seek("Timeline last frame", "Ctrl+End", [this](int) { return project.frames() - 1; });
            seek("Previous cut", "Ctrl+Left", [this](int i) {
                const int first = project.start(i);
                return i && state.frame == first ? project.start(i - 1) : first;
            });
            seek("Next cut", "Ctrl+Right", [this](int i) { return project.start(i + 1); });
            keys->bind("Range", "Set In at playhead", {"I"}, [this] {
                set_range(state.frame, tracks->range_end > state.frame ? tracks->range_end : project.frames());
            });
            keys->bind("Range", "Include playhead as last frame", {"O"}, [this] {
                set_range(tracks->range_first <= state.frame ? tracks->range_first : 0, state.frame + 1);
            });
            keys->bind("Range", "Select current clip", {"Shift+Z"}, [this] {
                const int i = tracks->selected;
                if (i >= 0)
                    set_range(project.start(i), project.start(i + 1));
            });
            keys->bind("Range", "Clear selection", {"Ctrl+Shift+X"}, [this] { set_range(0, 0); });
            seek("Range start", "Shift+I", [this](int) { return tracks->range_end ? tracks->range_first : state.frame; });
            seek("Range last frame", "Shift+O", [this](int) { return tracks->range_end ? tracks->range_end - 1 : state.frame; });
            keys->bind("Range", "Play selection", {"Ctrl+Space"}, [this] { play_source({1, tracks->range_end}); });
            keys->bind("Range", "Loop selection", {"Ctrl+Shift+Space"}, [this] { play_source({1, tracks->range_end, true}); });
            keys->bind("View", "Zoom in", {"Ctrl++", "Ctrl+=", "Ctrl+Shift++"}, [this] {
                zoom->setValue(qRound(zoom->value() * 1.25));
            }, Keys::Repeat);
            keys->bind("View", "Zoom out", {"Ctrl+-"}, [this] { zoom->setValue(qRound(zoom->value() / 1.25)); }, Keys::Repeat);
            keys->bind("View", "Fit timeline", {"Ctrl+0"}, [this] { zoom->setValue(100); });
            keys->bind("Edit", "Toggle snapping", {"S"}, [snap] { snap->toggle(); });
            const auto focus_panel = [](QWidget *content) {
                auto *dock = content->parentWidget();
                dock->show();
                dock->raise();
                dock->window()->activateWindow();
            };
            keys->bind("Workspace", "Find a shader", {"Ctrl+F"}, [this, tabs, focus_panel] {
                if (tracks->selected < 0) {
                    status->setText("Select a clip to search for shaders.");
                    return;
                }
                focus_panel(inspector);
                tabs->setCurrentIndex(0);
                shader_search->setFocus();
                shader_search->selectAll();
            }, Keys::Command);
            keys->bind("Workspace", "Focus timeline", {"F6"}, [this, focus_panel] {
                focus_panel(scroll->parentWidget());
                tracks->setFocus();
            }, Keys::Command);
        }

        void Editor::set_range(int first, int end) {
            if (tracks->selected < 0)
                return;
            if (transport_mode.end > 0)
                stop_monitor();
            tracks->pinned_range = end > first;
            tracks->range_first = first;
            tracks->range_end = end;
            tracks->ruler->update();
            tracks->update();
            status->setText(end > first ? QString("In %1   /   Out %2 (excluded)   /   %3 frames   /   Ctrl+Space to play")
                                              .arg(timecode(first, project.fps), timecode(end, project.fps)).arg(end - first)
                                        : QString("Range cleared."));
        }

        void Editor::play_source(Transport mode) {
            if (tracks->selected < 0)
                return;
            if (mode.end == 0) {
                status->setText("Set a range with I and O, or press Shift+Z for the current clip.");
                return;
            }
            stop_monitor();
            if (mode.end > 0)
                select(tracks->range_first, false);
            transport_mode = mode;
            set_playing(true);
            show_video();
        }

        void Editor::shuttle(int direction) {
            const int rate = playing && transport_mode.rate * direction > 0 ? std::abs(transport_mode.rate) : 0;
            play_source({direction * (rate == 1 ? 2 : rate == 2 ? 4 : 1)});
        }

        void Editor::stop_monitor() {
            preview_timer.stop();
            autoplay = pending_preview = false;
            debounce.stop();
            set_playing(false);
            if (transport_mode.rate != 1 || transport_mode.end > 0)
                viewer->setWindowTitle("Source monitor");
            transport_mode = {};
            if (playback) {
                playback->requestInterruption();
                playback->wait();
                playback->deleteLater();
                playback = nullptr;
            }
            if (decoder) {
                decoder->disconnect(this);
                if (decoder->state() == QProcess::NotRunning) {
                    decoder->deleteLater();
                } else {
                    connect(decoder, qOverload<int, QProcess::ExitStatus>(&QProcess::finished), decoder, &QObject::deleteLater);
                    decoder->kill();
                }
                decoder = nullptr;
            }
        }

        void Editor::show_video(const QString &file, int origin) {
            const int i = tracks->selected;
            if (i < 0)
                return;
            const bool proxy = !file.isEmpty();
            QString title = proxy ? "Effects preview" : "Source monitor";
            if (transport_mode.rate != 1)
                title += QString("   /   %1x   /   Silent").arg(transport_mode.rate);
            else if (transport_mode.end > 0)
                title += transport_mode.loop ? "   /   Loop selection" : "   /   Play selection";
            viewer->setWindowTitle(title);
            const auto display = [this](const QImage &image) {
                monitor_frame = image;
                monitor->setPixmap(QPixmap::fromImage(image.scaled(monitor->size(), Qt::KeepAspectRatio, Qt::SmoothTransformation)));
            };
            if (playing) {
                auto *player = playback = new Playback(project, state.frame, file, tools.ffmpeg, this, origin, transport_mode);
                connect(player, &Playback::frameReady, this, [this, player, display](int frame, const QImage &image) {
                    if (player == playback) {
                        display(image);
                        select(frame, false);
                    }
                });
                connect(player, &Playback::message, console, &Console::append);
                connect(player, &Playback::audioUnavailable, this, [this, player](const QString &reason) {
                    if (player == playback) {
                        status->setText("Playing without sound. " + reason);
                        console->append(status->text());
                    }
                });
                connect(player, &QThread::finished, this, [this, player, proxy] {
                    if (player != playback)
                        return;
                    const QString error = player->error;
                    stop_monitor();
                    if (!error.isEmpty()) {
                        status->setText("Playback failed. " + error);
                        console->append(status->text());
                    } else if (proxy)
                        status->setText("Effects preview finished. Play and scrub show the unprocessed source.");
                });
                player->start();
                return;
            }
            // Scrubbing only needs one image and never opens an audio device.
            const Clip &clip = project.clips[i];
            const auto args = monitor_video_args(project.media[clip.source], clip.source_frame(state.frame - project.start(i)), 1, project.fps);
            auto *proc = decoder = new QProcess(this);
            connect(proc, &QProcess::errorOccurred, this, [this, proc](QProcess::ProcessError error) {
                if (error == QProcess::FailedToStart) {
                    console->append("Monitor: " + proc->errorString());
                    monitor->setText("FFmpeg unavailable. Select FFmpeg path in the media bin.");
                    stop_monitor();
                }
            });
            connect(proc, qOverload<int, QProcess::ExitStatus>(&QProcess::finished), this, [this, proc, display](int code, QProcess::ExitStatus) {
                decoder = nullptr;
                proc->deleteLater();
                const auto errors = QString::fromLocal8Bit(proc->readAllStandardError()).trimmed();
                if (!errors.isEmpty())
                    console->append("Monitor: " + errors);
                const auto rgb = proc->readAllStandardOutput();
                if (code || rgb.size() != 640 * 360 * 3)
                    monitor->setText(errors.isEmpty() ? "Could not decode frame." : errors.right(300));
                else
                    display(QImage(reinterpret_cast<const uchar *>(rgb.constData()), 640, 360, 640 * 3, QImage::Format_RGB888).copy());
            });
            console->append(tool_command(tools.ffmpeg, args));
            proc->start(tools.ffmpeg, args);
        }

        void Editor::show_log() {
            console->show();
            console->raise();
            log_toggle->setText("Hide log");
        }

        void Editor::refresh_previews() {
            previews.prune(project, tools);
            if (previews.busy() && !previews.active.matches(project, tools))
                cancelled = true;
            cached_play->setEnabled(previews.find(state.frame) != nullptr);
            tracks->update();
        }

        void Editor::play_cached() {
            stop_monitor();
            const auto item = previews.use(state.frame);
            if (item.file.isEmpty())
                return;
            if (state.frame == item.end - 1)
                select(item.first, false);
            console->append("Playing cached preview  /  " + item.file);
            status->setText("Playing processed preview");
            set_playing(true);
            show_video(item.file, item.first);
        }

        void Editor::request_preview(PreviewMode mode) {
            const bool manual = mode != PreviewMode::Automatic;
            if (exporting || project.clips.isEmpty()) {
                if (manual)
                    status->setText("Add a video or image before previewing.");
                return;
            }
            if (manual)
                stop_monitor();
            else if (playing || !auto_preview->isChecked())
                return;
            refresh_previews();
            if (previews.find(state.frame, mode == PreviewMode::FromPlayhead)) {
                if (manual)
                    play_cached();
                return;
            }
            if (previews.busy()) {
                if (manual) {
                    if (!cancelled && previews.active.first == state.frame)
                        autoplay = true;
                    else {
                        pending_preview = true;
                        cancelled = true;
                    }
                } else if (cancelled || !previews.active.contains(state.frame)) {
                    preview_timer.start();
                }
                return;
            }
            if (!previews.storage.isValid() || !QFileInfo(tools.ffmpeg).isExecutable()) {
                status->setText(previews.storage.isValid() ? "Choose FFmpeg path in the media bin to preview." : previews.storage.errorString());
                console->append(status->text());
                return;
            }
            const auto job = preview_job(project, state.frame);
            previews.begin(job, tools);
            autoplay = manual;
            tracks->update();
            start_job({job, tools, previews.active.file}, true);
        }

        void Editor::preview_finished(const QString &error) {
            const int first = previews.active.first;
            const bool valid = previews.finish(project, tools, !cancelled && error.isEmpty());
            const bool play_now = valid && autoplay && state.frame == first && !playing;
            autoplay = false;
            cached_play->setEnabled(previews.find(state.frame) != nullptr);
            tracks->update();
            if (pending_export) {
                auto request = std::move(*pending_export);
                pending_export.reset();
                start_job(std::move(request), false);
                return;
            }
            if (pending_preview) {
                pending_preview = false;
                request_preview(PreviewMode::FromPlayhead);
                return;
            }
            QString message;
            if (valid)
                message = "Preview ready at " + timecode(first, project.fps);
            else if (cancelled)
                message = "Preview cancelled";
            else if (error.isEmpty())
                message = "Preview discarded because its inputs changed.";
            else
                message = "Preview failed. " + error;
            console->append(message);
            if (!playing)
                status->setText(message.section('\n', 0, 0));
            if (play_now && (!QApplication::activeModalWidget() || QApplication::activeModalWidget() == this))
                play_cached();
        }

        void Editor::export_project(bool region, bool enqueue) {
            if (exporting || project.clips.isEmpty()) {
                status->setText("Add a video or image before rendering.");
                return;
            }
            stop_monitor();
            QWidget *owner = enqueue ? static_cast<QWidget *>(queue_window) : this;
            if (!QFileInfo(tools.ffmpeg).isExecutable()) {
                console->append("FFmpeg executable unavailable: " + tools.ffmpeg);
                QMessageBox::warning(owner, "FFmpeg required", "Choose the FFmpeg executable using FFmpeg path in the media bin.");
                return;
            }
            const auto &out = project.output;
            RenderRequest request{project, tools, {}, {}, filename.isEmpty() ? QString("Untitled") : basename(filename)};
            QString suggested;
            if (region) {
                TimelineMark range{{}, tracks->range_first, tracks->range_end};
                if (!choose_render_region(owner, project, state.frame, range))
                    return;
                const int count = range.end - range.first;
                request.job = project.range(range.first, count);
                request.region = range.name + "  /  " + timecode(range.first, project.fps) + " to " + timecode(range.end, project.fps)
                                 + QString(" (Out excluded)  /  %1 frame%2").arg(count).arg(count == 1 ? "" : "s");
                suggested = QString("region-%1-%2.%3").arg(range.first).arg(range.end).arg(out.container);
            }
            const QString title = region ? "Render region to a new " : "Render timeline to a new ";
            auto &destination = request.destination;
            destination = QFileDialog::getSaveFileName(owner, title + out.container.toUpper(), suggested, out.encoder + " video (*." + out.container + ")", nullptr, QFileDialog::DontConfirmOverwrite);
            if (destination.isEmpty())
                return;
            if (!destination.endsWith("." + out.container, Qt::CaseInsensitive))
                destination += "." + out.container;
            const auto issue = enqueue ? queue.add(request) : queue.check_destination(destination);
            if (!issue.isEmpty()) {
                QMessageBox::warning(owner, "Render destination", issue);
                return;
            }
            if (enqueue) {
                queue_window->refresh(queue.entries().size() - 1);
                status->setText("Queued  /  " + destination);
                return;
            }
            begin_export(std::move(request));
        }

        void Editor::begin_export(RenderRequest request) {
            stop_monitor();
            exporting = true;
            keys->exporting = true;
            queue_window->set_exporting(true);
            workspace->setEnabled(false);
            panels->set_locked(true);
            setAcceptDrops(false);
            show_log();
            if (queue.running() && queue_window->isVisible())
                queue_window->raise();
            // Let the preview release the GPU and its scratch files first.
            if (previews.busy()) {
                pending_export = std::move(request);
                cancelled = true;
                cancel->setEnabled(false);
                status->setText("Stopping preview before export...");
                return;
            }
            start_job(std::move(request), false);
        }

        void Editor::start_job(RenderRequest request, bool preview) {
            const auto &destination = request.destination;
            const auto &region = request.region;
            cancelled = false;
            if (queue.running())
                queue_window->job_started();
            status->setText(preview ? "Preparing background preview..." : "Checking media...");
            console->append("\n[" + QTime::currentTime().toString("HH:mm:ss") + "] " + (preview ? "Preview" : "Render") + "  /  " + destination);
            if (!region.isEmpty())
                console->append("Region  /  " + region);
            progress->setRange(0, 0);
            progress->reset();
            progress->show();
            cancel->setEnabled(true);
            cancel->show();
            auto *watch = new QFutureWatcher<QString>(this);
            connect(watch, &QFutureWatcher<QString>::finished, this, [this, preview, destination, region, watch] {
                progress->hide();
                cancel->hide();
                const QString result = watch->result();
                watch->deleteLater();
                if (preview) {
                    preview_finished(result);
                    return;
                }
                const bool batch = queue.running();
                if (batch) {
                    const auto message = result.isEmpty() ? QString("Rendered") : cancelled ? QString("Cancelled") : result.section('\n', 0, 0);
                    console->append(message + "  /  " + destination);
                    if (queue_window->job_finished(result, cancelled)) {
                        start_job(queue.entries().at(queue.current()).request, false);
                        return;
                    }
                }
                exporting = false;
                keys->exporting = false;
                queue_window->set_exporting(false);
                workspace->setEnabled(true);
                panels->set_locked(false);
                setAcceptDrops(true);
                if (batch) {
                    const QString title = queue.waiting() ? "Render queue stopped" : "Render queue finished";
                    const auto summary = queue_window->summary();
                    console->append(title + "  /  " + summary);
                    status->setText(summary);
                    queue_window->show();
                    queue_window->raise();
                    QMessageBox box(queue.failed ? QMessageBox::Warning : QMessageBox::Information, title, summary, QMessageBox::Ok, queue_window);
                    if (queue.failed || queue.cancelled)
                        box.setInformativeText("Select a failed or cancelled job in the queue to review it or retry.");
                    box.exec();
                    return;
                }
                if (!result.isEmpty()) {
                    status->setText(cancelled ? "Render cancelled" : "Render failed");
                    // The process output has already streamed to the console.
                    console->append(cancelled ? "Render cancelled" : result.section('\n', 0, 0));
                    if (!cancelled) {
                        QMessageBox box(QMessageBox::Warning, "Timeline render", result.section('\n', 0, 0), QMessageBox::Ok, this);
                        box.setDetailedText(result);
                        box.exec();
                    }
                } else {
                    console->append("Rendered  /  " + destination);
                    status->setText("Rendered  /  " + destination);
                    status->setToolTip(destination);
                    QMessageBox done(QMessageBox::Information, "Render complete", "Your video has been saved.", QMessageBox::Ok, console->isVisible() ? console->window() : this);
                    done.setTextFormat(Qt::PlainText);
                    done.setInformativeText((region.isEmpty() ? QString() : region + "\n") + QDir::toNativeSeparators(destination));
                    auto *folder = done.addButton("Open folder", QMessageBox::ActionRole);
                    done.setDefaultButton(QMessageBox::Ok);
                    done.exec();
                    if (done.clickedButton() == folder)
                        QDesktopServices::openUrl(QUrl::fromLocalFile(QFileInfo(destination).absolutePath()));
                }
            });
            worker = QtConcurrent::run([this, request = std::move(request)] {
                const auto report = [this](int step, int total, const QString &label) {
                    QMetaObject::invokeMethod(
                        this,
                        [this, step, total, label] {
                            if ((exporting || previews.busy()) && !cancelled) {
                                if (!playing)
                                    status->setText(exporting ? label : "Preview  /  " + label);
                                progress->setMaximum(total);
                                progress->setValue(step);
                                if (queue.running())
                                    queue_window->report(step, total, label);
                            }
                        },
                        Qt::QueuedConnection);
                };
                return acmxvk::timeline::render(request.job, request.tools, request.destination, cancelled, report, [this](const QString &text) { QMetaObject::invokeMethod(this, [this, text] { console->append(text); }, Qt::QueuedConnection); });
            });
            watch->setFuture(worker);
        }

        void Editor::mark_dirty() {
            dirty = true;
            // Start on the first edit in a burst. Continuous adjustments must
            // not keep postponing the next recovery copy.
            if (!autosave_timer.isActive() || autosave_timer.remainingTime() > 2000)
                autosave_timer.start(2000);
            draft_status->setText("Autosave pending");
        }

        void Editor::autosave() {
            if (!dirty)
                return;
            if (writer) {
                autosave_timer.start(500);
                return;
            }
            if (!draft || !draft->locked())
                draft = std::make_unique<Recovery>();
            auto *file = draft.get();
            draft_status->setText("Autosaving...");
            draft_status->setToolTip(QDir::toNativeSeparators(file->path));
            writer = new QFutureWatcher<QString>(this);
            connect(writer, &QFutureWatcher<QString>::finished, this, [this] {
                const auto error = writer->result();
                writer->deleteLater();
                writer = nullptr;
                if (!error.isEmpty()) {
                    draft_status->setText("Autosave failed");
                    draft_status->setToolTip(error);
                    console->append("Autosave failed for " + draft->path + "\n" + error);
                    if (!autosave_timer.isActive())
                        autosave_timer.start(30000);
                } else if (!autosave_timer.isActive()) {
                    draft_status->setText("Autosaved " + QTime::currentTime().toString("HH:mm:ss"));
                }
            });
            const QString source = filename.isEmpty() ? recovered_from : filename;
            writer->setFuture(QtConcurrent::run([file, copy = state, source] {
                return file->write(copy.project, copy.frame, source);
            }));
        }

        void Editor::finish_autosave() {
            autosave_timer.stop();
            if (writer) {
                writer->disconnect(this);
                writer->waitForFinished();
                delete writer;
                writer = nullptr;
            }
        }

        void Editor::clear_draft() {
            // Never allow a finishing background write to recreate a draft
            // after Save, Discard or a successful project replacement.
            finish_autosave();
            if (draft && draft->locked()) {
                if (const auto error = draft->discard(); !error.isEmpty())
                    console->append("Could not remove recovery copy " + draft->path + "\n" + error);
            }
            draft.reset();
            recovered_from.clear();
            draft_status->clear();
            draft_status->setToolTip({});
        }

        bool Editor::recover(bool startup) {
            const auto copies = Recovery::pending();
            if (copies.isEmpty()) {
                if (!startup)
                    status->setText("No recovery copies from interrupted sessions.");
                return false;
            }
            stop_monitor();
            QDialog dialog(this);
            dialog.setWindowTitle("Recover timeline");
            dialog.resize(610, 280);
            auto *layout = new QVBoxLayout(&dialog);
            auto *help = new QLabel("Recover opens an unsaved copy and leaves the original project unchanged. Choose Later to keep editing and use Recover from the toolbar when ready.");
            help->setWordWrap(true);
            layout->addWidget(help);
            auto *list = new QListWidget;
            list->setHorizontalScrollBarPolicy(Qt::ScrollBarAlwaysOff);
            for (const auto &copy : copies) {
                auto *item = new QListWidgetItem(copy.label, list);
                item->setToolTip(copy.source.isEmpty() ? copy.label : QDir::toNativeSeparators(copy.source));
                item->setData(Qt::UserRole, copy.id);
            }
            list->setCurrentRow(0);
            list->setTextElideMode(Qt::ElideMiddle);
            layout->addWidget(list, 1);
            auto *buttons = new QDialogButtonBox;
            auto *remove = buttons->addButton("Discard copy...", QDialogButtonBox::DestructiveRole);
            auto *later = buttons->addButton("Later", QDialogButtonBox::RejectRole);
            auto *restore = buttons->addButton("Recover", QDialogButtonBox::AcceptRole);
            restore->setDefault(true);
            layout->addWidget(buttons);
            connect(later, &QPushButton::clicked, &dialog, &QDialog::reject);
            connect(remove, &QPushButton::clicked, &dialog, [&] {
                auto *item = list->currentItem();
                if (!item || QMessageBox::question(&dialog, "Discard recovery copy", "Permanently discard this recovery copy?\n\n" + item->text(),
                                                   QMessageBox::Yes | QMessageBox::No, QMessageBox::No) != QMessageBox::Yes)
                    return;
                Recovery selected(item->data(Qt::UserRole).toUuid());
                if (const auto error = selected.discard(); !error.isEmpty()) {
                    QMessageBox::warning(&dialog, "Discard recovery copy", error);
                    return;
                }
                delete list->takeItem(list->currentRow());
                if (!list->count())
                    dialog.reject();
            });
            State restored;
            QString source;
            bool relinked = false;
            std::unique_ptr<Recovery> selected;
            const auto recover_copy = [&] {
                if (!list->currentItem())
                    return;
                relinked = false;
                auto file = std::make_unique<Recovery>(list->currentItem()->data(Qt::UserRole).toUuid());
                bool aborted = false;
                const auto issue = file->restore(restored.project, restored.frame, source, [&](MediaLinks &links) {
                    aborted = !edit_media_links(&dialog, links, true);
                    relinked = links.changed();
                    return !aborted;
                });
                if (aborted)
                    return;
                if (!issue.isEmpty()) {
                    QMessageBox::warning(&dialog, "Cannot recover timeline", issue + "\n\nThe recovery copy has been kept.\n" + file->path);
                    return;
                }
                selected = std::move(file);
                dialog.accept();
            };
            connect(restore, &QPushButton::clicked, &dialog, recover_copy);
            connect(list, &QListWidget::itemDoubleClicked, &dialog, recover_copy);
            if (dialog.exec() != QDialog::Accepted || !selected || !confirm())
                return false;
            clear_draft();
            draft = std::move(selected);
            recovered_from = source;
            state = std::move(restored);
            filename.clear();
            dirty = true;
            undo_stack.clear();
            redo_stack.clear();
            load_library();
            refresh();
            draft_status->setText("Recovered");
            draft_status->setToolTip(draft->path);
            if (relinked)
                mark_dirty();
            status->setText("Recovered unsaved edits. Use Save to choose a project file.");
            console->append("Recovered " + draft->path + (source.isEmpty() ? QString() : "\nOriginal project: " + source));
            return true;
        }

        bool Editor::save(bool choose) {
            QString path = filename;
            if (choose || path.isEmpty()) {
                path = QFileDialog::getSaveFileName(this, "Save timeline", filename, "ACMXVK timeline (*.acmxtimeline)");
                if (path.isEmpty())
                    return false;
                if (!path.endsWith(".acmxtimeline", Qt::CaseInsensitive))
                    path += ".acmxtimeline";
            }
            QSaveFile file(path);
            const QByteArray bytes = QJsonDocument(project.json(QFileInfo(path).absolutePath())).toJson();
            if (!file.open(QIODevice::WriteOnly) || file.write(bytes) != bytes.size() || !file.commit()) {
                QMessageBox::warning(this, "Save timeline", file.errorString());
                return false;
            }
            filename = path;
            clear_draft();
            dirty = false;
            // Saving changes neither the active range nor playback state.
            setWindowTitle("ACMXVK Timeline  /  " + basename(filename));
            return true;
        }

        bool Editor::confirm() {
            if (exporting)
                return false;
            stop_monitor();
            if (!dirty)
                return true;
            const auto answer = QMessageBox::question(this, "ACMXVK Timeline", "Save changes to the timeline?", QMessageBox::Save | QMessageBox::Discard | QMessageBox::Cancel);
            return answer == QMessageBox::Discard || (answer == QMessageBox::Save && save(false));
        }

        void Editor::open(const QString &recording) {
            const QString path = recording.isEmpty() ? QFileDialog::getOpenFileName(this, "Open timeline or performance", filename,
                "Timelines and performances (*.acmxtimeline *.acmxperformance);;Recorded performances (*.acmxperformance)") : recording;
            if (path.isEmpty() || !confirm())
                return;
            Project edit;
            const bool take = path.endsWith(".acmxperformance", Qt::CaseInsensitive);
            QString notice;
            bool aborted = false, relinked = false;
            const auto resolve = [&](MediaLinks &links) {
                aborted = !edit_media_links(this, links, true);
                relinked = links.changed();
                return !aborted;
            };
            const QString error = take ? import_performance(path, edit, notice, resolve) : load(path, edit, resolve);
            if (aborted)
                return;
            if (!error.isEmpty()) {
                QMessageBox::warning(this, "Open timeline", error);
                return;
            }
            clear_draft();
            state = {edit, 0};
            filename = take ? QString() : path;
            dirty = false;
            if (take || relinked)
                mark_dirty();
            undo_stack.clear();
            redo_stack.clear();
            load_library();
            refresh();
            if (take) {
                status->setText(notice);
                console->append(path + "\n" + notice);
            } else if (relinked)
                status->setText("Media relinked. Save the project to keep the new paths.");
        }

        void Editor::reject() {
            if (tracks->cancel_trim())
                return;
            if (exporting) {
                cancel->click();
                return;
            }
            if (queue.waiting() && QMessageBox::question(this, "Render queue",
                    QString("Closing the editor discards %1 waiting render job(s). Close anyway?").arg(queue.waiting()),
                    QMessageBox::Discard | QMessageBox::Cancel, QMessageBox::Cancel) != QMessageBox::Discard)
                return;
            if (confirm()) {
                panels->save_session();
                clear_draft();
                QDialog::reject();
            }
        }

        bool Editor::eventFilter(QObject *watched, QEvent *event) {
            if (watched == scroll->viewport() && event->type() == QEvent::Wheel && !exporting) {
                auto *wheel = static_cast<QWheelEvent *>(event);
                const int delta = wheel->angleDelta().y();
                if (wheel->modifiers() == Qt::ControlModifier && delta) {
                    auto *bar = scroll->horizontalScrollBar();
#if QT_VERSION >= QT_VERSION_CHECK(5, 14, 0)
                    const double x = wheel->position().x();
#else
                    const double x = wheel->pos().x();
#endif
                    const double frame = (x + bar->value()) / tracks->scale;
                    zoom->setValue(qRound(zoom->value() * std::pow(1.25, qBound(-8.0, delta / 120.0, 8.0))));
                    bar->setValue(qRound(frame * tracks->scale - x));
                    wheel->accept();
                    return true;
                }
            }
            if (watched == monitor && event->type() == QEvent::Resize && monitor->text().isEmpty() && !monitor_frame.isNull())
                monitor->setPixmap(QPixmap::fromImage(monitor_frame.scaled(monitor->size(), Qt::KeepAspectRatio, Qt::SmoothTransformation)));
            if (watched == scroll->viewport() && event->type() == QEvent::Resize)
                tracks->fit(scroll->viewport()->width(), zoom->value());
            return QDialog::eventFilter(watched, event);
        }

        void Editor::dragEnterEvent(QDragEnterEvent *event) {
            if (event->mimeData()->hasUrls())
                event->acceptProposedAction();
        }

        void Editor::dropEvent(QDropEvent *event) {
            QStringList files;
            for (const QUrl &url : event->mimeData()->urls())
                if (url.isLocalFile())
                    files << url.toLocalFile();
            add_media(files);
            event->acceptProposedAction();
        }
    } // namespace

    void open_editor(QWidget *parent, Tools tools, const QString &library, const QString &video, const QStringList &session_chain, const QString &performance) {
        tools.ffmpeg = QSettings("LostSideDead", "acmx2").value("timeline/ffmpeg").toString();
        if (tools.ffmpeg.isEmpty()) {
            QStringList paths{QCoreApplication::applicationDirPath()};
#ifdef Q_OS_WIN
            paths << "C:/msys64/ucrt64/bin";
#endif
            tools.ffmpeg = QStandardPaths::findExecutable("ffmpeg");
            if (tools.ffmpeg.isEmpty())
                tools.ffmpeg = QStandardPaths::findExecutable("ffmpeg", paths);
        }
        Editor editor(parent, tools, library, video, session_chain, performance);
        editor.exec();
    }
} // namespace acmxvk::timeline
