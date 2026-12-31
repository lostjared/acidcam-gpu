#include "timeline.hpp"
#include <algorithm>

namespace acmxvk::timeline {
    int ClipTiming::frames(int in, int out) const {
        if (hold)
            return hold;
        const int ticks = (out - in) * 100 - low - high;
        return ticks > 0 && percent > 0 ? (ticks + percent - 1) / percent : 0;
    }

    int ClipTiming::source_frame(int in, int out, int local) const {
        if (hold)
            return in;
        const int step = local * percent;
        return reverse ? out - 1 - (high + step) / 100 : in + (low + step) / 100;
    }

    int ClipTiming::extension(int in, int out, int limit, bool left) const {
        const int available = left != reverse ? in * 100 + low : (limit - out) * 100 + high;
        // On the trailing edge, fill the last partial frame before adding another.
        const int slack = frames(in, out) * percent - ((out - in) * 100 - low - high);
        return left ? available / percent : (available + percent - 1 - slack) / percent;
    }

    void ClipTiming::window(int &in, int &out, int first, int end, int limit) {
        if (hold) {
            hold = end - first;
            return;
        }
        const int a = in * 100 + low, b = out * 100 - high;
        const int tail = end == frames(in, out) ? b - a : end * percent;
        const int begin = std::max(0, reverse ? b - tail : a + first * percent);
        const int stop = std::min(limit * 100, reverse ? b - first * percent : a + tail);
        in = begin / 100;
        out = (stop + 99) / 100;
        low = begin - in * 100;
        high = out * 100 - stop;
    }

    bool ClipTiming::change_fps(int &in, int &out, int from, int to, int old_limit, int new_limit) {
        if (hold) {
            in = std::min(new_limit - 1, qRound(double(in) * to / from));
            out = in + 1;
            hold = std::max(1, qRound(double(hold) * to / from));
            return true;
        }
        const auto convert = [&](int frame, int fraction) {
            if (!fraction)
                return qRound(double(frame) * to / from) * 100;
            return qRound((frame * 100.0 + fraction) * to / from);
        };
        const int first = convert(in, low);
        const int end = out == old_limit && !high ? new_limit * 100 : std::min(new_limit * 100, convert(out, -high));
        if (first >= end)
            return false;
        in = first / 100;
        out = (end + 99) / 100;
        low = first % 100;
        high = out * 100 - end;
        return true;
    }

    void Clip::retime(int percent, bool reverse) {
        if (timing.hold || percent < 25 || percent > 400)
            return;
        const int before = frames();
        timing.percent = percent;
        timing.reverse = reverse;
        // Effect automation follows playback time, including when the source runs backwards.
        if (frames() != before)
            animation = frames() == 1 ? animation.slice(0, 1) : animation.retime(double(frames() - 1) / std::max(1, before - 1), frames());
    }

    QString ClipTiming::label() const {
        if (hold)
            return "Still";
        return (reverse ? QString("Reverse ") : QString()) + QString::number(percent) + "%";
    }

    void ClipTiming::write(QJsonObject &object) const {
        if (hold)
            object["hold"] = hold;
        else if (active())
            object["timing"] = QJsonObject{{"percent", percent}, {"reverse", reverse}, {"low", low}, {"high", high}};
    }

    bool ClipTiming::read(const QJsonObject &object, int version) {
        if (object.contains("hold")) {
            hold = object["hold"].toInt();
            return version >= 14 && !object.contains("timing") && hold > 0 && hold <= 86400 * 60;
        }
        if (!object.contains("timing"))
            return true;
        const auto data = object["timing"].toObject();
        percent = data["percent"].toInt();
        reverse = data["reverse"].toBool();
        low = data["low"].toInt(-1);
        high = data["high"].toInt(-1);
        return version >= 13 && percent >= 25 && percent <= 400 && data["reverse"].isBool() &&
               low >= 0 && low < 100 && high >= 0 && high < 100;
    }

    QString ClipTiming::video_filter(int skip, int length, int fps) const {
        auto filter = QString("fps=%1:start_time=0,tpad=stop_mode=clone:stop=2,trim=start_frame=%2:end_frame=%3")
                          .arg(fps).arg(skip).arg(skip + length);
        if (hold)
            return filter + QString(",setpts=PTS-STARTPTS,tpad=stop_mode=clone:stop=%1").arg(hold - 1);
        if (reverse)
            filter += ",reverse";
        const int phase = reverse ? high : low;
        // Each source frame starts 100 ticks after the previous one. Round up
        // so each output frame samples the source at floor((N*rate+phase)/100).
        if (percent != 100 || phase)
            filter += QString(",tpad=stop_mode=clone:stop=1,settb=1/%1,setpts=N*100-%2,fps=%3:start_time=0:round=up,trim=end_frame=%4")
                          .arg(fps * percent).arg(phase).arg(fps).arg(frames(0, length));
        return filter + ",setpts=PTS-STARTPTS";
    }

    QString ClipTiming::sound_filter(int skip, int length, int fps) const {
        if (!active())
            return audio_filter(skip, length, fps);
        const auto samples = [fps](int ticks) { return qint64(ticks) * 480 / fps; };
        const auto first = samples(skip * 100 + low);
        const auto count = samples((skip + length) * 100 - high) - first;
        const auto output = qint64(frames(0, length)) * 48000 / fps;
        auto filter = QString("aresample=48000:async=1:first_pts=0,atrim=start_sample=%1,asetpts=N/SR/TB,apad=whole_len=%2,atrim=end_sample=%2")
                          .arg(first).arg(count);
        if (reverse)
            filter += ",areverse";
        if (percent != 100)
            filter += QString(",asetrate=%1,aresample=48000").arg(480 * percent);
        return filter + QString(",apad=whole_len=%1,atrim=end_sample=%1,asetpts=N/SR/TB").arg(output);
    }
} // namespace acmxvk::timeline
