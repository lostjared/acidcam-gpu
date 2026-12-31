#include "timeline-beats.hpp"
#include "timeline-preview.hpp"
#include "timeline-queue.hpp"
#include "timeline-random.hpp"
#include "timeline-recovery.hpp"
#include "timeline-relink.hpp"
#include "timeline-waveform.hpp"
#include "timeline.hpp"
#include <QCoreApplication>
#include <QDataStream>
#include <QDir>
#include <QFile>
#include <QFileInfo>
#include <QImage>
#include <QJsonArray>
#include <QJsonDocument>
#include <QTemporaryDir>
#include <iostream>

using namespace acmxvk::timeline;

static bool test_effect_presets() {
    QTemporaryDir temp;
    QDir dir(temp.path());
    if (!temp.isValid() || !dir.mkdir("library"))
        return false;
    EffectPreset saved;
    auto &clip = saved.clip;
    clip.source = 2;
    clip.in = 25;
    clip.out = 36;
    clip.shaders << "a.frag.spv" << "b.comp.spv" << "a.frag.spv";
    clip.dnn = "onnx";
    clip.model = dir.filePath("model config.yaml");
    clip.gpu = "2,1";
    clip.history = true;
    clip.dream.enabled = true;
    clip.dream.model_file = dir.filePath("net.pt");
    clip.dream.iterations = 4;
    clip.animation.curves["strength"] = {{0, 0.2}, {5, 0.5}, {10, 1}};
    saved.processing.layers = 12;
    saved.processing.speed = 2;
    saved.processing.flip = true;
    const QString path = dir.filePath("test.acmxfx");
    if (!saved.save(path).isEmpty())
        return false;
    auto bad = saved;
    bad.clip.animation.curves["strength"][clip.frames()] = 1;
    if (bad.save(path).isEmpty())
        return false;
    QFile file(path);
    if (!file.open(QIODevice::ReadOnly))
        return false;
    auto data = QJsonDocument::fromJson(file.readAll()).object();
    file.close();
    auto fx = data["effects"].toObject();
    if (data.contains("media") || data.contains("output") || fx.contains("source") || fx.contains("in") || fx.contains("mute") || fx["model"] != "model config.yaml" || fx["dream"].toObject()["model"] != "net.pt")
        return false;
    EffectPreset loaded;
    const QString imported = dir.filePath("library/copy.acmxfx");
    if (!loaded.load(path).isEmpty() || !loaded.save(imported).isEmpty() || !loaded.load(imported).isEmpty())
        return false;
    if (loaded.clip.effects_json(dir) != clip.effects_json(dir) || loaded.processing.json() != saved.processing.json() || loaded.clip.frames() != 11)
        return false;
    if (check_effect_assets(loaded.clip, temp.path(), {}).isEmpty())
        return false;
    Project p;
    p.media.append(Media{"keep.mkv", 10, true});
    p.library = "keep library";
    p.output.quality = 24;
    p.reactivity.source = "video";
    p.clips.append(Clip{0, 0, 15});
    p.clips.append(Clip{0, 42, 63});
    p.clips[1].mute = true;
    p.clips[1].animation.curves["speed"] = {{0, -1}};
    PreviewCache cache;
    cache.begin(preview_job(p, 0), {});
    if (!loaded.apply(p, 1, false, false) || p.processing.layers != 8 || !p.clips[1].animation.curves.contains("speed") || cache.active.matches(p, {}))
        return false;
    if (!loaded.apply(p, 1, true, true) || loaded.apply(p, 1, true, true) || loaded.apply(p, -1, true, true))
        return false;
    const auto &target = p.clips.at(1);
    if (target.source != 0 || target.in != 42 || target.out != 63 || !target.mute || p.clips[0].processed() || p.library != "keep library" || p.reactivity.source != "video" || p.output.quality != 24)
        return false;
    if (target.animation.curves.value("strength") != Curve{{0, 0.2}, {10, 0.5}, {20, 1}} || target.shaders != clip.shaders || p.processing.json() != saved.processing.json())
        return false;
    Clip single{0, 4, 5};
    single.copy_effects(clip);
    if (single.animation.curves.value("strength") != Curve{{0, 0.2}})
        return false;
    const auto rejected = [&](const QJsonObject &object) {
        if (!file.open(QIODevice::WriteOnly | QIODevice::Truncate))
            return false;
        file.write(QJsonDocument(object).toJson());
        file.close();
        return !loaded.load(path).isEmpty() && loaded.clip.effects_json(dir) == clip.effects_json(dir) && loaded.processing.json() == saved.processing.json();
    };
    auto invalid = data;
    invalid["processing"] = QJsonObject{};
    if (!rejected(invalid))
        return false;
    invalid = data;
    invalid["frames"] = 10;
    if (!rejected(invalid))
        return false;
    fx["shaders"] = QJsonArray{"../outside.frag.spv"};
    data["effects"] = fx;
    return rejected(data);
}

static bool test_automation() {
    QTemporaryDir temp;
    QFile manifest(temp.filePath("library.json"));
    if (!manifest.open(QIODevice::WriteOnly))
        return false;
    manifest.write(R"({"shaders":[],"custom_uniforms":{"amount":{"minimum":-8,"maximum":4,"step":0.25,"value":1.5}}})");
    manifest.close();
    Project p;
    p.library = temp.path();
    p.clips.append(Clip{0, 5, 45});
    p.clips.append(Clip{0, 50, 80});
    auto &first = p.clips[0];
    auto &second = p.clips[1];
    first.animation.curves["speed"] = {{0, -4}, {8, 1}, {20, 2}};
    second.animation.curves["speed"] = {{12, 12}};
    second.dream.strength = 0.8;
    QString error;
    const auto params = keyframe_parameters(p, first, error);
    if (params.size() != 6 || params[4].name != "morph" || params.last().name != "uniform.amount" || !error.isEmpty())
        return false;
    const auto uniform = lane_range(params.last(), p, false);
    if (uniform.value(-1) != -8 || uniform.value(2) != 4 || uniform.value(0.5) != -2 || uniform.fraction(1) != 0.75)
        return false;
    const auto speed = lane_range(params[1], p, false);
    const auto full = lane_range(params[1], p, true);
    if (speed.low != -4 || speed.high != 12 || full.low != -100 || full.high != 100)
        return false;
    if (lane_range(params[3], p, false).high != 0.8 || params[3].default_value(p, second) != 0.8)
        return false;
    const auto &curve = first.animation.curves["speed"];
    return constrain_key(curve, 8, -10, 40) == 1 && constrain_key(curve, 8, 30, 40) == 19 &&
           constrain_key(curve, 6, 12, 40) == 7 && constrain_key(curve, 20, 90, 40) == 39 && constrain_key({}, 0, 1, 1) == 0;
}

static bool test_keyframes() {
    Project p;
    p.media.append(Media{"movie.mkv", 10, true});
    Clip c{0, 30, 120};
    c.shaders << "custom_uniform.frag.spv";
    auto &keys = c.animation;
    keys.curves["strength"] = {{10, 0}, {50, 1}};
    keys.curves["speed"] = {{0, -1}, {20, 1}, {60, 0}};
    keys.curves["sensitivity"] = {{10, 0.1}, {20, 5}};
    keys.curves["dream_strength"] = {{15, 0.001}};
    keys.curves["uniform.square_size"] = {{0, 10}, {60, 100}};
    p.clips.append(c);
    Keyframes copy;
    if (p.json(".")["version"].toInt() != 6 || !copy.read(keys.json(), c.frames()) || copy.curves != keys.curves)
        return false;
    const auto &strength = keys.curves["strength"];
    if (sample(strength, 0) != 0 || sample(strength, 30) != 0.5 || sample(strength, 89) != 1)
        return false;
    auto part = p.range(30, 10);
    const auto &cut = part.clips.first().animation.curves;
    if (cut.value("strength") != Curve{{0, 0.5}, {9, 0.725}} || sample(cut.value("uniform.square_size"), 4) != 61)
        return false;
    double elapsed = 0;
    for (int i = 1; i <= 30; ++i)
        elapsed += sample(keys.curves["speed"], i) / p.fps;
    if (qAbs(part.clips.first().initial_time - elapsed) > 1e-8)
        return false;
    PreviewCache cache;
    cache.begin(preview_job(p, 30), {});
    if (!cache.active.matches(p, {}))
        return false;
    p.clips[0].animation.curves["speed"][0] = 0;
    if (cache.active.matches(p, {}))
        return false;
    if (!p.split(30) || p.clips[0].animation.curves["strength"].last() != 0.475 || p.clips[1].animation.curves["strength"].first() != 0.5)
        return false;
    if (!p.change_fps(60) || p.clips[1].animation.curves["strength"].lastKey() != 40)
        return false;
    for (const auto &invalid : {Curve{{-1, 0}}, Curve{{90, 1}}, Curve{{10, 1.1}}}) {
        keys.curves["strength"] = invalid;
        if (copy.read(keys.json(), c.frames()))
            return false;
    }
    return !copy.read({{"unknown", QJsonArray{QJsonArray{0, 1}}}}, 1) && !copy.read({{"speed", QJsonArray{QJsonArray{0, 1}, QJsonArray{0, 2}}}}, 1);
}

// A tiny uncompressed source lets the real project loader probe edits.
static bool write_video(const QString &path, int frames = 6) {
    QFile source(path);
    if (!source.open(QIODevice::WriteOnly))
        return false;
    source.write("YUV4MPEG2 W16 H16 F30:1 Ip A1:1 C420jpeg\n");
    for (int i = 0; i < frames; ++i) {
        source.write("FRAME\n");
        source.write(QByteArray(384, '\0'));
    }
    source.close();
    return true;
}

static bool test_marks() {
    QTemporaryDir temp;
    const auto video = temp.filePath("video.y4m");
    if (!write_video(video, 60))
        return false;
    Project p;
    p.media = {{video, 2, false, {16, 16}}};
    p.clips = {{0, 0, 60}};
    p.beat_markers = {3, 30, 45};
    PreviewCache cache;
    cache.begin(preview_job(p, 0), {});
    p.marks = {{"Ending", 45, 60}, {"Intro", 0}, {"Drop", 30}, {"Solo", 15, 25}, {"Flash", 31, 32}};
    if (p.marker_positions() != QVector<int>{0, 3, 15, 30, 31, 45} || !p.range(5, 20).marks.isEmpty() || !cache.active.matches(p, {}))
        return false;
    Trim edge(p, TrimTrack::Sequence, 0, false);
    for (int frame : {15, 25, 31, 32}) {
        edge.move(p, frame + 0.2, 0.5);
        if (!edge.snapped || edge.position != frame)
            return false;
    }
    const auto saved = p.json(temp.path());
    QFile file(temp.filePath("marks.acmxtimeline"));
    Project copy;
    const auto reload = [&](const QJsonObject &data) {
        if (!file.open(QIODevice::WriteOnly | QIODevice::Truncate))
            return false;
        file.write(QJsonDocument(data).toJson());
        file.close();
        return load(file.fileName(), copy).isEmpty();
    };
    if (saved["version"].toInt() != 12 || !reload(saved) || copy.json(temp.path()) != saved)
        return false;
    for (const auto &invalid : QList<TimelineMark>{{" ", 0}, {"Bad", 60}, {"Empty", 2, 2}, {"Past end", 0, 61}}) {
        Project bad = p;
        bad.marks = {invalid};
        if (reload(bad.json(temp.path())) || copy.marks != p.marks)
            return false;
    }
    if (!copy.change_fps(60) || copy.marks[0].first != 90 || copy.marks[0].end != 120 || copy.marks[1].region())
        return false;
    if (!copy.change_fps(10) || copy.marks.last().end != copy.marks.last().first + 1)
        return false;
    p.clips[0].out = 20;
    p.constrain_marks();
    return p.marks == QVector<TimelineMark>{{"Intro", 0}, {"Solo", 15, 20}};
}

static bool test_relink() {
    QTemporaryDir temp;
    const auto moved = temp.filePath("new folder");
    const auto missing = temp.filePath("gone/input.y4m");
    const auto found = moved + "/input.y4m";
    const auto renamed = moved + "/renamed.y4m";
    const auto shorter = moved + "/short.y4m";
    if (!QDir().mkpath(moved + "/other") || !write_video(found) || !write_video(renamed) || !write_video(shorter, 4))
        return false;
    Project p;
    p.media = {{missing, 0.2, false, {16, 16}}};
    p.clips = {{0, 0, 3}, {0, 2, 4}};
    p.video_clips = {{0, 3, 0, 2, 6, {"ellipse", 0, 0, 500, 500}}};
    p.clips[0].animation.curves["strength"] = {{0, 0}, {2, 1}};
    p.beat_markers = {1, 3};
    const auto model = temp.filePath("gone/edge.onnx");
    const auto replacement = moved + "/edge.onnx";
    QFile file(replacement);
    if (!file.open(QIODevice::WriteOnly))
        return false;
    file.close();
    p.clips[0].dnn = "edge";
    p.clips[0].model = model;
    p.adjustments = {{p.clips[0]}};
    const auto original = p.json(temp.path());
    QFile saved(temp.filePath("edit.acmxtimeline"));
    if (!saved.open(QIODevice::WriteOnly) || saved.write(QJsonDocument(original).toJson()) < 0)
        return false;
    saved.close();
    Project loaded;
    loaded.fps = 24;
    if (load(saved.fileName(), loaded).isEmpty() || loaded.fps != 24)
        return false;
    if (load(saved.fileName(), loaded, [&](MediaLinks &links) {
            links.choose(missing, shorter);
            return true;
        }).isEmpty() || loaded.fps != 24)
        return false;
    if (load(saved.fileName(), loaded, [&](MediaLinks &links) {
            links.choose(missing, renamed);
            return false;
        }).isEmpty() || loaded.fps != 24)
        return false;
    const auto search = [&](MediaLinks &links) {
        return links.entries().size() == 2 && links.search(moved, false) == 2 && !links.has_issues();
    };
    if (!load(saved.fileName(), loaded, search).isEmpty() || p.json(temp.path()) != original)
        return false;
    p.media[0].path = found;
    p.adjustments[0].effects.model = p.clips[0].model = replacement;
    if (loaded.json(temp.path()) != p.json(temp.path()) || !write_video(moved + "/other/input.y4m"))
        return false;
    // Duplicate names must stay unresolved until the user chooses a path.
    if (!load(saved.fileName(), loaded, [&](MediaLinks &links) {
            if (links.search(moved, false) != 1 || links.blocking_issue().isEmpty())
                return false;
            links.choose(missing, renamed);
            return true;
        }).isEmpty())
        return false;
    p.media[0].path = renamed;
    return loaded.json(temp.path()) == p.json(temp.path());
}

static bool test_recovery() {
    QTemporaryDir temp;
    Project p;
    Media media;
    const auto path = temp.filePath("source.y4m");
    if (!write_video(path) || !read_media(path, media).isEmpty())
        return false;
    p.media.append(media);
    p.clips = {{0, 0, 6, {"a.frag.spv"}}};
    p.library = temp.filePath("library");
    p.clips[0].animation.curves["strength"] = {{0, 0}, {5, 1}};
    p.beat_markers = {1, 4};
    p.marks = {{"Jump", 2}, {"Outro", 3, 6}};
    const auto original = temp.filePath("original.acmxtimeline");
    const auto id = QUuid::createUuid();
    const auto folder = temp.filePath("recovery");
    const auto offered = [&] {
        for (const auto &copy : Recovery::pending(folder))
            if (copy.id == id)
                return true;
        return false;
    };
    {
        Recovery draft(id, folder);
        if (!draft.locked() || !draft.write(p, 1, {}).isEmpty() || offered())
            return false;
        Recovery other(id, folder);
        if (other.locked() || other.discard().isEmpty() || other.write(p, 2, original).isEmpty())
            return false;
        p.clips[0].mute = true;
        if (!draft.write(p, 4, original).isEmpty() || QFileInfo::exists(original))
            return false;
    }
    if (!offered())
        return false;
    Recovery draft(id, folder);
    Project restored;
    int frame = 0;
    QString source;
    if (!draft.restore(restored, frame, source).isEmpty() || frame != 4 || source != original ||
        restored.json(temp.path()) != p.json(temp.path()) || offered())
        return false;
    // Failed recovery must keep the last copy and leave the editor untouched.
    p.media[0].path = temp.filePath("missing.y4m");
    if (!draft.write(p, 0, {}).isEmpty() || draft.restore(restored, frame, source).isEmpty() ||
        frame != 4 || source != original || restored.media.first().path != path || !QFileInfo::exists(draft.path))
        return false;
    if (!draft.restore(restored, frame, source, [&](MediaLinks &links) {
            links.choose(p.media.first().path, path);
            return true;
        }).isEmpty() || restored.media.first().path != path || frame != 0)
        return false;
    if (!draft.write(Project{}, 55, {}).isEmpty() || !draft.restore(restored, frame, source).isEmpty() ||
        frame != 0 || !source.isEmpty() || !restored.clips.isEmpty())
        return false;
    return draft.discard().isEmpty() && !QFileInfo::exists(draft.path) && !QFileInfo::exists(original);
}

static bool test_trim() {
    Project p;
    p.media = {{"video", 5, true, {320, 180}}};
    p.clips = {{0, 0, 30}, {0, 10, 50}, {0, 0, 60}};
    p.clips[0].transition = {"fade", 4};
    p.clips[1].transition = {"fade", 6};
    p.clips[1].animation.curves["strength"] = {{0, 0}, {20, 1}};
    p.beat_markers = {36, 54};
    p.video_clips = {{0, 2, 12, 0, 10}, {0, 2, 30, 12, 32}, {0, 2, 58, 0, 8}, {0, 3, 45, 0, 30}};
    p.audio_clips = {{"audio", 3, 10, 5, 45, 100, 5, 10, false, 2}};
    Adjustment layer;
    layer.effects = {0, 20, 70, {"a.frag.spv"}};
    layer.effects.animation.curves["strength"] = {{0, 0}, {32, 1}};
    p.adjustments = {layer};

    auto edit = p;
    Trim in(p, TrimTrack::Sequence, 1, true);
    in.move(p, 34.75, 2);
    if (!in.snapped || in.position != 36 || in.duration() != 30 || in.apply(edit) != 26 ||
        edit.frames() != 110 || edit.clips[1].in != 20 || edit.clips[1].animation.curves.value("strength") != Curve{{0, 0.5}, {10, 1}} ||
        !edit.validate_transitions().isEmpty() || edit.video_clips[1].start != 30 || edit.audio_clips[0].start != 10)
        return false;
    in.move(p, 34.75, 0); // Alt bypass
    if (in.snapped || in.position != 35)
        return false;
    in.move(p, -500, 0);
    if (in.position != 16)
        return false;
    Trim out(p, TrimTrack::Sequence, 1, false);
    out.move(p, 0, 0);
    edit = p;
    if (out.duration() != 11 || out.apply(edit) != 30 || !edit.validate_transitions().isEmpty() || edit.clips[1].out != 21)
        return false;
    out.move(p, 1000, 0);
    if (out.duration() != 140)
        return false;

    Trim video(p, TrimTrack::Video, 1, true);
    video.move(p, 25.2, 1);
    edit = p;
    if (!video.snapped || video.apply(edit) != 26 || edit.video_clips[1].in != 8 || edit.video_clips[1].end() != 50)
        return false;
    video.move(p, 0, 0);
    if (video.position != 22)
        return false;
    Trim tail(p, TrimTrack::Video, 1, false);
    tail.move(p, 1000, 0);
    tail.apply(edit);
    if (edit.video_clips[1].end() != 58 || !edit.validate_video().isEmpty())
        return false;

    Trim audio(p, TrimTrack::Audio, 0, true);
    audio.move(p, 49, 0);
    edit = p;
    if (audio.apply(edit) != 35 || edit.audio_clips[0].frames() != 15 || edit.audio_clips[0].end() != 50 || !edit.validate_audio().isEmpty())
        return false;
    Trim audio_end(p, TrimTrack::Audio, 0, false);
    audio_end.move(p, 85, 0);
    if (audio_end.position != 65)
        return false;
    Trim fx(p, TrimTrack::Adjustment, 0, true);
    fx.move(p, 36.1, 0.5);
    if (fx.apply(edit) != 36 || edit.adjustments[0].effects.out != 70 ||
        edit.adjustments[0].effects.animation.curves.value("strength") != Curve{{0, 0.5}, {16, 1}})
        return false;
    Trim end(p, TrimTrack::Adjustment, 0, false);
    end.move(p, 57.75, 1);
    if (!end.snapped || end.position != 58)
        return false;
    end.move(p, 57.75, 0.1);
    return !end.snapped && p.frames() == 120 && p.clips[1].in == 10;
}

static bool test_performance() {
    QTemporaryDir temp;
    if (!write_video(temp.filePath("source.y4m")))
        return false;
    QFile manifest(temp.filePath("library.json"));
    if (!manifest.open(QIODevice::WriteOnly))
        return false;
    manifest.write(R"({"version":1,"backend":"acmxvk","library_type":"runtime","shaders":["a.frag.spv","b.comp.spv"],"custom_uniforms":{"slider1":{"value":0.5}}})");
    manifest.close();
    QFile take(temp.filePath("set.acmxperformance"));
    Project p;
    QString notice;
    const auto read = [&](const QByteArray &events) {
        if (!take.open(QIODevice::WriteOnly | QIODevice::Truncate))
            return false;
        take.write(R"({"format":"acmxvk-performance","version":1,"fps":30,"library":".","video":"source.y4m","history":true})");
        take.write("\n");
        take.write(events);
        take.close();
        return import_performance(take.fileName(), p, notice).isEmpty();
    };
    const QByteArray events = R"({"frame":0,"shaders":["a.frag.spv"],"uniforms":{"slider1":0.5},"speed":1}
{"frame":1}
{"frame":2,"shaders":["a.frag.spv"],"uniforms":{"slider1":0.75},"speed":2,"sensitivity":1.5}
{"frame":3,"shaders":[],"uniforms":{},"speed":1}
{"frame":3,"shaders":["b.comp.spv","a.frag.spv"],"uniforms":{"slider1":0.25},"speed":2}
{"frame":4}
{"frame":5,"shaders":[],"uniforms":{},"speed":1}
)";
    if (!read(events) || p.frames() != 6 || p.clips.size() != 3 || !p.clips[0].history || p.clips[0].out != 3 ||
        p.clips[1].in != 3 || p.clips[1].out != 5 || p.clips[1].shaders != QStringList{"b.comp.spv", "a.frag.spv"} || p.clips[2].processed())
        return false;
    const auto &keys = p.clips[0].animation.curves;
    if (keys.value("uniform.slider1") != Curve{{0, 0.5}, {1, 0.5}, {2, 0.75}} || keys.value("speed") != Curve{{0, 1}, {1, 1}, {2, 2}} ||
        keys.value("sensitivity") != Curve{{0, 1}, {1, 1}, {2, 1.5}} || p.clips[1].animation.curves.value("uniform.slider1") != Curve{{0, 0.25}})
        return false;
    const auto saved = p.json(temp.path());
    QFile project(temp.filePath("set.acmxtimeline"));
    if (!project.open(QIODevice::WriteOnly))
        return false;
    project.write(QJsonDocument(saved).toJson());
    project.close();
    Project restored;
    if (!load(project.fileName(), restored).isEmpty() || restored.json(temp.path()) != saved)
        return false;
    if (!take.open(QIODevice::WriteOnly | QIODevice::Truncate) || !write_video(temp.filePath("short.y4m"), 4))
        return false;
    take.write(R"({"format":"acmxvk-performance","version":1,"fps":30,"library":"moved","video":"lost.y4m","history":true})");
    take.write("\n" + events);
    take.close();
    const auto replace_source = [&](const QString &name) {
        return import_performance(take.fileName(), restored, notice, [&](MediaLinks &links) {
            links.choose(temp.filePath("moved"), temp.path());
            links.choose(temp.filePath("lost.y4m"), temp.filePath(name));
            return true;
        });
    };
    if (replace_source("short.y4m").isEmpty() || !replace_source("source.y4m").isEmpty() || restored.json(temp.path()) != saved)
        return false;
    if (read(events + "{\"frame\":1}\n") || read("{\"frame\":0}\n") || read(events + "bad\n") || p.json(temp.path()) != saved)
        return false;
    if (!read(events.left(events.indexOf("{\"frame\":3")) + "{\"fr") || p.frames() != 3 || !notice.contains("incomplete"))
        return false;
    return !read(R"({"frame":0,"shaders":["a.frag.spv"],"uniforms":{"slider1":9},"speed":1}
)");
}

static bool test_masks() {
    RegionMask left{"rectangle", 0, 0, 500, 1000};
    const auto raw = left.matte({8, 4});
    if (raw.size() != 48 || raw.left(8) != QByteArray::fromHex("ffffffff00000000") ||
        raw.mid(32, 4) != QByteArray::fromHex("ffff0000") || raw.mid(40, 4) != raw.mid(32, 4))
        return false;
    RegionMask oval{"ellipse", 0, 0, 1000, 1000, 50};
    const auto soft = oval.matte({20, 20});
    if (soft[0] != 0 || soft[210] != char(255) || soft[202] != char(126))
        return false;
    oval.inverted = true;
    const auto inverse = oval.matte({20, 20});
    for (int i = 0; i < 400; ++i)
        if (int(static_cast<unsigned char>(soft[i])) + int(static_cast<unsigned char>(inverse[i])) != 255)
            return false;
    for (const auto &key : {"shape", "x", "y", "width", "height", "feather", "invert"}) {
        auto bad = left.json();
        bad[key] = 1001;
        RegionMask checked;
        if (checked.read(bad))
            return false;
    }
    QTemporaryDir temp;
    const auto path = temp.filePath("mask.y4m");
    if (!write_video(path))
        return false;
    Project p;
    p.media.append(Media{path, 0.2, false, QSize(16, 16)});
    p.clips = {Clip{0, 0, 6}};
    p.clips[0].shaders << "test.frag.spv";
    p.clips[0].mask = left;
    if (p.json(temp.path())["version"].toInt() != 11)
        return false;
    p.video_clips = {{0, 2, 0, 0, 6, oval, true}, {0, 3, 1, 0, 3, left}};
    Adjustment layer;
    layer.effects = p.clips[0];
    layer.effects.mask = oval;
    p.adjustments.append(layer);
    const auto saved = p.json(temp.path());
    QFile file(temp.filePath("masks.acmxtimeline"));
    if (!file.open(QIODevice::WriteOnly))
        return false;
    file.write(QJsonDocument(saved).toJson());
    file.close();
    Project loaded;
    if (!load(file.fileName(), loaded).isEmpty() || loaded.json(temp.path()) != saved ||
        !loaded.video_clips[0].source_alpha || loaded.adjustments[0].effects.mask.json() != oval.json())
        return false;
    const auto filter = loaded.composite_arguments(loaded.visible_video(), 0).join(" ");
    if (!filter.contains("alphaextract") || filter.count("maskedmerge") != 2 || !filter.contains("overlay2.yuv"))
        return false;
    EffectPreset preset{p.clips[0], p.processing}, copy;
    const auto fx = temp.filePath("masked.acmxfx");
    if (!preset.save(fx).isEmpty() || !copy.load(fx).isEmpty() || copy.clip.mask.json() != left.json())
        return false;
    PreviewCache cache;
    cache.begin(preview_job(p, 1), {});
    if (!cache.active.matches(p, {}))
        return false;
    p.video_clips[0].source_alpha = false;
    if (cache.active.matches(p, {}))
        return false;
    p.video_clips[0].source_alpha = true;
    p.adjustments[0].effects.mask.feather = 25;
    if (cache.active.matches(p, {}))
        return false;
    p.adjustments[0].effects.mask = oval;
    p.clips[0].mask.x = 100;
    return !cache.active.matches(p, {}) && p.split(3) && p.clips[1].mask.x == 100;
}

static bool test_adjustments() {
    QTemporaryDir temp;
    const auto path = temp.filePath("base.y4m");
    if (!write_video(path))
        return false;
    Project p;
    p.library = temp.path();
    p.media.append(Media{path, 0.2, false, QSize(16, 16)});
    p.clips = {Clip{0, 0, 6}, Clip{0, 0, 6}};
    p.video_clips = {{0, 2, 4, 0, 5}};
    Adjustment bottom;
    bottom.effects = Clip{0, 2, 10};
    bottom.effects.shaders << "a.frag.spv" << "b.comp.spv";
    bottom.effects.animation.curves["strength"] = {{0, 0}, {7, 1}};
    bottom.effects.history = true;
    bottom.opacity = 75;
    Adjustment top;
    top.effects = Clip{0, 7, 14};
    top.effects.dnn = "onnx";
    top.effects.model = temp.filePath("model.yaml");
    p.adjustments = {bottom, top};
    const auto saved = p.json(temp.path());
    if (saved["version"].toInt() != 10 || !p.validate_adjustments().isEmpty() || p.frames() != 12)
        return false;
    Project loaded;
    const auto reload = [&](const Project &edit) {
        QFile file(temp.filePath("adjustments.acmxtimeline"));
        if (!file.open(QIODevice::WriteOnly))
            return false;
        file.write(QJsonDocument(edit.json(temp.path())).toJson());
        file.close();
        return load(file.fileName(), loaded).isEmpty();
    };
    if (!reload(p) || loaded.json(temp.path()) != saved || loaded.adjustments[1].effects.model != top.effects.model)
        return false;
    const auto job = preview_job(p, 6);
    const auto active = job.active_adjustments();
    if (active.size() != 2 || active[0].effects.in != 6 || active[0].effects.frames() != 4 || active[1].effects.out != 12 ||
        active[0].effects.initial_time != 4.0 / p.fps || active[0].effects.animation.curves.value("strength").value(0) != 4.0 / 7)
        return false;
    if (!p.range(0, 2).adjustments.isEmpty() || p.range(10, 2).adjustments.size() != 1)
        return false;
    PreviewCache cache;
    cache.begin(job, {});
    if (!cache.active.matches(p, {}))
        return false;
    p.adjustments.swapItemsAt(0, 1);
    if (cache.active.matches(p, {}))
        return false;
    p.adjustments.swapItemsAt(0, 1);
    QFile shader(temp.filePath("b.comp.spv"));
    if (!shader.open(QIODevice::WriteOnly) || shader.write("shader") != 6)
        return false;
    shader.close();
    if (cache.active.matches(p, {}))
        return false;
    p.adjustments[0].enabled = false;
    p.adjustments[1].opacity = 0;
    if (!p.active_adjustments().isEmpty() || !preview_job(p, 0).adjustments.isEmpty() || !reload(p))
        return false;
    if (!loaded.change_fps(60) || loaded.adjustments[0].effects.in != 4 || loaded.adjustments[0].effects.out != 20 ||
        loaded.adjustments[0].effects.animation.curves.value("strength").lastKey() != 14)
        return false;
    p.adjustments[1].opacity = 101;
    if (reload(p))
        return false;
    p.adjustments[1].opacity = 100;
    p.adjustments[1].effects.out = 7;
    return !reload(p);
}

static bool test_video_tracks() {
    QTemporaryDir temp;
    Project p;
    for (const auto &name : {"base.y4m", "unused.y4m", "layer.y4m"}) {
        const auto path = temp.filePath(name);
        if (!write_video(path))
            return false;
        p.media.append(Media{path, 0.2, false, QSize(16, 16)});
    }
    p.clips = {Clip{0, 0, 6}, Clip{0, 0, 6}};
    const auto original = p.json(temp.path());
    if (original["version"].toInt() != 2 || original.contains("video_clips") || original.contains("video_tracks"))
        return false;
    // Enter V3 first. Rendering still needs to composite V2 underneath it.
    p.video_clips = {{2, 3, 4, 1, 6}, {0, 2, 2, 0, 4}, {2, 2, 6, 0, 3}};
    p.video_tracks[1] = {52, "screen", true};
    const auto saved = p.json(temp.path());
    QFile file(temp.filePath("layers.acmxtimeline"));
    if (saved["version"].toInt() != 9 || !file.open(QIODevice::WriteOnly))
        return false;
    file.write(QJsonDocument(saved).toJson());
    file.close();
    Project loaded;
    if (!load(file.fileName(), loaded).isEmpty() || loaded.json(temp.path()) != saved || loaded.frames() != 12)
        return false;
    const auto visible = loaded.visible_video();
    if (visible.size() != 3 || visible.first().lane != 2 || visible.last().lane != 3)
        return false;
    loaded.video_tracks[0].visible = false;
    if (loaded.visible_video().size() != 1)
        return false;
    loaded.video_tracks[1].opacity = 0;
    if (!loaded.visible_video().isEmpty())
        return false;
    const auto job = preview_job(p, 6);
    if (job.video_clips.size() != 2 || job.media.size() != 2 || job.media[1].path != p.media[2].path ||
        job.video_clips.first().source != 1 || job.timeline_offset != 6 || job.video_clips.first().start != 4)
        return false;
    const auto args = job.composite_arguments(job.visible_video(), 0).join(" ");
    if (!args.contains("trim=start_frame=3:end_frame=6") || !args.contains("blend=all_mode=screen:all_opacity=0.52"))
        return false;
    PreviewCache cache;
    cache.begin(job, {});
    if (!cache.active.matches(p, {}))
        return false;
    p.video_tracks[1].opacity = 53;
    if (cache.active.matches(p, {}) || !p.change_fps(60) || p.video_clips.first().start != 8 ||
        p.video_clips.first().in != 2 || p.video_clips.first().out != 12)
        return false;
    for (const VideoClip &invalid : {VideoClip{0, 2, 5, 0, 2}, VideoClip{4, 3, 0, 0, 2}, VideoClip{0, 4, 0, 0, 2}, VideoClip{0, 2, 0, 0, 13}}) {
        auto copy = p;
        copy.video_clips.append(invalid);
        if (copy.validate_video().isEmpty())
            return false;
    }
    p.video_tracks[1].blend = "invalid";
    return !p.validate_video().isEmpty();
}

static bool test_random_effects() {
    QTemporaryDir dir;
    const QStringList pool{"one.frag.spv", "two.comp.spv", "three.frag.spv"};
    for (const auto &name : pool) {
        QFile shader(dir.filePath(name));
        if (!shader.open(QIODevice::WriteOnly))
            return false;
    }
    if (available_random_shaders(dir.path(), pool + QStringList{"missing.spv", "source.frag", "../pass.spv", dir.filePath(pool.first())}) != pool)
        return false;
    Project p;
    p.media.append(Media{"a.mkv", 5, true});
    Clip a{0, 6, 26};
    a.shaders << "original.frag.spv";
    a.morph_shaders << "target.frag.spv";
    a.animation.curves["morph"] = {{0, 0}, {19, 1}};
    a.animation.curves["strength"] = {{4, 1}, {15, 0.4}};
    a.dnn = "onnx";
    a.model = "model.yaml";
    a.mute = true;
    p.clips = {a, Clip{0, 30, 50}};
    p.beat_markers = {4, 14, 20, 22, 29};
    p.audio_clips.append(AudioClip{"track.wav", 2, 3, 0, 19});
    RandomOptions o;
    o.first = 4;
    o.end = 29;
    o.change = RandomOptions::Interval;
    o.interval = 6;
    o.minimum = o.maximum = 2;
    o.seed = 100;
    const auto plan = random_plan(p, o, pool);
    const auto repeat = random_plan(p, o, {pool[2], pool[1], pool[0], pool[1]});
    if (!plan.error.isEmpty() || plan.regions.size() != 6 || repeat.regions.size() != plan.regions.size())
        return false;
    for (int i = 0; i < plan.regions.size(); ++i) {
        const auto &chain = plan.regions[i].shaders;
        if (chain != repeat.regions[i].shaders || chain.size() != 2 || chain[0] == chain[1])
            return false;
    }
    if (plan.regions[2].shaders != plan.regions[3].shaders || plan.regions[3].end != 22)
        return false; // An interval straddling a source cut keeps the same draw.
    auto edit = p;
    PreviewCache cache;
    cache.begin(preview_job(p, 0), {});
    if (!plan.apply(edit) || edit.frames() != p.frames() || cache.active.matches(edit, {}) || edit.beat_markers != p.beat_markers ||
        edit.audio_clips.size() != 1 || edit.audio_clips.first().start != 3)
        return false;
    for (int frame = 0; frame < p.frames(); ++frame) {
        const int before = p.at(frame), after = edit.at(frame);
        const auto &old = p.clips[before];
        const auto &c = edit.clips[after];
        const int local = frame - edit.start(after);
        if (c.in + local != old.in + frame - p.start(before) || c.mute != old.mute || c.morph_shaders != old.morph_shaders || c.model != old.model)
            return false;
        for (auto it = old.animation.curves.cbegin(); it != old.animation.curves.cend(); ++it)
            if (qAbs(sample(it.value(), frame - p.start(before)) - sample(c.animation.curves.value(it.key()), local)) > 1e-8)
                return false;
        if ((frame < o.first || frame >= o.end) != (c.shaders == old.shaders))
            return false;
    }
    o.change = RandomOptions::Once;
    o.append = true;
    auto shared = random_plan(p, o, pool);
    if (shared.regions.size() != 2 || shared.regions.first().shaders != a.shaders + shared.regions.last().shaders)
        return false;
    o.append = false;
    o.change = RandomOptions::PerClip;
    const auto per_clip = random_plan(p, o, pool);
    if (per_clip.regions.size() != 2 || per_clip.regions.first().shaders == per_clip.regions.last().shaders)
        return false;
    p.clips[0].transition = {"fade", 4};
    o.change = RandomOptions::Markers;
    edit = p;
    const auto marked = random_plan(p, o, pool);
    if (marked.skipped != 1 || !marked.apply(edit) || !edit.validate_transitions().isEmpty() || edit.frames() != 36 || edit.start(edit.at(22)) != 22)
        return false;
    o.first = 17;
    if (random_plan(p, o, pool).error.isEmpty())
        return false;
    o.clip = 0;
    o.change = RandomOptions::Once;
    edit = p;
    const auto single = random_plan(p, o, pool);
    if (single.regions.size() != 1 || single.regions.first().end != 20 || !single.apply(edit) || edit.clips.size() != 2 ||
        edit.clips[0].transition.frames != 4 || !edit.clips[1].shaders.isEmpty())
        return false;
    o.minimum = 1;
    o.change = RandomOptions::Interval;
    o.interval = 1;
    if (random_plan(p, o, {"one.frag.spv"}).regions.size() != 1)
        return false;
    if (random_plan(p, o, {}).error.isEmpty() || random_plan(p, o, a.shaders).apply(p))
        return false;
    // Exercise every possible pair of edges across a transition. A rejected
    // edit must be atomic, and valid edits cannot affect an outside frame.
    o.clip = -1;
    o.interval = 3;
    for (o.first = 0; o.first < p.frames(); ++o.first) {
        for (o.end = o.first + 1; o.end <= p.frames(); ++o.end) {
            edit = p;
            const auto range = random_plan(p, o, pool);
            if (!range.error.isEmpty()) {
                if (range.apply(edit) || edit.clips.size() != p.clips.size())
                    return false;
                continue;
            }
            if (!range.apply(edit) || edit.frames() != p.frames() || !edit.validate_transitions().isEmpty())
                return false;
            for (const auto &r : range.regions)
                if (r.first < o.first || r.end > o.end)
                    return false;
        }
    }
    return true;
}

static bool test_shader_morph() {
    QTemporaryDir temp;
    const auto source = temp.filePath("video.y4m");
    if (!write_video(source))
        return false;
    Project p;
    p.library = temp.path();
    p.media.append(Media{source, 0.2, false, QSize(16, 16)});
    Clip c{0, 0, 6};
    c.morph_shaders << "b.frag.spv" << "c.comp.spv";
    if (c.morphing() || c.processed())
        return false;
    c.animation.curves["morph"] = {{0, 0}, {4, 1}};
    if (!c.morphing() || !c.has_shaders() || !c.processed() || c.primary_processed())
        return false;
    c.shaders << "a.frag.spv";
    c.animation.curves["strength"] = {{1, 0.5}};
    p.clips = {c, Clip{0, 0, 6}, Clip{0, 0, 6}};
    p.clips[1].transition = {"fade", 2};
    const auto saved = p.json(temp.path());
    QFile file(temp.filePath("morph.acmxtimeline"));
    if (saved["version"].toInt() != 8 || !file.open(QIODevice::WriteOnly))
        return false;
    file.write(QJsonDocument(saved).toJson());
    file.close();
    Project copy;
    if (!load(file.fileName(), copy).isEmpty() || copy.json(temp.path()) != saved || copy.frames() != 16)
        return false;
    const auto part = p.range(1, 3);
    if (part.clips.first().animation.curves.value("morph") != Curve{{0, 0.25}, {2, 0.75}})
        return false;
    if (!copy.split(3) || copy.clips[0].animation.curves.value("morph").last() != 0.5 || copy.clips[1].animation.curves.value("morph").first() != 0.75 ||
        copy.clips[1].morph_shaders != c.morph_shaders || !copy.change_fps(60) || copy.clips[0].animation.curves.value("morph").lastKey() != 4)
        return false;
    EffectPreset preset{c, {}}, loaded;
    const auto path = temp.filePath("morph.acmxfx");
    if (!preset.save(path).isEmpty() || !loaded.load(path).isEmpty() || !loaded.apply(copy, 3, true, false))
        return false;
    const auto &target = copy.clips.last();
    if (target.shaders != c.shaders || target.morph_shaders != c.morph_shaders || target.animation.curves.value("morph") != Curve{{0, 0}, {9, 1}})
        return false;
    auto invalid = c.effects_json(QDir(temp.path()));
    invalid["morph_shaders"] = QJsonArray{"../bad.frag.spv"};
    if (c.read_effects(invalid, QDir(temp.path())).isEmpty())
        return false;
    preset.clip.animation.curves["morph"][2] = 1.1;
    if (preset.save(path).isEmpty())
        return false;
    QFile manifest(temp.filePath("library.json"));
    if (!manifest.open(QIODevice::WriteOnly))
        return false;
    manifest.write(R"({"shaders":["a.frag.spv","b.frag.spv","c.comp.spv"]})");
    manifest.close();
    for (const auto &name : c.shaders + c.morph_shaders) {
        QFile pass(temp.filePath(name));
        if (!pass.open(QIODevice::WriteOnly))
            return false;
    }
    PreviewCache cache;
    cache.begin(preview_job(p, 1), {});
    if (!cache.active.matches(p, {}) || !check_effect_assets(c, p.library, {}).isEmpty())
        return false;
    p.clips[0].animation.curves["morph"][4] = 0.7;
    if (cache.active.matches(p, {}))
        return false;
    p.clips[0] = c;
    if (!QFile::remove(temp.filePath("b.frag.spv")) || cache.active.matches(p, {}) || !check_effect_assets(c, p.library, {}).contains("b.frag.spv"))
        return false;
    c.animation.curves.remove("morph");
    return !c.morphing() && check_effect_assets(c, p.library, {}).isEmpty();
}

static bool test_render_queue() {
    QTemporaryDir temp;
    RenderQueue queue;
    if (!temp.isValid() || queue.start() || queue.remove(-1))
        return false;
    Project p;
    p.media = {{"one.mkv", 10, true, {320, 180}}};
    p.clips = {{0, 0, 300}};
    Tools tools{"engine", "assets", "ffmpeg"};
    const auto full = temp.filePath("full.mp4");
    const auto part = temp.filePath("part.mp4");
    if (!queue.add({p, tools, full}).isEmpty() || queue.check_destination(full).isEmpty() ||
        queue.add({p, tools, temp.filePath("./full.mp4")}).isEmpty())
        return false;
#ifdef Q_OS_WIN
    if (queue.check_destination(temp.filePath("FULL.mp4")).isEmpty())
        return false;
#endif
    p.output.warning = true;
    const auto range = p.range(30, 30);
    if (!queue.add({range, tools, part, "Intro"}).isEmpty())
        return false;
    p.clips.clear();
    tools.ffmpeg = "different";
    const auto &entries = queue.entries();
    if (entries[0].request.job.frames() != 300 || entries[0].request.job.output.warning || entries[0].request.tools.ffmpeg != "ffmpeg" ||
        entries[1].frames != 150 || entries[1].request.job.timeline_offset != 30 || entries[1].request.region != "Intro")
        return false;
    if (!queue.move(1, 0) || entries[0].request.destination != part || !queue.move(0, 1) ||
        !queue.start() || queue.start() || queue.waiting() != 1 || queue.move(1, 0) || queue.remove(0))
        return false;
    if (queue.estimates(0, 0) != QVector<qint64>{-1, -1} || queue.estimates(0.5, 5000) != QVector<qint64>{5000, 10000})
        return false;
    queue.stop_after_current = true;
    if (queue.estimates(0.5, 5000).last() != -1 || queue.finish({}, false, 10000) || queue.running() ||
        queue.completed != 1 || queue.waiting() != 1 || !queue.start() || queue.stop_after_current)
        return false;
    queue.clear_finished();
    if (queue.current() != 0 || entries.size() != 1 || queue.finish("Cancelled", true, 500) ||
        entries[0].state != RenderState::Cancelled || queue.cancelled != 1)
        return false;
    if (!queue.retry(0).isEmpty() || !queue.add({range, tools, full}).isEmpty() || !queue.start() ||
        !queue.finish("Missing media", false, 40) || queue.failed != 1 || queue.current() != 1 || entries[0].error != "Missing media")
        return false;
    if (queue.finish({}, false, 2000) || queue.completed != 1 || queue.waiting() || queue.running())
        return false;
    QFile existing(part);
    if (!existing.open(QIODevice::WriteOnly) || queue.retry(0).isEmpty() || queue.check_destination(part).isEmpty())
        return false;
    queue.clear_finished();
    return entries.size() == 1 && entries.first().state == RenderState::Failed && queue.remove(0) && entries.isEmpty();
}

static bool test_stills() {
    QTemporaryDir temp;
    const auto video = temp.filePath("source.y4m");
    const auto picture = temp.filePath("still.png");
    QImage pixels(32, 16, QImage::Format_ARGB32);
    pixels.fill(Qt::transparent);
    Media image;
    if (!write_video(video) || !pixels.save(picture) || !read_media(picture, image).isEmpty() ||
        !image.image || image.audio || image.size != pixels.size())
        return false;
    Project p;
    p.media = {{video, 0.2, true, QSize(16, 16)}, image};
    p.clips = {{0, 0, 6}};
    p.clips[0].retime(75, true);
    p.clips[0].animation.curves["strength"] = {{0, 0}, {6, 1}};
    const auto before = p;
    if (!p.insert_hold(3, 12).isEmpty() || p.frames() != 20 || p.clips.size() != 3 ||
        p.clips[1].in != 3 || p.clips[1].out != 4 || p.clips[1].timing.hold != 12 ||
        p.clips[1].animation.curves.value("strength") != Curve{{0, 0.5}} ||
        p.audible(3, 12) || !soundtrack(p, p.clips[1], 3).path.isEmpty() ||
        mix_audio(p, 3, 12).contains(video) || !p.audible(15, 1))
        return false;
    for (int frame = 0; frame < p.frames(); ++frame) {
        const int i = p.at(frame);
        const int original = frame < 3 ? frame : std::max(3, frame - 12);
        if (p.clips[i].source_frame(frame - p.start(i)) != before.clips.first().source_frame(original))
            return false;
    }
    const auto part = p.range(8, 5);
    if (part.frames() != 5 || part.clips.size() != 1 || part.clips[0].source_frame(4) != 3 ||
        !part.clips[0].timing.video_filter(3, 1, p.fps).contains("stop_mode=clone:stop=4"))
        return false;
    Trim trim(p, TrimTrack::Sequence, 1, false);
    trim.move(p, 18, 0);
    trim.apply(p);
    if (p.clips[1].timing.hold != 15 || p.clips[1].in != 3 || !p.split(9) ||
        p.clips[1].timing.hold != 6 || p.clips[2].timing.hold != 9)
        return false;
    if (!p.insert_hold(0, 30, 1).isEmpty() || p.frames() != 53 || p.clips.first().source != 1 ||
        !p.insert_hold(p.frames(), 1, 1).isEmpty() || p.frames() != 54)
        return false;
    p.video_clips = {{1, 2, 12, 0, 1}};
    p.video_clips.first().timing.hold = 18;
    const auto json = p.json(temp.path());
    QFile file(temp.filePath("still.acmxtimeline"));
    Project loaded;
    const auto reload = [&](const QJsonObject &data) {
        if (!file.open(QIODevice::WriteOnly | QIODevice::Truncate))
            return false;
        file.write(QJsonDocument(data).toJson());
        file.close();
        return load(file.fileName(), loaded).isEmpty();
    };
    if (json["version"].toInt() != 14 || !reload(json) || loaded.json(temp.path()) != json ||
        !loaded.change_fps(60) || loaded.clips.first().frames() != 60 || loaded.clips[2].in != 6 ||
        loaded.video_clips.first().frames() != 36 || loaded.video_clips.first().out != 1)
        return false;
    MediaLinks links(p);
    links.choose(image.path, video);
    if (links.blocking_issue().isEmpty())
        return false;
    const auto replacement = temp.filePath("replacement.png");
    if (!pixels.save(replacement))
        return false;
    links.choose(image.path, replacement);
    auto relinked = p;
    if (!links.apply(relinked).isEmpty() || relinked.media[1].path != replacement || !relinked.media[1].image ||
        relinked.frames() != p.frames() || relinked.video_clips.first().frames() != 18)
        return false;
    auto invalid = json;
    invalid["version"] = 13;
    if (reload(invalid))
        return false;
    auto clips = json["clips"].toArray();
    auto first = clips.first().toObject();
    invalid = json;
    for (int length : {-1, 0, 86400 * p.fps + 1}) {
        first["hold"] = length;
        clips[0] = first;
        invalid["clips"] = clips;
        if (reload(invalid))
            return false;
    }
    p.clips.first().transition = {"fade", 2};
    const auto saved = p.json(temp.path());
    return !p.insert_hold(28, 10).isEmpty() && !p.insert_hold(0, 86400 * p.fps).isEmpty() && p.json(temp.path()) == saved;
}

static bool test_playback_speed() {
    QTemporaryDir temp;
    const auto source = temp.filePath("speed.y4m");
    if (!write_video(source))
        return false;
    Project p;
    p.media.append(Media{source, 0.2, true, QSize(16, 16)});
    p.clips = {Clip{0, 1, 6}};
    auto &clip = p.clips.first();
    clip.animation.curves["strength"] = {{0, 0}, {4, 1}};
    const auto normal = p.json(temp.path());
    for (int rate : {25, 50, 75, 100, 137, 200, 400}) {
        for (bool reverse : {false, true}) {
            clip.retime(rate, reverse);
            const int count = (500 + rate - 1) / rate;
            if (p.frames() != count || clip.animation.curves["strength"].lastKey() != count - 1)
                return false;
            for (int i = 0; i < count; ++i) {
                const int expected = reverse ? 5 - i * rate / 100 : 1 + i * rate / 100;
                const auto single = p.range(i, 1);
                if (clip.source_frame(i) != expected || single.frames() != 1 || single.clips.first().source_frame(0) != expected)
                    return false;
                if (i == 0)
                    continue;
                auto cut = p;
                if (!cut.split(i) || cut.frames() != count)
                    return false;
                for (int j = i; j < count; ++j)
                    if (cut.clips.last().source_frame(j - i) != clip.source_frame(j))
                        return false;
            }
        }
    }
    clip.retime(100, false);
    if (p.json(temp.path()) != normal)
        return false;
    clip.retime(75, true);
    auto edit = p;
    Trim left(edit, TrimTrack::Sequence, 0, true);
    left.move(edit, 3, 0);
    left.apply(edit);
    if (edit.frames() != 4 || edit.clips.first().source_frame(0) != 3 || edit.clips.first().timing.high != 25)
        return false;
    Trim right(edit, TrimTrack::Sequence, 0, false);
    right.move(edit, 2, 0);
    right.apply(edit);
    if (edit.frames() != 2 || edit.clips.first().source_frame(1) != 2)
        return false;
    const auto audio = mix_audio(edit, 0, 2).join(' ');
    if (!audio.contains("areverse") || !audio.contains("asetrate=36000") || !audio.contains("atrim=end_sample=3200"))
        return false;
    edit.reactivity.source = "file";
    edit.reactivity.file = "external.wav";
    edit.reactivity.soundtrack = true;
    if (mix_audio(edit, 0, 2).join(' ').contains("areverse"))
        return false;
    if (!p.split(3))
        return false;
    auto cached = preview_job(p, 1);
    PreviewCache cache;
    cache.begin(cached, {});
    if (!cache.active.matches(p, {}))
        return false;
    auto changed = p;
    changed.clips[0].timing.reverse = false;
    if (cache.active.matches(changed, {}))
        return false;
    p.video_clips = {{0, 2, 1, 1, 6}};
    p.video_clips.first().timing = {150, true};
    const auto saved = p.json(temp.path());
    QFile file(temp.filePath("speed.acmxtimeline"));
    Project loaded;
    const auto reload = [&](const QJsonObject &data) {
        if (!file.open(QIODevice::WriteOnly | QIODevice::Truncate))
            return false;
        file.write(QJsonDocument(data).toJson());
        file.close();
        return load(file.fileName(), loaded).isEmpty();
    };
    if (saved["version"].toInt() != 13 || !reload(saved) || loaded.json(temp.path()) != saved ||
        !loaded.change_fps(60) || loaded.clips.last().source_frame(0) != 7 || loaded.video_clips.first().frames() != 7)
        return false;
    auto invalid = saved;
    auto clips = saved["clips"].toArray();
    auto first = clips[0].toObject();
    auto timing = first["timing"].toObject();
    for (int rate : {-1, 0, 24, 401}) {
        timing["percent"] = rate;
        first["timing"] = timing;
        clips[0] = first;
        invalid["clips"] = clips;
        if (reload(invalid))
            return false;
    }
    invalid = saved;
    invalid["version"] = 12;
    if (reload(invalid))
        return false;
    auto layers = saved["video_clips"].toArray();
    auto layer = layers[0].toObject();
    timing = layer["timing"].toObject();
    timing["high"] = 100;
    layer["timing"] = timing;
    layers[0] = layer;
    invalid = saved;
    invalid["video_clips"] = layers;
    if (reload(invalid))
        return false;
    return true;
}

static bool test_region_export() {
    Project p;
    p.media.append(Media{"take.mkv", 10, true, QSize(3840, 2160)});
    p.clips = {Clip{0, 10, 70}, Clip{0, 90, 150}, Clip{0, 0, 30}};
    p.clips[0].shaders = {"test.comp.spv"};
    p.clips[0].transition = {"fade", 12};
    p.processing.speed = 1.5;
    p.size = QSize(3840, 2160);
    p.output.container = "mkv";
    p.output.encoder = "ffv1";
    p.output.rate = "default";
    p.output.audio = "flac";
    p.output.warning = true;
    const TimelineMark region{"Chorus", 50, 64};
    p.marks.append(region);
    const auto before = p.json(".");
    const auto job = p.range(region.first, region.end - region.first);
    if (job.frames() != 14 || job.timeline_offset != 50 || job.size != p.size || job.fps != p.fps ||
        !job.output.validate().isEmpty() || job.output.json() != p.output.json() || job.processing.json() != p.processing.json() || !job.marks.isEmpty())
        return false;
    if (job.clips.size() != 2 || job.clips[0].span() != 0 || job.clips[0].transition.offset != 2 ||
        job.clips[0].initial_time != 2.5 || job.clips[1].in != 92 || job.clips[1].out != 106)
        return false;
    const auto last = p.range(p.frames() - 1, 1);
    return last.frames() == 1 && last.clips.size() == 1 && last.clips.first().in == 29 && p.json(".") == before;
}

static bool test_transitions() {
    QTemporaryDir temp;
    const auto source = temp.filePath("video.y4m");
    if (!write_video(source))
        return false;
    Project p;
    p.media.append(Media{source, 0.2, true, QSize(16, 16)});
    p.clips = {Clip{0, 0, 6}, Clip{0, 0, 6}, Clip{0, 0, 6}};
    p.clips[0].transition = {"fade", 3};
    p.clips[1].transition = {"wipeleft", 2, true};
    p.clips[2].animation.curves["strength"] = {{0, 0.2}};
    if (p.frames() != 13 || p.start(1) != 3 || p.start(2) != 7 || p.at(2) != 0 || p.at(3) != 1 || p.at(7) != 2 || p.at(13) != -1)
        return false;
    if (!p.validate_transitions().isEmpty() || p.transition_limit(1) != 2 || p.transition_limit(2) != 0)
        return false;
    QFile project(temp.filePath("joins.acmxtimeline"));
    Project loaded;
    const auto reload = [&](const Project &edit) {
        if (!project.open(QIODevice::WriteOnly | QIODevice::Truncate))
            return false;
        project.write(QJsonDocument(edit.json(temp.path())).toJson());
        project.close();
        return load(project.fileName(), loaded).isEmpty();
    };
    const auto saved = p.json(temp.path());
    if (saved["version"].toInt() != 7 || !reload(p) || loaded.json(temp.path()) != saved)
        return false;
    Project bad = p;
    bad.clips[1].transition.frames = 3;
    if (reload(bad))
        return false;
    bad = p;
    bad.clips.last().transition = {"fade", 2};
    if (reload(bad))
        return false;
    bad = p;
    bad.clips[0].transition.type = "unknown";
    if (reload(bad) || loaded.json(temp.path()) != saved)
        return false;
    for (int start = 0; start < p.frames(); ++start) {
        for (int n = 1; n <= p.frames() - start; ++n) {
            auto part = p.range(start, n);
            if (part.frames() != n || !part.validate_transitions(true).isEmpty() || part.at(0) < 0 || part.at(n) != -1)
                return false;
        }
    }
    const auto mid = p.range(3, 4).range(1, 1);
    const auto &fade = mid.clips.first().transition;
    if (mid.clips.size() != 2 || mid.at(0) != 1 || fade.duration() != 3 || fade.offset != 1 || fade.frames != 1)
        return false;
    const auto sound = mix_audio(mid, 0, 1).join(' ');
    if (!sound.contains("afade=t=in:ss=0:ns=4800") || !sound.contains("afade=t=out:ss=0:ns=4800") || !sound.contains("asetpts=N+1600"))
        return false;
    Project muted = p;
    muted.clips[1].mute = true;
    if (!muted.audible(4, 1) || muted.audible(6, 1) || mix_audio(muted, 4, 1).join(' ').contains("afade=t=in"))
        return false;
    muted.audio_clips.append(AudioClip{"music.wav", 2, 2, 0, 8});
    const auto mix = mix_audio(muted, 4, 2);
    if (mix.count("music.wav") != 1 || !mix.join(' ').contains("atrim=start_sample=3200"))
        return false;
    PreviewCache cache;
    cache.begin(preview_job(p, 4), {});
    if (!cache.active.matches(p, {}))
        return false;
    p.clips[0].transition.type = "dissolve";
    if (cache.active.matches(p, {}) || p.split(4) || !p.split(2) || p.frames() != 13 || p.clips[0].transition.frames || p.clips[1].transition.type != "dissolve")
        return false;
    if (!p.change_fps(60) || p.frames() != 26 || p.clips[1].transition.frames != 6)
        return false;
    for (const auto &item : transition_types()) {
        for (bool gpu : {false, true}) {
            const auto args = transition_arguments({item.first, 6, gpu}, 30, "a.mkv", 75, "b.mkv", 20).join(' ');
            if (!args.contains((gpu ? "xfade_vulkan=transition=" : "xfade=transition=") + item.first) || args.contains("hwdownload") != gpu)
                return false;
        }
    }
    return true;
}

static bool test_dream() {
    QTemporaryDir temp;
    const auto source = temp.filePath("video.y4m");
    if (!write_video(source))
        return false;
    Project edit;
    edit.media.append(Media{source, 0.2, false, QSize(16, 16)});
    Clip c{0, 0, 6};
    auto &d = c.dream;
    d.model_file = temp.filePath("dream model.pt");
    d.layer = "Mixed_6c";
    d.iterations = 3;
    d.strength = 0.08;
    d.feedback = 0.7;
    if (c.processed() || effect_arguments(c, {}, {}).contains("--dream-model"))
        return false;
    d.enabled = true;
    const auto args = effect_arguments(c, {}, {}).join(' ');
    if (!c.processed() || !args.contains("passthrough.frag.spv") || !args.contains("--dream-layer Mixed_6c --dream-iterations 3 --dream-strength 0.08 --dream-feedback 0.7") || args.contains("--dream-headless"))
        return false;
    edit.clips.append(c);
    if (!edit.split(3) || edit.clips[1].dream.model_file != d.model_file)
        return false;
    edit.clips[0].dream.enabled = false;
    auto &second = edit.clips[1];
    second.gpu = "1,2";
    second.dream.gpu_filter_first = second.dream.deep_original = true;
    const auto flags = effect_arguments(second, {}, {});
    if (!flags.contains("--gpu-filter-before-dream") || !flags.contains("--dream-headless") || flags.contains("--deep-orig") || !second.dream.arguments(false).contains("--deep-orig"))
        return false;
    edit.beat_markers = {2, 5};
    auto saved = edit.json(temp.path());
    const auto clips = saved["clips"].toArray();
    if (saved["version"].toInt() != 5 || clips.at(1).toObject()["dream"].toObject()["model"] != "dream model.pt")
        return false;
    Project copy;
    const auto reload = [&](const QJsonObject &object) {
        QFile file(temp.filePath("dream.acmxtimeline"));
        if (!file.open(QIODevice::WriteOnly))
            return false;
        file.write(QJsonDocument(object).toJson());
        file.close();
        return load(file.fileName(), copy).isEmpty();
    };
    if (!reload(saved) || copy.json(temp.path()) != saved || copy.clips[0].processed())
        return false;
    const auto preflight = [&](bool available) {
        return render(copy, {{}, {}, {}, available}, temp.filePath("test.mp4"), true, {});
    };
    if (!preflight(true).contains("Clip 2: Deep Dream model unavailable") || !preflight(false).contains("WITH_DEEP_DREAM"))
        return false;
    PreviewCache cache;
    cache.begin(preview_job(copy, 3), {});
    if (!cache.active.matches(copy, {}))
        return false;
    copy.clips[1].dream.iterations++;
    if (cache.active.matches(copy, {}))
        return false;
    copy.clips[1].dream.iterations--;
    QFile model(d.model_file);
    if (!model.open(QIODevice::WriteOnly) || cache.active.matches(copy, {}))
        return false;
    second.dream.feedback = 1;
    if (reload(edit.json(temp.path())) || copy.json(temp.path()) != saved)
        return false;
    second.dream.feedback = 0.7;
    second.dnn = "edge";
    if (reload(edit.json(temp.path())))
        return false;
    second.dnn.clear();
    second.animation.curves["dream_strength"] = {{0, 0.01}, {2, 0.05}};
    const auto animated = edit.json(temp.path());
    return reload(animated) && copy.json(temp.path()) == animated && copy.beat_markers == edit.beat_markers;
}

static bool test_beats() {
    BeatOptions options;
    BeatDetector detector(options);
    // Diagnostic impulses at 120 BPM in opposite-phase stereo. Feed partial
    // samples, including a boundary in the middle of the first attack.
    QByteArray pcm(48000 * 4 * 3, '\0');
    const auto pulse = QByteArray::fromHex("ff7f0080");
    for (int i = 0; i < 6; ++i)
        pcm.replace((4800 + i * 24000) * 4, 4, pulse);
    detector.append(pcm.left(19201));
    detector.append(pcm.mid(19201));
    const auto detected = detector.finish(30, 90);
    if (detected.markers != QVector<int>{3, 18, 33, 48, 63, 78} || detected.bpm != 120)
        return false;
    BeatDetector silent(options);
    silent.append(QByteArray(48000 * 4, '\0'));
    if (!silent.finish(30, 30).markers.isEmpty())
        return false;
    options.peaks = true;
    options.threshold_db = -6;
    BeatDetector peaks(options);
    pcm.fill('\0');
    pcm.replace(0, 4, QByteArray::fromHex("00080000")); // below threshold
    pcm.replace(48000 * 4, 4, QByteArray::fromHex("00600000"));
    pcm.replace(52800 * 4, 4, pulse); // louder peak inside minimum spacing
    pcm.replace(pcm.size() - 4, 4, pulse);
    peaks.append(pcm);
    if (peaks.finish(30, 90).markers != QVector<int>{33, 89})
        return false;
    Project edit;
    edit.media.append(Media{"video.mkv", 3, false});
    edit.clips.append(Clip{0, 0, 90});
    const auto before = preview_job(edit, 0).json(".");
    edit.beat_markers = detected.markers;
    if (edit.json(".")["version"].toInt() != 4 || preview_job(edit, 0).json(".") != before || !edit.split(33))
        return false;
    if (!edit.change_fps(60) || edit.beat_markers != QVector<int>{6, 36, 66, 96, 126, 156})
        return false;
    edit.beat_markers = {1, 2, 3, 179};
    return edit.change_fps(10) && edit.beat_markers == QVector<int>{0, 1, 29};
}

static bool test_audio_tracks() {
    QTemporaryDir temp;
    QFile wav(temp.filePath("audio clip.wav"));
    if (!wav.open(QIODevice::WriteOnly))
        return false;
    QDataStream pcm(&wav);
    pcm.setByteOrder(QDataStream::LittleEndian);
    pcm.writeRawData("RIFF", 4);
    pcm << quint32(16036);
    pcm.writeRawData("WAVEfmt ", 8);
    pcm << quint32(16) << quint16(1) << quint16(1) << quint32(8000) << quint32(16000) << quint16(2) << quint16(16);
    pcm.writeRawData("data", 4);
    pcm << quint32(16000);
    wav.write(QByteArray(16000, '\0'));
    wav.close();
    Project edit;
    edit.source_gain = 40;
    edit.reactivity.source = "a3";
    edit.audio_clips.append(AudioClip{wav.fileName(), 2, 6, 3, 27, 75, 12, 6});
    edit.audio_clips.append(AudioClip{wav.fileName(), 3, 18, 0, 30, 50, 3, 0, true});
    const auto saved = edit.json(temp.path());
    QFile file(temp.filePath("audio.acmxtimeline"));
    if (saved["version"].toInt() != 3 || !file.open(QIODevice::WriteOnly))
        return false;
    file.write(QJsonDocument(saved).toJson());
    file.close();
    Project copy;
    if (!load(file.fileName(), copy).isEmpty() || saved != copy.json(temp.path()) || copy.reactivity.lane() != 3)
        return false;
    auto moved = copy;
    moved.reactivity.source = "file";
    moved.reactivity.file = temp.filePath("missing.wav");
    for (auto &clip : moved.audio_clips)
        clip.path = moved.reactivity.file;
    MediaLinks audio(moved);
    audio.choose(moved.reactivity.file, wav.fileName());
    if (audio.entries().size() != 1 || !audio.apply(moved).isEmpty() || moved.reactivity.file != wav.fileName() ||
        moved.audio_clips[0].path != wav.fileName() || moved.audio_clips[1].path != wav.fileName() || moved.audio_clips[1].fade_in != 3)
        return false;
    copy.media.append(Media{"no-sound.mkv", 3, false});
    copy.clips.append(Clip{0, 0, 90});
    if (copy.audible(0, 6) || !copy.audible(6, 1) || copy.audible(30, 18))
        return false;
    auto part = copy.range(12, 6);
    if (part.audio_clips.size() != 1 || part.audio_clips[0].start != 6 || !part.audible(0, 6))
        return false;
    if (mix_audio(part, 0, 6) != mix_audio(copy, 12, 6) || !mix_audio(copy, 0, 90, 3).contains(wav.fileName()))
        return false;
    if (!copy.split(12) || !copy.change_fps(60) || copy.audio_clips[0].start != 12 || copy.audio_clips[0].fade_in != 24 || copy.audio_clips[1].out != 60)
        return false;
    copy.audio_clips[1].lane = 2;
    if (copy.validate_audio().isEmpty())
        return false;
    copy.audio_clips[1].start = copy.audio_clips.first().end();
    if (!copy.validate_audio().isEmpty())
        return false;
    copy.audio_clips[0].fade_out = 25;
    return !copy.validate_audio().isEmpty();
}

static bool test_preview_cache() {
    PreviewCache cache;
    if (!cache.storage.isValid())
        return false;
    const auto write = [](const QString &path, const QByteArray &data) {
        QFile file(path);
        return file.open(QIODevice::WriteOnly) && file.write(data) == data.size();
    };
    const Tools tools;
    Project p;
    p.library = cache.storage.path();
    const auto shader = cache.storage.filePath("test.spv");
    if (!write(shader, "shader"))
        return false;
    p.media.append(Media{"unused.mkv", 10, false});
    p.media.append(Media{"source.mkv", 10, true});
    p.size = QSize(1920, 1080);
    p.clips.append(Clip{1, 30, 240, {"test.spv"}});
    p.clips.append(Clip{0, 0, 240});
    const auto job = preview_job(p, 30);
    if (job.size != QSize(960, 540) || job.frames() != 150 || job.timeline_offset != 30 || job.media.size() != 1 ||
        job.clips[0].source != 0 || job.clips[0].in != 60 || job.clips[0].out != 210 || job.output.audio != "pcm_s16le")
        return false;
    cache.begin(job, tools);
    const auto first_file = cache.active.file;
    if (!write(first_file, "test") || !cache.finish(p, tools, true) || cache.find(29) || !cache.find(30, true) ||
        !cache.find(179) || cache.find(179, true) || cache.find(180))
        return false;
    p.clips[1].mute = true;
    p.output.quality++;
    p.media.append(Media{"new.mkv", 10, false});
    cache.prune(p, tools);
    if (!cache.find(30) || !write(shader, "updated shader"))
        return false;
    cache.prune(p, tools);
    if (cache.find(30) || QFileInfo::exists(first_file))
        return false;
    cache.begin(job, tools);
    const auto stale = cache.active.file;
    p.processing.speed = 2;
    if (!write(stale, "test") || cache.finish(p, tools, true) || QFileInfo::exists(stale))
        return false;
    for (int i = 0; i < PreviewCache::limit + 1; ++i) {
        cache.begin(preview_job(p, i), tools);
        if (!write(cache.active.file, "test") || !cache.finish(p, tools, true))
            return false;
        if (i == PreviewCache::limit - 1)
            cache.use(0);
    }
    if (!cache.find(0, true) || cache.find(1, true) || cache.ready.size() != PreviewCache::limit)
        return false;
    p.output.audio = "none";
    cache.prune(p, tools);
    if (!cache.ready.isEmpty() || preview_job(p, p.frames() - 3).frames() != 3)
        return false;
    auto &clip = p.clips.first();
    clip.dnn = "onnx";
    clip.model = cache.storage.filePath("model.yaml");
    const auto model = cache.storage.filePath("model.onnx");
    const auto track = cache.storage.filePath("track.wav");
    p.reactivity.source = "file";
    p.reactivity.file = track;
    if (!write(clip.model, "model:\n  path: 'model.onnx'\n") || !write(model, "network") || !write(track, "audio"))
        return false;
    cache.begin(preview_job(p, 0), tools);
    if (!cache.active.matches(p, tools) || !write(model, "updated network") || cache.active.matches(p, tools))
        return false;
    cache.finish(p, tools, false);
    cache.begin(preview_job(p, 0), tools);
    if (!write(track, "updated track") || cache.active.matches(p, tools))
        return false;
    const auto incomplete = cache.active.file;
    return write(incomplete, "partial") && !cache.finish(p, tools, false) && !QFileInfo::exists(incomplete) && !cache.busy();
}

static bool test_waveform() {
    // One quiet bucket, a full-scale stereo transient, then a partial bucket.
    Waveform wave;
    const auto pulse = QByteArray::fromHex("ff7f0080");
    QByteArray pcm(481 * 4, '\0');
    pcm.replace(240 * 4, 4, pulse);
    wave.append(pcm.left(961));
    wave.append(pcm.mid(961));
    wave.finish();
    if (wave.peak(0, 240, false) || wave.peak(240, 480, false) != 255 || wave.peak(480, 960, false))
        return false;
    if (wave.peak(481, 721, true) || wave.peak(721, 722, true) != 255 || wave.peak(480, 722, true) != 255)
        return false;
    Waveform long_clip;
    QByteArray quiet(240 * 4 * 128, '\0');
    long_clip.append(quiet + pulse + quiet);
    long_clip.finish();
    if (long_clip.peak(0, 128 * 240, false) || long_clip.peak(0, 256 * 240, false) != 255 || long_clip.peak(3000000000LL, 3000000001LL, false))
        return false;

    Project edit;
    edit.media.append(Media{"video.mkv", 5, true});
    Clip clip{0, 30, 90};
    edit.reactivity.source = "file";
    edit.reactivity.file = "track.wav";
    edit.reactivity.loop = true;
    const auto source = soundtrack(edit, clip, 15);
    if (source.path != "video.mkv" || source.first != 30 || source.loop)
        return false;
    edit.reactivity.soundtrack = true;
    edit.timeline_offset = 90;
    const auto track = soundtrack(edit, clip, 15);
    if (track.path != "track.wav" || track.first != 105 || !track.loop)
        return false;
    clip.mute = true;
    if (!soundtrack(edit, clip, 15).path.isEmpty())
        return false;
    clip.mute = false;
    edit.output.audio = "none";
    return soundtrack(edit, clip, 15).path.isEmpty();
}

int main(int argc, char **argv) {
    QCoreApplication app(argc, argv);
    if (!test_render_queue())
        return 58;
    if (!test_stills())
        return 57;
    if (!test_playback_speed())
        return 56;
    if (!test_region_export())
        return 55;
    if (!test_marks())
        return 54;
    if (!test_relink())
        return 53;
    if (!test_recovery())
        return 52;
    if (!test_trim())
        return 51;
    if (!test_performance())
        return 50;
    if (!test_masks())
        return 49;
    if (!test_adjustments())
        return 48;
    if (!test_video_tracks())
        return 47;
    if (!test_random_effects())
        return 46;
    if (!test_shader_morph())
        return 44;
    if (!test_transitions())
        return 43;
    if (!test_effect_presets())
        return 42;
    if (!test_automation())
        return 41;
    if (!test_keyframes())
        return 39;
    if (!test_dream())
        return 38;
    if (!test_beats())
        return 37;
    if (!test_audio_tracks())
        return 36;
    if (!test_preview_cache())
        return 35;
    if (!test_waveform())
        return 34;
    // Preview and export use the same sample boundaries, including after
    // long seeks where 32-bit sample offsets would wrap.
    const auto filter = audio_filter(24 * 60 * 60 * 15, 13, 24);
    if (!filter.contains("atrim=start_sample=2592000000,") || !filter.contains("apad=whole_len=26000,atrim=end_sample=26000"))
        return 33;
    Project p;
    p.media.append(Media{"sample.mp4", 5, true, QSize(320, 180)});
    Clip c;
    c.in = 10;
    c.out = 100;
    c.shaders << "a.frag.spv" << "b.comp.spv" << "c.frag.spv";
    c.dnn = "background";
    c.model = "person.onnx";
    p.clips.append(c);
    if (p.split(0) || p.split(90) || !p.split(24) || p.split(24) || p.frames() != 90 || p.at(23) != 0 || p.at(24) != 1 || p.at(90) != -1)
        return 1;
    if (p.clips[0].out != 34 || p.clips[1].in != 34 || p.clips[1].shaders != c.shaders)
        return 2;
    const auto preview = p.range(20, 15);
    if (preview.frames() != 15 || preview.clips.size() != 2 || preview.clips.first().in != 30 || preview.clips.last().out != 45 || preview.timeline_offset != 20 || preview.range(4, 8).timeline_offset != 24)
        return 3;
    Project converted = p;
    if (!converted.change_fps(60) || converted.frames() != 180 || converted.clips[0].out != converted.clips[1].in || !converted.change_fps(30))
        return 12;
    if (!converted.split(1) || converted.change_fps(1) || converted.fps != 30 || converted.frames() != 90)
        return 13;
    const auto args = effect_arguments(c, "library", "assets");
    if (!args.contains("10:a.frag.spv10:b.comp.spv") || !args.contains("c.frag.spv") || !args.contains("--human") || !args.contains("--background"))
        return 4;
    QTemporaryDir temp;
    QFile file(temp.filePath("test.acmxtimeline"));
    if (!file.open(QIODevice::WriteOnly))
        return 5;
    file.write(R"({"format":"acmxvk-timeline","version":1,"fps":30,"width":320,"height":180,"media":[],"clips":[{"source":0,"in":0,"out":10}]})");
    file.close();
    if (load(file.fileName(), p).isEmpty() || p.frames() != 90)
        return 6;

    // A version 1 project keeps the old defaults. Saving upgrades it to version 2.
    if (!file.open(QIODevice::WriteOnly | QIODevice::Truncate))
        return 15;
    file.write(R"({"format":"acmxvk-timeline","version":1,"fps":24,"width":640,"height":360,"media":[],"clips":[]})");
    file.close();
    Project legacy;
    if (!load(file.fileName(), legacy).isEmpty() || legacy.output.json() != Output{}.json() || legacy.processing.history != "clip" || legacy.fps != 24)
        return 16;
    legacy.output.container = "mkv";
    legacy.output.audio = "flac";
    legacy.output.preset = "slow";
    legacy.output.rate = "bitrate";
    legacy.output.bitrate = "8M";
    legacy.output.parameters = "-bf 2 -refs 3";
    legacy.output.key_interval = 48;
    legacy.processing.history = "all";
    legacy.processing.layers = 12;
    legacy.processing.delay = 0;
    legacy.processing.array = true;
    legacy.processing.rotation = 90;
    legacy.processing.fit = "fill";
    legacy.processing.speed = 0.75;
    const auto saved = legacy.json(temp.path());
    if (saved["version"].toInt() != 2 || !file.open(QIODevice::WriteOnly | QIODevice::Truncate))
        return 17;
    file.write(QJsonDocument(saved).toJson());
    file.close();
    Project copy;
    if (!load(file.fileName(), copy).isEmpty() || copy.json(temp.path()) != saved)
        return 18;
    const auto encoded = copy.output.arguments(true).join(' ');
    if (!encoded.contains("-b:v 8M -preset slow -g 48 -bf 2 -refs 3 -c:a flac") || encoded.contains("-crf") || copy.output.arguments(false).contains("-c:a"))
        return 19;
    p.processing = copy.processing;
    const auto fx = effect_arguments(c, "library", "assets", p.range(5, 10).processing).join(' ');
    if (!fx.contains("--texture-cache-array --texture-cache-size 12 --cache-delay 0") || !fx.contains("--time-speed 0.75") || !copy.processing.scale_filter(copy.size).contains("crop=640:360"))
        return 20;
    c.history = true;
    p.processing.history = "off";
    if (effect_arguments(c, "library", "assets", p.processing).contains("--texture-cache-array") || !effect_arguments(c, "library", "assets").contains("--texture-cache"))
        return 21;
    copy.output.parameters = "-i movie.mp4";
    if (legacy.read_properties(copy.json(temp.path())).isEmpty() || legacy.json(temp.path()) != saved)
        return 22;
    copy.output.parameters.clear();
    copy.output.container = "webm";
    copy.processing.layers = 65;
    if (copy.output.validate().isEmpty() || copy.processing.validate().isEmpty())
        return 23;
    if (tool_command("My tools/ffmpeg", {"-i", "first clip.mov", "cut.mkv"}) != R"(> "My tools/ffmpeg" -i "first clip.mov" cut.mkv)")
        return 24;
    // Earlier version 2 projects have no reactivity section.
    const auto reload = [&](QJsonObject data) {
        if (!file.open(QIODevice::WriteOnly | QIODevice::Truncate))
            return false;
        file.write(QJsonDocument(data).toJson());
        file.close();
        return load(file.fileName(), copy).isEmpty();
    };
    auto old = saved;
    old.remove("reactivity");
    if (!reload(old) || !copy.reactivity.arguments().isEmpty())
        return 26;
    auto &reaction = legacy.reactivity;
    reaction.source = "file";
    if (reaction.validate().isEmpty())
        return 27;
    reaction.file = temp.filePath("test audio.wav");
    reaction.loop = reaction.audio_time = reaction.soundtrack = true;
    reaction.buffers = 12;
    reaction.sensitivity = 1.5;
    const auto reactive = legacy.json(temp.path());
    if (reactive["reactivity"].toObject()["file"] != "test audio.wav" || !reload(reactive) || copy.json(temp.path()) != reactive || !copy.reactivity.replace_audio())
        return 28;
    const auto options = copy.reactivity.arguments();
    if (!options.contains("--use-source-audio") || !options.contains("--audio-time") || !options.contains("1.5") || !options.contains("12"))
        return 29;
    reaction.buffers = 65;
    if (reload(legacy.json(temp.path())) || copy.json(temp.path()) != reactive)
        return 30;

    // Optional integration run: ffmpeg, acmxvk, assets, video with audio, silent video, destination, [ONNX YAML].
    if (argc == 1)
        return 0;
    if (argc != 7 && argc != 8)
        return 7;
    const QStringList paths = app.arguments();
    const Tools tools{paths[2], paths[3], paths[1]};
    Project edit;
    edit.size = QSize(320, 180);
    edit.output.container = QFileInfo(paths[6]).suffix().toLower();
    if (edit.output.container == "mkv") {
        edit.output.encoder = "ffv1";
        edit.output.rate = "default";
        edit.output.audio = "flac";
        edit.processing.history = "all";
        edit.processing.array = true;
        edit.processing.layers = 5;
    } else if (edit.output.container == "webm") {
        edit.output.encoder = "libvpx-vp9";
        edit.output.audio = "libopus";
        edit.processing.fit = "fill";
        edit.processing.rotation = 90;
        edit.processing.flip = true;
    } else if (edit.output.container == "mov") {
        edit.output.encoder = "prores_ks";
        edit.output.pixel = "yuv422p10le";
        edit.output.rate = "default";
        edit.output.audio = "pcm_s16le";
        edit.output.warning = true;
        edit.processing.flip = true;
    }
    edit.library = QDir(tools.assets).filePath("shaders");
    for (int i : {4, 5}) {
        Media m;
        const auto error = read_media(paths[i], m);
        if (!error.isEmpty()) {
            std::cerr << error.toStdString();
            return 8;
        }
        edit.media.append(m);
    }
    edit.clips.append(Clip{0, 3, 33});
    edit.split(15);
    edit.clips[1].shaders << "midi_slider.frag.spv" << "mandala_lotus.comp.spv";
    if (argc == 8) {
        edit.clips[1].dnn = "onnx";
        edit.clips[1].model = paths[7];
    }
    edit.clips.append(Clip{1, 0, 15});
    if (edit.output.container == "mov") {
        // Both branches must retain the same warning intro and clip clock.
        edit.clips[0].shaders << "midi_slider.frag.spv";
        edit.clips[0].morph_shaders << "compute_test.comp.spv";
        edit.clips[0].animation.curves["morph"] = {{0, 0}, {14, 1}};
    }
    if (edit.output.container == "mkv" || edit.output.container == "webm") {
        edit.clips[1].shaders = QStringList{"audio_reactive.frag.spv"};
        edit.clips[2].shaders = QStringList{"audio_spectrum.frag.spv"};
        if (edit.output.container == "mkv") {
            edit.beat_markers = {0, 15, 44};
            edit.clips[1].animation.curves["strength"] = {{0, 0}, {14, 1}};
            edit.clips[1].animation.curves["speed"] = {{0, 1}, {14, 0}};
            edit.clips[1].animation.curves["sensitivity"] = {{0, 0.1}, {14, 2}};
            edit.reactivity.source = "file";
            edit.reactivity.file = edit.media[0].path;
            edit.reactivity.soundtrack = true;
            edit.clips[1].mute = true;
        } else {
            edit.reactivity.source = "video";
        }
        if (check_audio_file(edit.media[1].path).isEmpty())
            return 31;
    }
    if (!file.open(QIODevice::WriteOnly | QIODevice::Truncate))
        return 9;
    file.write(QJsonDocument(edit.json(temp.path())).toJson());
    file.close();
    QString error = load(file.fileName(), p);
    if (error.isEmpty() && p.json(temp.path()) != edit.json(temp.path()))
        return 10;
    if (error.isEmpty() && render(p, tools, temp.filePath("cancelled." + p.output.container), true, [](int, int, const QString &) {}) != "Cancelled")
        return 14;
    QString console;
    if (error.isEmpty())
        error = render(p, tools, paths[6], false, [](int, int, const QString &line) { std::cout << line.toStdString() << std::endl; }, [&](const QString &text) { console += text + '\n'; });
    if (!error.isEmpty()) {
        std::cerr << error.toStdString();
        return 11;
    }
    if (!console.contains("--headless") || !console.contains("acmxvk:") || !console.contains("frame=") || console.contains('\r'))
        return 25;
    const int reactive_clips = edit.reactivity.external() ? 2 : edit.reactivity.source == "video" ? 1 : 0;
    if (console.count("offline source-audio synchronization") != reactive_clips)
        return 32;
    if (edit.output.container == "mkv" && (!console.contains("timeline keyframes enabled") || !console.contains("maskedmerge")))
        return 40;
    if (edit.output.container == "mov" && (!console.contains("Processing chain B") || !console.contains("maskedmerge")))
        return 45;
    return 0;
}
