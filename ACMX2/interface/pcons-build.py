#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = ["pcons>=0.24"]
# ///
"""pcons build for the ACMX2 Qt 6 interface and MIDI map utility.

The CMakeLists.txt equivalent used AUTOMOC/AUTOUIC/AUTORCC; here
QtProgram() does the same job: the .qrc goes straight into sources and
every Q_OBJECT header (editor.hpp, main_window.hpp, syntax.hpp, ...) is
found by the generate-time scan — no header list needed at all.

Note: the checked-in qrc_qresource.cpp is a stale generated file and is
deliberately not a source; pcons generates its own from qresource.qrc.

Usage:
    pcons -B build/interface-pcons --reconfigure
    pcons -B build/interface-pcons VARIANT=debug

The install alias matches CMake's executable and desktop-entry installation:

    pcons -B build/interface-pcons \
        PCONS_INSTALL_PREFIX=/opt/acmx \
        PCONS_FINAL_PREFIX=/opt/acmx all install
"""

import os
import shutil
from pathlib import Path

from pcons import Project, find_c_toolchain, get_platform
from pcons.toolchains.qt import find_qt

project = Project("acmx2_interface")
project_dir = Path(__file__).parent.resolve()
platform = get_platform()


def configure_homebrew_paths() -> None:
    """Let find_qt() locate an unlinked Homebrew Qt installation on macOS."""
    if not platform.is_macos:
        return
    binary_dirs: list[str] = []
    for prefix in (Path("/opt/homebrew"), Path("/usr/local")):
        qt_bin = prefix / "opt" / "qt" / "bin"
        if qt_bin.is_dir():
            binary_dirs.append(str(qt_bin))
    if binary_dirs:
        os.environ["PATH"] = os.pathsep.join(binary_dirs + [os.environ.get("PATH", "")])


configure_homebrew_paths()
env = project.Environment(toolchain=find_c_toolchain())
env.cxx.set_standard(17)
env.set_variant(os.environ.get("VARIANT", "release"))

qt = find_qt(
    project, env, modules=["Core", "Gui", "Widgets", "Concurrent", "Network"]
)
ffmpeg = project.find_package("libavcodec")
if ffmpeg is None:
    raise SystemExit("FFmpeg development libraries are required (libavcodec, libavformat, libavutil)")
for ffmpeg_component in ("libavformat", "libavutil"):
    component = project.find_package(ffmpeg_component)
    if component is None:
        raise SystemExit(f"FFmpeg development library is required ({ffmpeg_component})")
    ffmpeg.link(component)

if not platform.is_windows:
    env.cxx.flags.append("-pthread")
    env.link.flags.append("-pthread")
if platform.is_linux:
    # Qt on Linux is built with reduced relocations and requires PIC objects.
    env.cxx.flags.append("-fPIC")
if platform.is_windows:
    env.link.libs.extend(["ole32", "oleaut32", "strmiids"])


def windows_icon_source(name: str, rc_file: Path, icon_file: Path):
    if not platform.is_windows:
        return []
    if env.has_tool("rc"):
        return [rc_file]
    windres = shutil.which("windres")
    if windres is None:
        raise SystemExit("A Windows resource compiler is required to embed win-icon.ico")
    resource = project.Command(
        f"{name}-windows-icon",
        env,
        target=project_dir / project.build_dir / f"{name}-icon{platform.object_suffix}",
        source=rc_file,
        command=[windres, "--input", "$SOURCE", "--output", "$TARGET", "--output-format", "coff"],
    )
    resource.depends(icon_file)
    return [resource]

timeline_audio = project.find_package("sdl2")
if timeline_audio is not None:
    env.cxx.flags.append("-DACMX_TIMELINE_AUDIO")

app = project.QtProgram(
    "acmx2_interface",
    env,
    sources=[
        "audio-playlist.cpp",
        "audio-window.cpp",
        "acmxvk-source-manifest.cpp",
        "custom-uniforms.cpp",
        "deep-dream-configuration.cpp",
        "deep-dream-settings.cpp",
        "stable-diffusion-settings.cpp",
        "editor.cpp",
        "effect-pack-browser.cpp",
        "effect-pack-controls.cpp",
        "effect-pack-models.cpp",
        "effect-pack-project.cpp",
        "effect-pack-transfer.cpp",
        "find-shader.cpp",
        "gpufilter.cpp",
        "library-builder.cpp",
        "main.cpp",
        "main_window.cpp",
        "metadata-viewer.cpp",
        "media-probe.cpp",
        "midi-settings.cpp",
        "playlist.cpp",
        "prop.cpp",
        "settings.cpp",
        "shader.cpp",
        "shader-manifest.cpp",
        "shaderlibrary.cpp",
        "shaderpass.cpp",
        "syntax.cpp",
        "timeline.cpp",
        "timeline-transitions.cpp",
        "timeline-transition-dialog.cpp",
        "timeline-morph-dialog.cpp",
        "timeline-random.cpp",
        "timeline-random-dialog.cpp",
        "timeline-thumbnails.cpp",
        "timeline-video.cpp",
        "timeline-mask.cpp",
        "timeline-trim.cpp",
        "timeline-timing.cpp",
        "timeline-recovery.cpp",
        "timeline-relink.cpp",
        "timeline-relink-dialog.cpp",
        "timeline-mask-dialog.cpp",
        "timeline-video-dialog.cpp",
        "timeline-adjustments-dialog.cpp",
        "timeline-audio.cpp",
        "timeline-audio-dialog.cpp",
        "timeline-beats.cpp",
        "timeline-beats-dialog.cpp",
        "timeline-markers-dialog.cpp",
        "timeline-output.cpp",
        "timeline-properties.cpp",
        "timeline-editor.cpp",
        "timeline-presets.cpp",
        "timeline-automation.cpp",
        "timeline-keyframes.cpp",
        "timeline-keyframes-dialog.cpp",
        "timeline-playback.cpp",
        "timeline-preview.cpp",
        "timeline-queue.cpp",
        "timeline-queue-dialog.cpp",
        "timeline-performance.cpp",
        "timeline-waveform.cpp",
        "timeline-workspace.cpp",
        "timeline-shortcuts.cpp",
        "uniform-reference.cpp",
        "qresource.qrc",
        *windows_icon_source(
            "acmx2-interface",
            project_dir / "win-icon.rc",
            project_dir / "win-icon.ico",
        ),
    ],
    link=[qt.Widgets, qt.Gui, qt.Concurrent, qt.Network, qt.Core, ffmpeg]
    + ([timeline_audio] if timeline_audio is not None else []),
)
if platform.is_windows:
    app.private.link_flags.append("-mwindows")

# The ACMXVK source-library builder is installed beside the interface just as
# it is in CMake.  Keep its manifest implementation shared with the GUI.
acmxvk_source_manifest = project.Program(
    "create_acmxvk_source_manifest",
    env,
    sources=[
        "acmxvk-source-manifest-cli.cpp",
        "acmxvk-source-manifest.cpp",
    ],
)
acmxvk_source_manifest.private.include_dirs.append(".")
acmxvk_source_manifest.link(qt.Core)

rtmidi = project.find_package("rtmidi")
assert rtmidi is not None

midi_env = env.clone()
midi_env.cxx.set_standard(20)
midi_env.cxx.flags.extend(["-O3", "-Wall", "-pedantic"])

midi_sources = ["midi-map/main.cpp", "midi-map/midi_window.cpp"]

midi_map = project.QtProgram(
    "midi_map",
    midi_env,
    sources=midi_sources,
    link=[qt.Widgets, rtmidi],
)
midi_map.output_name = "midi-map"
if platform.is_windows:
    midi_map.private.link_flags.append("-mwindows")

installed = [
    project.Install("bin", [app, acmxvk_source_manifest]),
    project.InstallAs("bin/midi-map", midi_map, name="install_midi_map"),
    project.Install("share/applications", ["acmx2-interface.desktop"]),
    project.Install("share/acmx2", [project_dir.parent / "data" / "win-icon.png"]),
]
project.Alias("install", *installed)
