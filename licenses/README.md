# ACMX licenses and notices

| Scope | License |
| --- | --- |
| Project code, including ACMXVK, acidcam-gpu and MXWrite | [BSD 2-Clause, 2026](project/root.txt) |
| ACMX2 command-line engine | [BSD 2-Clause, 2024](project/ACMX2.txt) |
| ACMX2/interface, including midi-map | [GNU GPL version 3](project/interface.txt) |
| [105 Git-tracked ONNX models](project/models.sha256) in `models/` | [MIT, 2026 Jared Bruni](project/ONNX-MIT.txt) |
| Hack Regular 3.003 in `ACMX2/data/font.ttf` and `ACMX2/interface/data/font.ttf` | [MIT and Bitstream Vera notices](third-party/Hack.txt) |

Jared Bruni trained the listed models on his own hardware using his artwork.
The MIT grant covers only the Git-tracked `.onnx` files identified by path
and checksum in the [manifest](project/models.sha256). It excludes untracked
files, PyTorch Deep Dream weights, external archives and the training artwork.
Include [ONNX-MIT.txt](project/ONNX-MIT.txt) when sharing these models.
The [ONNX library](vcpkg/onnx.txt) has its own license.

## Third-party software

The [Windows package index](PACKAGES.md) maps the 88 DLLs found under
`build/windows/install/bin` to the installed packages and Windows SDK.
It also lists supporting libraries and optional features. The
[additional notices](SOURCES.md) cover libmx2, MXVK, the font, graphics
headers, codecs, compiler runtimes, LibTorch and Flatpak components.
See [DEPENDENCIES.md](../DEPENDENCIES.md) for how the app uses them.

This software is based in part on the work of the Independent JPEG Group.
Portions of this software are copyright © 1996–2026 The FreeType Project
([freetype.org](https://freetype.org/)). All rights reserved.

## Before distributing binaries

- The inspected [FFmpeg](vcpkg/ffmpeg.txt) 9.0.1 package enables `gpl`,
  `x264` and `nvcodec`. It uses the GPL configuration. See the
  [x264 notice](vcpkg/x264.txt) and [FFmpeg licensing guidance](https://ffmpeg.org/legal.html).
  Check the exact release configuration and provide the required corresponding
  source and build information for the GPL components you distribute.
- The [Qt 6.11.1 package](vcpkg/qtbase.txt) contains multiple license texts.
  Check the [Qt terms](https://doc.qt.io/qt-6/licensing.html) for the modules
  and plugins shipped, including source and relinking requirements where applicable.
- Recheck each release against the actual files being distributed. Other
  platforms, container packages, downloaded shader packs and pretrained
  weights such as the optional Deep Dream `.pt` files can have different terms.
  This folder contains notices only. It does not supply corresponding source.

## SDK terms

The [CUDA 13.4 notices](third-party/CUDA-notices.txt) and
[cuDNN 9.26 notices](third-party/cuDNN-notices.txt) contain the third-party
sections of the installed NVIDIA license files. Consult the
[CUDA agreement](https://docs.nvidia.com/cuda/eula/index.html) and the
`LICENSE` in the cuDNN installation for the vendor terms on the selected
redistributables.

For the three Windows graphics DLLs, see the
[Windows SDK notices](third-party/Windows-SDK-notices.rtf),
[DirectX Shader Compiler license](third-party/DXC.txt) and
[additional notices](third-party/DXC-NOTICE.txt). Review the matching
[Windows SDK](https://learn.microsoft.com/en-us/windows/apps/windows-sdk/downloads)
distribution terms in `Licenses/10.0.26100.0/sdk_license.rtf`.
The proprietary SDK agreements are referenced separately from these notices.
