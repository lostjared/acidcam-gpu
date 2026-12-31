# Sources for additional notices

The [package index](PACKAGES.md) identifies the installed versions behind the
files in [vcpkg/](vcpkg/). These texts come from each package's
`share/<port>/copyright` with three adjustments. The PCRE2 entry uses the
full upstream license in place of a pointer. The SDL3 entry retains the
notices from three embedded headers and omits their implementation code.
The x264 entry includes the notice from the installed `x264.h`.

The [Flatpak recipe](../flatpak/io.github.lostjared.ACMX2.yml) pins the
shader collection, SPIR-V Headers, stable-diffusion.cpp and ggml. Its GLM,
JsonCpp, MXVK, RtAudio and RtMidi license texts matched the copies already
included here. The pinned SDL2_ttf notice has a different copyright year.
The [OpenCV notice](vcpkg/opencv4.txt) comes from the Windows package.
The license at the pinned Flatpak commit could not be retrieved for comparison.
The shaderc, glslang and SPIRV-Tools texts are upstream references for the
SDK-provided glslc. Verify these versions and notices when packaging Flatpak.

## Installed files and local sources

| Notice | Source |
| --- | --- |
| [CUDA-notices.txt](third-party/CUDA-notices.txt) | CUDA Toolkit 13.4 EULA.txt, Attachment B |
| [cuDNN-notices.txt](third-party/cuDNN-notices.txt) | cuDNN 9.26 LICENSE, third-party licenses section |
| [darts-clone.txt](third-party/darts-clone.txt) | stable-diffusion.cpp thirdparty/LICENSE.darts_clone.txt |
| [gcc-libs-COPYING.LIB.txt](third-party/gcc-libs-COPYING.LIB.txt) | vcpkg-gfortran licenses/gcc-libs/COPYING.LIB |
| [gcc-libs-COPYING.RUNTIME.txt](third-party/gcc-libs-COPYING.RUNTIME.txt) | vcpkg-gfortran licenses/gcc-libs/COPYING.RUNTIME |
| [gcc-libs-COPYING3.txt](third-party/gcc-libs-COPYING3.txt) | vcpkg-gfortran licenses/gcc-libs/COPYING3 |
| [gcc-libs-README.txt](third-party/gcc-libs-README.txt) | vcpkg-gfortran licenses/gcc-libs/README |
| [ggml.txt](third-party/ggml.txt) | ggml LICENSE at e20c3a14aa70ee84ca58499814206dd08d8026bc |
| [Hack.txt](third-party/Hack.txt) | Hack Regular 3.003, embedded name record 13 in both copies of font.ttf |
| [libmx2.txt](third-party/libmx2.txt) | libmx2 LICENSE at 27f624172b95cc3bfa90d71ba5b5979ef5ce33cf |
| [libtorch-clog.txt](third-party/libtorch-clog.txt) | PyTorch 2.13.0, QNNPACK deps/clog/LICENSE |
| [libtorch-llvm-openmp.txt](third-party/libtorch-llvm-openmp.txt) | PyTorch 2.13.0, third_party/llvm-openmp/LICENSE.txt |
| [libtorch-miniz.txt](third-party/libtorch-miniz.txt) | PyTorch 2.13.0, third_party/miniz-3.0.2/LICENSE |
| [libtorch-NOTICE.txt](third-party/libtorch-NOTICE.txt) | PyTorch 2.13.0 NOTICE |
| [libtorch-qnnpack.txt](third-party/libtorch-qnnpack.txt) | PyTorch 2.13.0, aten/src/ATen/native/quantized/cpu/qnnpack/LICENSE |
| [libwinpthread-COPYING.txt](third-party/libwinpthread-COPYING.txt) | vcpkg-gfortran licenses/libwinpthread/COPYING |
| [MXVK.txt](third-party/MXVK.txt) | MXVK LICENSE at 99e3b0fd71e162ac4fe6a6d0bf7b3d6108123223 |
| [sd-libwebm.txt](third-party/sd-libwebm.txt) | stable-diffusion.cpp thirdparty/libwebm/LICENSE.TXT |
| [sd-libwebp.txt](third-party/sd-libwebp.txt) | stable-diffusion.cpp thirdparty/libwebp/COPYING |
| [sd-miniz.txt](third-party/sd-miniz.txt) | License block from stable-diffusion.cpp thirdparty/miniz.h |
| [stable-diffusion.cpp.txt](third-party/stable-diffusion.cpp.txt) | stable-diffusion.cpp LICENSE at 8f191da9b58ebd927dab6bc425420baa58947d8b |
| [volk.txt](third-party/volk.txt) | License block from MXVK volk/volk.h |
| [Vulkan-SDK.txt](third-party/Vulkan-SDK.txt) | LunarG Vulkan SDK 1.4.357.0, Licenses/LICENSE.txt |
| [Windows-SDK-notices.rtf](third-party/Windows-SDK-notices.rtf) | Windows SDK 10.0.26100.0, sdk_third_party_notices.rtf |

## Upstream files

| Notice | Upstream source |
| --- | --- |
| [pcre2.txt](vcpkg/pcre2.txt) | [PCRE2Project/pcre2/pcre2-10.47/LICENCE.md](https://raw.githubusercontent.com/PCRE2Project/pcre2/pcre2-10.47/LICENCE.md) |
| [DXC-NOTICE.txt](third-party/DXC-NOTICE.txt) | [microsoft/DirectXShaderCompiler/v1.8.2502/ThirdPartyNotices.txt](https://raw.githubusercontent.com/microsoft/DirectXShaderCompiler/v1.8.2502/ThirdPartyNotices.txt) |
| [DXC.txt](third-party/DXC.txt) | [microsoft/DirectXShaderCompiler/v1.8.2502/LICENSE.TXT](https://raw.githubusercontent.com/microsoft/DirectXShaderCompiler/v1.8.2502/LICENSE.TXT) |
| [ffmpeg-LGPL-2.1.txt](third-party/ffmpeg-LGPL-2.1.txt) | [FFmpeg/FFmpeg/n9.0.1/COPYING.LGPLv2.1](https://raw.githubusercontent.com/FFmpeg/FFmpeg/n9.0.1/COPYING.LGPLv2.1) |
| [ffmpeg-LGPL-3.0.txt](third-party/ffmpeg-LGPL-3.0.txt) | [FFmpeg/FFmpeg/n9.0.1/COPYING.LGPLv3](https://raw.githubusercontent.com/FFmpeg/FFmpeg/n9.0.1/COPYING.LGPLv3) |
| [flatpak-sdl2-ttf.txt](third-party/flatpak-sdl2-ttf.txt) | [libsdl-org/SDL_ttf/4a318f8dfaa1bb6f10e0c5e54052e25d3c7f3440/LICENSE.txt](https://raw.githubusercontent.com/libsdl-org/SDL_ttf/4a318f8dfaa1bb6f10e0c5e54052e25d3c7f3440/LICENSE.txt) |
| [glad.txt](third-party/glad.txt) | [Dav1dde/glad/v0.1.36/LICENSE](https://raw.githubusercontent.com/Dav1dde/glad/v0.1.36/LICENSE) |
| [glslang.txt](third-party/glslang.txt) | [KhronosGroup/glslang/main/LICENSE.txt](https://raw.githubusercontent.com/KhronosGroup/glslang/main/LICENSE.txt) |
| [libjpeg-turbo-README.ijg](third-party/libjpeg-turbo-README.ijg) | [libjpeg-turbo/libjpeg-turbo/3.2.0/README.ijg](https://raw.githubusercontent.com/libjpeg-turbo/libjpeg-turbo/3.2.0/README.ijg) |
| [liblzma-0BSD.txt](third-party/liblzma-0BSD.txt) | [tukaani-project/xz/v5.8.4/COPYING.0BSD](https://raw.githubusercontent.com/tukaani-project/xz/v5.8.4/COPYING.0BSD) |
| [sd-httplib.txt](third-party/sd-httplib.txt) | [yhirose/cpp-httplib/v0.28.0/LICENSE](https://raw.githubusercontent.com/yhirose/cpp-httplib/v0.28.0/LICENSE) |
| [sd-json.txt](third-party/sd-json.txt) | [nlohmann/json/v3.11.2/LICENSE.MIT](https://raw.githubusercontent.com/nlohmann/json/v3.11.2/LICENSE.MIT) |
| [shaderc.txt](third-party/shaderc.txt) | [google/shaderc/main/LICENSE](https://raw.githubusercontent.com/google/shaderc/main/LICENSE) |
| [shaders.txt](third-party/shaders.txt) | [lostjared/shaders/40090a127ce7ad8f37f9dcde5835a43e7da51ee2/LICENSE](https://raw.githubusercontent.com/lostjared/shaders/40090a127ce7ad8f37f9dcde5835a43e7da51ee2/LICENSE) |
| [sljit.txt](third-party/sljit.txt) | [zherczeg/sljit/45f910b78c6605ebf5b53d3ec7cb00f2312fe417/LICENSE](https://raw.githubusercontent.com/zherczeg/sljit/45f910b78c6605ebf5b53d3ec7cb00f2312fe417/LICENSE) |
| [SPIRV-Headers.txt](third-party/SPIRV-Headers.txt) | [KhronosGroup/SPIRV-Headers/04fd3caa1e8267e4d95c806cad901181728e1006/LICENSE](https://raw.githubusercontent.com/KhronosGroup/SPIRV-Headers/04fd3caa1e8267e4d95c806cad901181728e1006/LICENSE) |
| [SPIRV-Tools.txt](third-party/SPIRV-Tools.txt) | [KhronosGroup/SPIRV-Tools/main/LICENSE](https://raw.githubusercontent.com/KhronosGroup/SPIRV-Tools/main/LICENSE) |
| [stb.txt](third-party/stb.txt) | [nothings/stb/master/LICENSE](https://raw.githubusercontent.com/nothings/stb/master/LICENSE) |
| [Vulkan-Apache-2.0.txt](third-party/Vulkan-Apache-2.0.txt) | [KhronosGroup/Vulkan-Headers/v1.4.357/LICENSES/Apache-2.0.txt](https://raw.githubusercontent.com/KhronosGroup/Vulkan-Headers/v1.4.357/LICENSES/Apache-2.0.txt) |
| [Vulkan-Headers.txt](third-party/Vulkan-Headers.txt) | [KhronosGroup/Vulkan-Headers/v1.4.357/LICENSE.md](https://raw.githubusercontent.com/KhronosGroup/Vulkan-Headers/v1.4.357/LICENSE.md) |
| [Vulkan-MIT.txt](third-party/Vulkan-MIT.txt) | [KhronosGroup/Vulkan-Headers/v1.4.357/LICENSES/MIT.txt](https://raw.githubusercontent.com/KhronosGroup/Vulkan-Headers/v1.4.357/LICENSES/MIT.txt) |
| [zip.txt](third-party/zip.txt) | [kuba--/zip/master/LICENSE.txt](https://raw.githubusercontent.com/kuba--/zip/master/LICENSE.txt) |
