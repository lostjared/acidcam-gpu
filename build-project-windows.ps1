# Run in an x64 Visual Studio Developer PowerShell with Ninja on PATH.
[CmdletBinding()]
param(
    [string]$VcpkgRoot = $env:VCPKG_ROOT,
    [string]$DependencyPrefix = "$HOME\mxvk-install",
    [string]$BuildRoot,
    [switch]$Cuda,
    [string]$CudaArchitectures = 'native',
    [switch]$Dnn,
    [switch]$DeepDream,
    [string]$TorchPrefix,
    [ValidateRange(1, 256)][int]$Jobs = 4
)

$ErrorActionPreference = 'Stop'
if ($env:VSCMD_ARG_TGT_ARCH -ne 'x64') {
    throw 'Run this script in an x64 Visual Studio Developer PowerShell.'
}
if (-not $VcpkgRoot -or -not (Test-Path "$VcpkgRoot\installed\x64-windows")) {
    throw 'Use -VcpkgRoot to select a classic vcpkg installation with x64-windows packages.'
}
$VcpkgRoot = (Resolve-Path -LiteralPath $VcpkgRoot).Path
$DependencyPrefix = (Resolve-Path -LiteralPath $DependencyPrefix).Path
if (-not $BuildRoot) { $BuildRoot = Join-Path $PSScriptRoot 'build\windows' }
$BuildRoot = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($BuildRoot)
$prefix = "$BuildRoot\install"
$packages = "$VcpkgRoot\installed\x64-windows"
if ($DeepDream) {
    if (-not $TorchPrefix) {
        $TorchPrefix = "$VcpkgRoot\installed\x64-windows-libtorch-release"
        if (-not (Test-Path "$TorchPrefix\share\torch\TorchConfig.cmake")) { $TorchPrefix = $packages }
    }
    if (-not (Test-Path "$TorchPrefix\share\torch\TorchConfig.cmake") -or
        -not (Test-Path "$TorchPrefix\bin\torch_cuda.dll")) {
        throw 'Use -TorchPrefix to select a CUDA-enabled vcpkg LibTorch installation.'
    }
    $TorchPrefix = (Resolve-Path -LiteralPath $TorchPrefix).Path
}
$pkgconf = "$packages\tools\pkgconf\pkgconf.exe"
$deployQt = "$packages\tools\Qt6\bin\windeployqt.exe"
foreach ($tool in @('cmake', 'ninja', 'cl', 'glslc', $pkgconf, $deployQt)) {
    Get-Command $tool -ErrorAction Stop | Out-Null
}

function Invoke-AcmxBuild {
    param([string]$Source, [string[]]$Options = @())
    $dir = Join-Path $BuildRoot (Split-Path $Source -Leaf)
    $prefixPath = "$prefix;$DependencyPrefix"
    if ($Source -eq 'ACMXVK') {
        $Options += "-DWITH_DEEP_DREAM=$($DeepDream.IsPresent)"
        if ($DeepDream) {
            $prefixPath += ";$TorchPrefix"
            $Options += @("-DTorch_DIR=$TorchPrefix\share\torch", "-DCaffe2_DIR=$TorchPrefix\share\Caffe2")
        }
    }
    $configure = @(
        '-G', 'Ninja', '-DCMAKE_BUILD_TYPE=Release', '-DCMAKE_CXX_COMPILER=cl'
        "-DCMAKE_TOOLCHAIN_FILE=$VcpkgRoot\scripts\buildsystems\vcpkg.cmake"
        '-DVCPKG_TARGET_TRIPLET=x64-windows'
        "-DCMAKE_PREFIX_PATH=$prefixPath"
        "-DCMAKE_INSTALL_PREFIX=$prefix"
    )
    if ($Source -ne 'ACMX2/interface/midi-map') {
        $configure += "-DPKG_CONFIG_EXECUTABLE=$pkgconf"
    }
    cmake -S "$PSScriptRoot\$Source" -B $dir @configure @Options
    if ($LASTEXITCODE) { throw "Configuration failed for $Source" }
    cmake --build $dir --parallel $Jobs
    if ($LASTEXITCODE) { throw "Build failed for $Source" }
    if ($Source -eq 'ACMXVK' -and $DeepDream -and $TorchPrefix -ne $packages) {
        # vcpkg app-local only searches the main triplet. Stage the separate
        # LibTorch runtime without replacing shared OpenCV or Qt dependencies.
        $runtime = @('torch*.dll', 'c10*.dll', 'caffe2_nvrtc.dll', 'fbgemm.dll', 'asmjit.dll',
                     'magma*.dll', 'mimalloc*.dll', 'openblas.dll', 'liblapack.dll', 'sleef*.dll')
        Get-ChildItem -Path "$TorchPrefix\bin\*.dll" -Include $runtime -File |
            Copy-Item -Destination $dir -Force
        Get-ChildItem -Path "$DependencyPrefix\bin\*.dll" -Include 'libgfortran*.dll', 'libgcc_s*.dll', 'libquadmath*.dll', 'libwinpthread*.dll' -File |
            Copy-Item -Destination $dir -Force
    }
    cmake --install $dir
    if ($LASTEXITCODE) { throw "Install failed for $Source" }

    # Ninja stages vcpkg DLLs beside each executable. ACMXVK installs its own.
    if ($Source -ne 'ACMXVK' -and $Source -ne 'acidcam-gpu') {
        Get-ChildItem -LiteralPath $dir -File -Filter '*.dll' |
            Copy-Item -Destination "$prefix\bin" -Force
    }
}

$previousPkgPath = $env:PKG_CONFIG_PATH
try {
    $env:PKG_CONFIG_PATH = "$packages\lib\pkgconfig;$packages\share\pkgconfig"
    $engineOptions = @(
        '-DAUDIO=ON', '-DMIDI=ON', '-DWEBP=ON', '-DTIFF=ON'
        "-DWITH_CUDA=$($Cuda.IsPresent)", "-DWITH_OPENCV_DNN=$($Dnn.IsPresent)"
    )
    if ($Cuda) {
        $arch = "-DCMAKE_CUDA_ARCHITECTURES=$CudaArchitectures"
        Invoke-AcmxBuild 'acidcam-gpu' @($arch)
        $engineOptions += @($arch, "-Dacidcam-gpu_DIR=$prefix\lib\cmake\acidcam-gpu")
    }
    Invoke-AcmxBuild 'ACMX2' ($engineOptions + '-DCMAKE_C_COMPILER=cl')
    Invoke-AcmxBuild 'ACMXVK' $engineOptions
    Invoke-AcmxBuild 'ACMX2/interface' @('-DCMAKE_C_COMPILER=cl')
    Invoke-AcmxBuild 'ACMX2/interface/midi-map'

    & $deployQt --release --no-translations --no-compiler-runtime --no-opengl-sw "$prefix\bin\acmx2_interface.exe"
    if ($LASTEXITCODE) { throw 'Qt runtime deployment failed.' }
    # Qt plugins can pull in Qt6Network after vcpkg's post-link deployment.
    if (Test-Path "$prefix\bin\Qt6Network.dll") {
        Get-ChildItem -LiteralPath "$packages\bin" -File -Filter 'libcrypto*.dll' |
            Copy-Item -Destination "$prefix\bin" -Force
    }

    # The widget test runs from the build tree and requests Qt's offscreen plugin.
    New-Item -ItemType Directory -Force "$BuildRoot\interface\platforms" | Out-Null
    Copy-Item "$packages\Qt6\plugins\platforms\qoffscreen.dll" "$BuildRoot\interface\platforms" -Force
    Write-Host "ACMX is ready in $prefix\bin"
} finally {
    $env:PKG_CONFIG_PATH = $previousPkgPath
}
