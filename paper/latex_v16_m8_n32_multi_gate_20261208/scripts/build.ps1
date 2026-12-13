param(
    [string]$TectonicPath = '',
    [string[]]$Targets = @('main.tex', 'supplement.tex')
)

$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
$workspaceRoot = Split-Path -Parent (Split-Path -Parent $projectRoot)
$workspaceCompiler = Join-Path $workspaceRoot 'tmp/latex_toolchain/tectonic/tectonic.exe'
$outputDirectory = Join-Path $projectRoot 'build'
$compiler = $null

if ($TectonicPath) {
    $compiler = (Resolve-Path -LiteralPath $TectonicPath).Path
} else {
    $installedTectonic = Get-Command tectonic -ErrorAction SilentlyContinue
    if ($installedTectonic) {
        $compiler = $installedTectonic.Source
    } elseif (Test-Path -LiteralPath $workspaceCompiler -PathType Leaf) {
        $compiler = $workspaceCompiler
    }
}

$latexmk = $null
if (-not $compiler) {
    $latexmk = Get-Command latexmk -ErrorAction SilentlyContinue
    if (-not $latexmk) {
        throw 'No compiler found. Supply -TectonicPath, add tectonic to PATH, or install TeX Live/MiKTeX with latexmk.'
    }
}

if (-not $env:TECTONIC_CACHE_DIR) {
    if (Test-Path -LiteralPath $workspaceCompiler -PathType Leaf) {
        $env:TECTONIC_CACHE_DIR = Join-Path $workspaceRoot 'tmp/latex_toolchain/cache'
    } else {
        $env:TECTONIC_CACHE_DIR = Join-Path $projectRoot '.cache/tectonic'
    }
}
New-Item -ItemType Directory -Path $outputDirectory -Force | Out-Null

Push-Location -LiteralPath $projectRoot
try {
    $buildSequence = $Targets
    if (($Targets -contains 'main.tex') -or ($Targets -contains 'supplement.tex')) {
        $buildSequence = @('main.tex', 'supplement.tex', 'main.tex', 'supplement.tex')
        $Targets = @('main.tex', 'supplement.tex')
    }
    # External labels settle through alternating builds; validate only final logs.
    foreach ($target in $buildSequence) {
        if (-not (Test-Path -LiteralPath $target -PathType Leaf)) {
            throw "Missing LaTeX entry: $target"
        }
        if ($compiler) {
            & $compiler --untrusted --keep-logs --keep-intermediates --outdir $outputDirectory $target
        } else {
            & $latexmk.Source -pdf -interaction=nonstopmode -halt-on-error -file-line-error "-outdir=$outputDirectory" $target
        }
        if ($LASTEXITCODE -ne 0) {
            throw "Compilation failed for $target (exit $LASTEXITCODE). Inspect build/*.log."
        }
        $entryStem = [System.IO.Path]::GetFileNameWithoutExtension($target)
        if ($entryStem -in @('main', 'supplement')) {
            $crossrefDirectory = Join-Path $projectRoot 'crossrefs'
            New-Item -ItemType Directory -Path $crossrefDirectory -Force | Out-Null
            $auxPath = Join-Path $outputDirectory ($entryStem + '.aux')
            $labelLines = @(Get-Content -LiteralPath $auxPath | Where-Object { $_.StartsWith('\newlabel{') })
            if ($labelLines.Count -eq 0) { throw "No exported labels in $auxPath" }
            $exportedLabels = [string[]](@('\relax', '\HyperFirstAtBeginDocument{}') + $labelLines)
            [System.IO.File]::WriteAllLines((Join-Path $crossrefDirectory ($entryStem + '.aux')), $exportedLabels)
        }
    }
    foreach ($target in $Targets) {
        $stem = [System.IO.Path]::GetFileNameWithoutExtension($target)
        $pdf = Join-Path $outputDirectory ($stem + '.pdf')
        if (-not (Test-Path -LiteralPath $pdf -PathType Leaf)) { throw "Missing output: $pdf" }
        $log = Join-Path $outputDirectory ($stem + '.log')
        $unresolved = Select-String -LiteralPath $log -Pattern 'There were undefined references|There were undefined citations|Citation .* undefined|Reference .* undefined|LABELS NOT IMPORTED'
        if ($unresolved) { throw "Unresolved references remain in $log" }
        $bibLog = Join-Path $outputDirectory ($stem + '.blg')
        if (Test-Path -LiteralPath $bibLog -PathType Leaf) {
            $bibErrors = Select-String -LiteralPath $bibLog -Pattern 'There (?:was|were) [1-9][0-9]* error message|You can.t pop an empty literal stack|I couldn.t open'
            if ($bibErrors) { throw "BibTeX reported errors in $bibLog" }
        }
        Copy-Item -LiteralPath $pdf -Destination (Join-Path $projectRoot ($stem + '.pdf')) -Force
        Write-Host "Built $stem.pdf with resolved internal and external references."
    }
} finally {
    Pop-Location
}
