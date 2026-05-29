param(
    [string]$SourceRoot = "",
    [string]$ResultsRoot = ""
)

$ErrorActionPreference = "Stop"

$ProjectRoot = Split-Path -Parent $PSScriptRoot
if (-not $SourceRoot) {
    $SourceRoot = Join-Path $ProjectRoot "data\processed\experiments\lfses_schedule"
}
if (-not $ResultsRoot) {
    $ResultsRoot = Join-Path $ProjectRoot "results\lfses_schedule"
}

if (-not (Test-Path $SourceRoot)) {
    throw "Source result root not found: $SourceRoot"
}

function Get-PortablePath {
    param([string]$Path)
    $fullPath = [System.IO.Path]::GetFullPath($Path)
    $fullRoot = [System.IO.Path]::GetFullPath($ProjectRoot)
    if ($fullPath.StartsWith($fullRoot, [System.StringComparison]::OrdinalIgnoreCase)) {
        return $fullPath.Substring($fullRoot.Length).TrimStart('\', '/')
    }
    return $Path
}

function Update-PortableResultPaths {
    param([string]$Path)
    if ($Path -notmatch '\.(csv|json)$') {
        return
    }

    $content = Get-Content -Raw -Path $Path
    $updated = $content
    $updated = $updated -replace '(?i)[A-Z]:\\(?:[^\\\r\n",]+\\)*data\\processed\\experiments\\lfses_schedule', 'data\processed\experiments\lfses_schedule'
    $updated = $updated -replace '(?i)[A-Z]:\\(?:[^\\\r\n",]+\\)*results\\lfses_schedule', 'results\lfses_schedule'
    $updated = $updated -replace '(?i)[A-Z]:\\\\(?:[^\\\r\n",]+\\\\)*data\\\\processed\\\\experiments\\\\lfses_schedule', 'data\\processed\\experiments\\lfses_schedule'
    $updated = $updated -replace '(?i)[A-Z]:\\\\(?:[^\\\r\n",]+\\\\)*results\\\\lfses_schedule', 'results\\lfses_schedule'

    if ($updated -ne $content) {
        Set-Content -Path $Path -Value $updated -Encoding UTF8
    }
}

New-Item -ItemType Directory -Force -Path $ResultsRoot | Out-Null

$includeNames = @(
    "summary.csv",
    "manifest.json",
    "metrics.json",
    "family_summary.csv",
    "variant_summary.csv",
    "seed_summary.csv",
    "scores.csv",
    "diagnostic_features.csv"
)

Get-ChildItem -Path $SourceRoot -Recurse -File |
    Where-Object { $includeNames -contains $_.Name } |
    ForEach-Object {
        $relative = $_.FullName.Substring($SourceRoot.Length).TrimStart('\')
        $target = Join-Path $ResultsRoot $relative
        New-Item -ItemType Directory -Force -Path (Split-Path -Parent $target) | Out-Null
        Copy-Item -LiteralPath $_.FullName -Destination $target -Force
        Update-PortableResultPaths -Path $target
    }

$manifest = [ordered]@{
    created_at_utc = (Get-Date).ToUniversalTime().ToString("o")
    source_root = Get-PortablePath -Path $SourceRoot
    results_root = Get-PortablePath -Path $ResultsRoot
    copied_files = @($includeNames)
    excluded_intermediate_files = @(
        "combined_window_nodes.csv",
        "combined_window_edges.csv"
    )
}
$manifestPath = Join-Path $ResultsRoot "results_manifest.json"
$manifest | ConvertTo-Json -Depth 4 | Set-Content -Path $manifestPath -Encoding UTF8

Write-Host "results_root=$ResultsRoot"
Write-Host "manifest=$manifestPath"
