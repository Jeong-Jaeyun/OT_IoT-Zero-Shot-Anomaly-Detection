param(
    [int[]]$Seeds = @(1, 2, 3),
    [string[]]$Variants = @("low", "medium", "high"),
    [int]$IdleSeconds = 20,
    [switch]$IncludeBaseline,
    [switch]$BaselineOnly,
    [switch]$Execute,
    [string]$Python = "py",
    [string]$OutputDir = ""
)

$ErrorActionPreference = "Stop"

$ProjectRoot = Split-Path -Parent $PSScriptRoot
$ScenarioRoot = Join-Path $ProjectRoot "src\attack_simulator\scenarios"
$ArtifactRoot = if ($OutputDir) { $OutputDir } else { Join-Path $ProjectRoot "data\raw\Ransomware" }
New-Item -ItemType Directory -Force -Path $ArtifactRoot | Out-Null

$CollectionId = "attack_collection_{0}" -f (Get-Date).ToUniversalTime().ToString("yyyyMMddTHHmmssZ")
$CsvPath = Join-Path $ArtifactRoot "$CollectionId.csv"
$JsonlPath = Join-Path $ArtifactRoot "$CollectionId.jsonl"

$AttackProfiles = @(
    "worm_fast",
    "human_operated",
    "privilege_heavy",
    "stealth_dwell",
    "data_only_extortion",
    "multi_extortion_quad_pressure",
    "cross_platform_infra",
    "identity_lotl"
)
$Profiles = @()
if (-not $BaselineOnly) {
    $Profiles += $AttackProfiles
}
if ($IncludeBaseline -or $BaselineOnly) {
    $Profiles += "classic_sequential"
}
if ($Profiles.Count -eq 0) {
    throw "No profiles selected."
}

$rows = New-Object System.Collections.Generic.List[object]
$total = $Profiles.Count * $Variants.Count * $Seeds.Count
$index = 0

Write-Host "collection_id=$CollectionId"
Write-Host "execute=$($Execute.IsPresent)"
Write-Host "profiles=$($Profiles.Count) variants=$($Variants.Count) seeds=$($Seeds.Count) total_runs=$total"
Write-Host "idle_seconds=$IdleSeconds"
Write-Host "csv=$CsvPath"
Write-Host "jsonl=$JsonlPath"
Write-Host "Start packet capture in a separate Administrator PowerShell before running with -Execute."

foreach ($profile in $Profiles) {
    foreach ($variant in $Variants) {
        foreach ($seed in $Seeds) {
            $index += 1
            $script = Join-Path $ScenarioRoot "$profile.py"
            if (-not (Test-Path $script)) {
                throw "Scenario script not found: $script"
            }

            if ($IdleSeconds -gt 0) {
                Start-Sleep -Seconds $IdleSeconds
            }

            $runId = "{0}_{1}_seed{2}_{3}" -f $profile, $variant, $seed, $CollectionId
            $startUtc = (Get-Date).ToUniversalTime().ToString("o")
            Write-Host ("[{0}/{1}] {2} variant={3} seed={4} run_id={5}" -f $index, $total, $profile, $variant, $seed, $runId)

            $args = @(
                $script,
                "--variant", $variant,
                "--seed", [string]$seed,
                "--run-id", $runId,
                "--label", "attack",
                "--output-dir", $ArtifactRoot
            )
            if ($Execute) {
                $args += "--execute"
            }

            $output = & $Python @args 2>&1
            $exitCode = $LASTEXITCODE
            $endUtc = (Get-Date).ToUniversalTime().ToString("o")
            $outputText = ($output | Out-String).Trim()

            $manifest = ""
            $jsonl = ""
            foreach ($line in ($outputText -split "`r?`n")) {
                if ($line -like "manifest=*") {
                    $manifest = $line.Substring("manifest=".Length)
                } elseif ($line -like "jsonl=*") {
                    $jsonl = $line.Substring("jsonl=".Length)
                }
            }

            $record = [pscustomobject]@{
                collection_id = $CollectionId
                run_index = $index
                profile = $profile
                variant = $variant
                seed = $seed
                run_id = $runId
                label = "attack"
                execute = [bool]$Execute
                start_utc = $startUtc
                end_utc = $endUtc
                idle_seconds_before = $IdleSeconds
                exit_code = $exitCode
                scenario_script = $script
                manifest = $manifest
                jsonl = $jsonl
            }
            $rows.Add($record)
            $record | ConvertTo-Json -Compress | Add-Content -Path $JsonlPath -Encoding UTF8
            $rows | Export-Csv -Path $CsvPath -NoTypeInformation -Encoding UTF8

            if ($exitCode -ne 0) {
                Write-Host $outputText
                throw "Scenario failed: profile=$profile variant=$variant seed=$seed exit_code=$exitCode"
            }
        }
    }
}

Write-Host "collection complete"
Write-Host "csv=$CsvPath"
Write-Host "jsonl=$JsonlPath"
