$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $PSScriptRoot

$Identity = [Security.Principal.WindowsIdentity]::GetCurrent()
$Principal = [Security.Principal.WindowsPrincipal]::new($Identity)
$IsAdmin = $Principal.IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)
if (-not $IsAdmin) {
    throw "Run PowerShell as Administrator, then run this script again."
}

$PathsFile = Join-Path $ProjectRoot "data\capture_paths.txt"
if (-not (Test-Path $PathsFile)) {
    throw "data\capture_paths.txt not found. Run .\scripts\start_mqtt_capture.ps1 first."
}

$Values = @{}
Get-Content $PathsFile | ForEach-Object {
    if ($_ -match "^([^=]+)=(.*)$") {
        $Values[$Matches[1]] = $Matches[2]
    }
}

$Etl = $Values["ETL"]
$Pcap = $Values["PCAPNG"]

pktmon stop
pktmon etl2pcap $Etl --out $Pcap

Write-Host "MQTT capture saved:"
Write-Host $Pcap
