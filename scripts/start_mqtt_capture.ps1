param(
    [string]$Broker,
    [int]$Port,
    [string]$OutputDir
)

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $PSScriptRoot

function Read-KeyValues {
    param([string]$Path)
    $Values = @{}
    if (Test-Path $Path) {
        Get-Content $Path | ForEach-Object {
            if ($_ -match "^([^=]+)=(.*)$") {
                $Values[$Matches[1]] = $Matches[2]
            }
        }
    }
    return $Values
}

function Read-MqttHints {
    param([string]$Path)
    $Hints = @{}
    if (Test-Path $Path) {
        $Text = Get-Content -Raw $Path
        if ($Text -match 'url:\s*"mqtt://([^:/"]+):(\d+)"') {
            $Hints["BROKER"] = $Matches[1]
            $Hints["PORT"] = $Matches[2]
        }
    }
    return $Hints
}

$Identity = [Security.Principal.WindowsIdentity]::GetCurrent()
$Principal = [Security.Principal.WindowsPrincipal]::new($Identity)
$IsAdmin = $Principal.IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)
if (-not $IsAdmin) {
    throw "Run PowerShell as Administrator, then run this script again."
}

$CapturePaths = Join-Path $ProjectRoot "data\capture_paths.txt"
$MqttHints = Read-MqttHints -Path (Join-Path $ProjectRoot "config\rashpi.mqtt")
$PreviousCapture = Read-KeyValues -Path $CapturePaths

if (-not $Broker) {
    $Broker = $env:MQTT_BROKER
}
if (-not $Broker) {
    $Broker = $PreviousCapture["BROKER"]
}
if (-not $Broker) {
    $Broker = $MqttHints["BROKER"]
}
if (-not $Broker) {
    throw "Broker is required. Use .\scripts\start_mqtt_capture.ps1 -Broker <ip-or-hostname> or set MQTT_BROKER."
}

if (-not $Port) {
    if ($env:MQTT_PORT) {
        $Port = [int]$env:MQTT_PORT
    } elseif ($PreviousCapture["PORT"]) {
        $Port = [int]$PreviousCapture["PORT"]
    } elseif ($MqttHints["PORT"]) {
        $Port = [int]$MqttHints["PORT"]
    } else {
        $Port = 1883
    }
}

if (-not $OutputDir) {
    $OutputDir = Join-Path $ProjectRoot "data\raw\Ransomware"
}
New-Item -ItemType Directory -Force -Path $OutputDir | Out-Null

$Timestamp = Get-Date -Format "yyyyMMdd_HHmmss"
$SafeBroker = $Broker -replace '[^A-Za-z0-9_.-]', '_'
$Base = Join-Path $OutputDir "mqtt_capture_${Timestamp}_${SafeBroker}_${Port}"
$Etl = "$Base.etl"
$Pcap = "$Base.pcapng"

"ETL=$Etl`nPCAPNG=$Pcap`nBROKER=$Broker`nPORT=$Port" |
    Set-Content -Path $CapturePaths -Encoding ASCII

try {
    pktmon stop *> $null
} catch {
    # It is fine if no previous packet monitor session is running.
}
pktmon filter remove | Out-Null
pktmon filter add MQTT_BROKER -i $Broker -p $Port
pktmon start --capture --pkt-size 0 --file-name $Etl

Write-Host "MQTT capture started."
Write-Host "Broker: ${Broker}:$Port"
Write-Host "ETL: $Etl"
Write-Host "Run .\scripts\stop_mqtt_capture.ps1 after triggering the MQTT event."
