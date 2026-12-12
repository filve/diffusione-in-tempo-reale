<#
.SYNOPSIS
Prova la calibrazione dei profili (--profile calibrate) di sd-cli su questo PC e raccoglie i risultati in una cartella.

.DESCRIPTION
Fa tre esecuzioni di sd-cli con lo stesso modello e la stessa richiesta:
  1. auto     --profile auto: la scelta fatta solo dalla dimensione dei file, per confronto
  2. misura   --profile calibrate --recalibrate: prova i profili adatti alla macchina e salva le misure
  3. riuso    --profile calibrate: riusa le misure senza prove; il suo tempo e' quello del profilo scelto
Per ognuna salva il log completo di sd-cli e la memoria della GPU letta da nvidia-smi ogni mezzo secondo.
Alla fine riepilogo.txt mette insieme tempi, picchi di memoria, scelte, le righe della calibrazione e la stima
della calibrazione accanto al tempo del riuso. La cartella si puo' comprimere e mandare.

Le misure vanno in calibration.json dentro la cartella dei risultati, non nella cache dell'utente: la prova non
cambia niente fuori da quella cartella. La memoria della GPU si legge con nvidia-smi, che c'e' con le schede
NVIDIA; senza, il riepilogo la segna come non letta, e tempi e scelte ci sono lo stesso.

Se PowerShell non avvia lo script perche' arriva da internet: Unblock-File .\prova_calibrazione.ps1

.PARAMETER Cli
Il percorso di sd-cli.exe (una build con --profile calibrate).

.PARAMETER Modello
Le opzioni del modello come le daresti a sd-cli, separate da virgole. Un file solo:
  -Modello '-m','D:\modelli\modello_sdxl.safetensors'
Un modello in piu' file:
  -Modello '--diffusion-model','D:\m\flux1-dev-Q4_0.gguf','--vae','D:\m\ae.safetensors','--clip_l','D:\m\clip_l.safetensors','--t5xxl','D:\m\t5xxl_q8.gguf'

.PARAMETER Altro
Altre opzioni per sd-cli, separate da virgole, per esempio '--cfg-scale','1'.

.PARAMETER Cartella
Dove mettere i risultati. Di norma e' una cartella nuova, prova_calibrazione_<data>_<ora>, in quella da cui
lanci lo script.

.EXAMPLE
.\prova_calibrazione.ps1 -Cli .\sd-cli.exe -Modello '-m','D:\modelli\modello_sdxl.safetensors' -Larghezza 1024 -Altezza 1024 -Passi 25
#>
param(
    [Parameter(Mandatory = $true)][string]$Cli,
    [Parameter(Mandatory = $true)][string[]]$Modello,
    [int]$Larghezza = 1024,
    [int]$Altezza = 1024,
    [int]$Passi = 20,
    [string]$Prompt = "a photograph of a lake in the mountains at sunrise",
    [string[]]$Altro = @(),
    [string]$Cartella = ""
)

$ErrorActionPreference = "Stop"
if (-not (Test-Path -LiteralPath $Cli)) { throw "sd-cli non trovato: $Cli" }
if ($Cartella -eq "") { $Cartella = Join-Path (Get-Location) ("prova_calibrazione_" + (Get-Date -Format "yyyyMMdd_HHmmss")) }
New-Item -ItemType Directory -Force -Path $Cartella | Out-Null
$misure = Join-Path $Cartella "calibration.json"
$nvidiaSmi = (Get-Command nvidia-smi -ErrorAction SilentlyContinue).Source

function Picco-Gpu([string]$csv) {
    if (-not (Test-Path -LiteralPath $csv)) { return "non letto" }
    $usata = 0; $totale = 0
    foreach ($riga in Get-Content -LiteralPath $csv | Select-Object -Skip 1) {
        $campi = $riga -split ","
        if ($campi.Count -lt 3) { continue }
        $u = [int](($campi[1] -replace "[^0-9]", ""))
        $t = [int](($campi[2] -replace "[^0-9]", ""))
        if ($u -gt $usata) { $usata = $u }
        if ($t -gt 0) { $totale = $t }
    }
    if ($totale -eq 0) { return "non letto" }
    return "{0} MiB di {1} MiB ({2:N0}%)" -f $usata, $totale, (100.0 * $usata / $totale)
}

function Esegui([string]$nome, [string[]]$opzioni) {
    $log = Join-Path $Cartella "$nome.log"
    $gpu = Join-Path $Cartella "$nome-gpu.csv"
    $immagine = Join-Path $Cartella "$nome.png"
    $argomenti = @($Modello) + @("-p", $Prompt, "-W", "$Larghezza", "-H", "$Altezza", "--steps", "$Passi", "-o", $immagine, "-v") + $opzioni + $Altro
    Write-Host ("== {0}: sd-cli {1}" -f $nome, ($opzioni -join " "))
    $campionatore = $null
    if ($nvidiaSmi) {
        $campionatore = Start-Process -FilePath $nvidiaSmi -NoNewWindow -PassThru -RedirectStandardOutput $gpu `
            -ArgumentList "--query-gpu=timestamp,memory.used,memory.total,utilization.gpu", "--format=csv", "-lms", "500"
    }
    $orologio = [System.Diagnostics.Stopwatch]::StartNew()
    $prima = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    & $Cli @argomenti 2>&1 | ForEach-Object { "$_" } | Out-File -LiteralPath $log -Encoding utf8
    $codice = $LASTEXITCODE
    $ErrorActionPreference = $prima
    $orologio.Stop()
    if ($campionatore) { Stop-Process -Id $campionatore.Id -Force -ErrorAction SilentlyContinue }
    $scelta = Select-String -LiteralPath $log -Pattern "calibration: ([a-z+-]+), the " | Select-Object -First 1
    $profilo = Select-String -LiteralPath $log -Pattern "profile auto -> [a-z-]+" | Select-Object -First 1
    return [pscustomobject]@{
        Nome    = $nome
        Codice  = $codice
        Secondi = [math]::Round($orologio.Elapsed.TotalSeconds, 1)
        Gpu     = Picco-Gpu $gpu
        Scelta  = if ($scelta) { $scelta.Matches[0].Groups[1].Value } elseif ($profilo) { $profilo.Matches[0].Value } else { "" }
        Log     = $log
    }
}

$sistema = Get-CimInstance Win32_OperatingSystem
$risultati = @()
$risultati += Esegui "auto" @("--profile", "auto")
$risultati += Esegui "misura" @("--profile", "calibrate", "--recalibrate", "--calibration-file", $misure)
$risultati += Esegui "riuso" @("--profile", "calibrate", "--calibration-file", $misure)
$misura = $risultati | Where-Object { $_.Nome -eq "misura" }
$riuso = $risultati | Where-Object { $_.Nome -eq "riuso" }

# Select-String non distingue maiuscole e minuscole se non glielo si chiede, e con -v prenderebbe anche le righe dei
# piani di caricamento ("[V]   Vulkan1: ...", "[V]   load_unet: ...").
$righeCalibrazione = 'calibration: |^\[[IWE]\]   [a-z+-]+ +([0-9]|stopped|failed)'

$riepilogo = Join-Path $Cartella "riepilogo.txt"
$righe = @()
$righe += "Prova di --profile calibrate, $(Get-Date -Format 'yyyy-MM-dd HH:mm')"
$righe += "sd-cli: $Cli"
$righe += "modello: $($Modello -join ' ')"
$righe += "richiesta: ${Larghezza}x${Altezza}, $Passi passi, altre opzioni: $($Altro -join ' ')"
$righe += "RAM: {0:N1} GiB in tutto, {1:N1} GiB libera all'inizio" -f ($sistema.TotalVisibleMemorySize / 1MB), ($sistema.FreePhysicalMemory / 1MB)
if ($nvidiaSmi) { $righe += "GPU: " + ((& $nvidiaSmi "--query-gpu=name,driver_version,memory.total" "--format=csv,noheader") -join "; ") }
$righe += ""
foreach ($r in $risultati) {
    $righe += "{0,-7} codice {1}, {2} s, picco GPU {3}, scelta: {4}" -f $r.Nome, $r.Codice, $r.Secondi, $r.Gpu, $r.Scelta
}
if ($misura.Scelta -match '^[a-z+-]+$') {
    $prova = Select-String -LiteralPath $misura.Log -CaseSensitive `
        -Pattern ('^\[[IWE]\]   ' + [regex]::Escape($misura.Scelta) + ' +[0-9.]+ s for .* -> about ([0-9]+) s for') |
        Select-Object -First 1
    if ($prova) {
        $righe += "stima della calibrazione per {0}: circa {1} s; il riuso con quel profilo: {2} s" -f $misura.Scelta, $prova.Matches[0].Groups[1].Value, $riuso.Secondi
    }
}
$righe += ""
$righe += "Le righe della calibrazione (misura):"
$righe += (Select-String -LiteralPath $misura.Log -CaseSensitive -Pattern $righeCalibrazione | ForEach-Object { $_.Line })
$righe += ""
$righe += "Il riuso (le misure lette, nessuna prova):"
$righe += (Select-String -LiteralPath $riuso.Log -CaseSensitive -Pattern $righeCalibrazione | ForEach-Object { $_.Line })
$righe | Out-File -LiteralPath $riepilogo -Encoding utf8
$righe | ForEach-Object { Write-Host $_ }
Write-Host ""
Write-Host "Tutto in $Cartella"
