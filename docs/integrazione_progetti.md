# Integrare diffusione-in-tempo-reale nei propri progetti

Guida in italiano per installare, inizializzare e usare questo fork di
[stable-diffusion.cpp](https://github.com/leejet/stable-diffusion.cpp) dentro
altri progetti (app desktop, server, altre applicazioni AI).

Indice:

1. [Cosa aggiunge questo fork](#1-cosa-aggiunge-questo-fork)
2. [Installazione](#2-installazione) (prerequisiti, build, primo utilizzo, build GPU guidata, riepilogo da zero, problemi comuni, pacchetto portabile)
3. [Come collegarlo a un progetto](#3-come-collegarlo-a-un-progetto) (CMake, API C, FFI, processo, HTTP, strumento per assistenti AI)
4. [Retrocompatibilità e risorse](#4-retrocompatibilità-e-risorse)
5. [Sicurezza e test](#5-sicurezza-cosa-sapere-e-cosa-fare)
6. [Autori e licenza](#6-autori-e-licenza)
7. [Cronologia delle modifiche del fork](#7-cronologia-delle-modifiche-del-fork)

## 1. Cosa aggiunge questo fork

Il motore resta quello di stable-diffusion.cpp (C++17 + ggml). Le aggiunte
servono a farlo funzionare su più macchine possibile e a fallire in modo
controllato:

| Funzione | Cosa fa | Default |
|---|---|---|
| Rilevamento device | `sd_get_device_count()` / `sd_get_device_info()` elencano CPU, GPU e acceleratori con tipo e memoria, prima di caricare un modello | sempre disponibile |
| Fallback CPU | se il backend richiesto non esiste o non si inizializza, il contesto passa alla CPU con un avviso invece di fallire | **attivo** |
| Memory guard | sopra una soglia di memoria libera pressione (evict dei pesi, prefetch sospeso) prima che l'allocazione fallisca | **disattivo** |
| Tasselli automatici | decodifica e codifica VAE passano a tasselli più piccoli prima di un'allocazione che la stima dice non starci nella memoria del device, invece di tentarla (su Windows finiva nella memoria condivisa e poteva chiudere il processo); `--vae-tiling` li chiede da subito | **attivo** |
| Stop prima della memoria condivisa | su Windows, con CUDA e Vulkan, quando quello che serve a un passo non sta nella memoria della scheda nemmeno dopo aver tolto tutti i pesi che quel passo non usa, e nemmeno per le vie più leggere (un ramo della guida alla volta, tasselli del VAE più piccoli), il motore si ferma prima di allocare invece di lasciare che il driver metta il resto nella RAM; l'errore `shared_memory` dice quanto manca, chi tiene la memoria e quale misura dovrebbe starci (voce 34). `--shared-memory auto\|stop\|allow` | **attivo** (`auto`: solo dove i driver lo fanno) |
| Guardiano dei passi | prima di partire, una txt2img molto sopra la misura su cui è addestrato il modello (per SDXL oltre 1,5 volte i pixel di 1024x1024) viene composta alla misura nativa, con le stesse proporzioni, e portata a quella chiesta con un secondo passaggio (voci 32 e 33). Durante il campionamento ferma con il codice d'errore `step_guard` una generazione che può finire solo male: una previsione non valida (NaN o infinito), oppure, nelle txt2img, un'immagine che resta senza contrasto per 3 passi di fila dopo il 40% dei passi; avvisa quando un passo è molto più lento degli altri, con il tempo che resta (voce 31). `--step-guard warn` avvisa soltanto, `off` lo spegne; sul server `"step_guard"` nella richiesta, e un job fermato non fa ricaricare il modello né scendere di profilo | **attivo** |
| Profili di risorse | `--profile lite\|balanced\|max\|auto\|calibrate` imposta in un colpo guardiano di memoria, VAE a tasselli, CFG non raggruppato e `--multi-gpu on`; il calcolo resta sulle GPU (l'encoder di testo sulla CPU non fa più parte di `lite`); `auto` sceglie dalla dimensione del modello e dalla memoria libera; `calibrate` prova sulla richiesta i profili adatti alla macchina, tiene il più veloce che resta sotto il limite di memoria e salva le misure per le volte dopo (voce 29) | **disattivo** (come `max`) |
| Più GPU | con più GPU discrete dello stesso backend l'auto-fit sposta l'encoder di testo o il VAE su un'altra GPU, o divide per blocchi un modello che non sta in una sola; `--profile auto` ne somma la memoria. `--multi-gpu auto\|on\|off`. Non rende più veloce una singola immagine (per la produttività: un `sd-server` per GPU, sezione 3.6) | **attivo** (`auto`: la seconda GPU entra solo se serve) |
| Errori classificati e memoria di sistema | dopo un fallimento `sd_get_last_error_code()` dà un codice (memoria esaurita, file del modello, backend, ...) e il motivo; `sd_get_system_memory()` riporta RAM totale, disponibile e del processo | sempre disponibile |
| Server senza modello | `sd-server` parte anche senza `-m`: device e script DGL (anche l'upscale) funzionano, la generazione risponde con un errore chiaro | **attivo** |
| Server che resta in piedi | una richiesta che esaurisce la memoria non ferma `sd-server`: il modello viene ricaricato con un profilo più leggero (`max > balanced > lite > lite-disk > lite-hybrid > lite-cpu`: la CPU entra solo da `lite-hybrid` in poi) e la richiesta ripetuta; un device che si guasta viene sostituito da un'altra GPU prima che la CPU prenda il lavoro; se nemmeno il più leggero basta, risposta `503` con `Retry-After`; dopo una pausa il server risale. `GET /sdcpp/v1/health` (profilo, device, moduli sulla CPU) e `/resources` | **attivo** (`--disable-degradation` lo spegne) |
| Autenticazione server | `--api-key` (Bearer o `X-Api-Key`; più chiavi separate da virgole, o `--api-key-file`); le pagine di altre origini ricevono `403`, `--cors-origins` aggiunge quelle ammesse | chiave **disattiva**; controllo dell'origine **attivo** |
| Pacchetto portabile | backend ggml come librerie dinamiche caricate a runtime: un solo pacchetto, ogni macchina usa ciò che ha | opzionale in build |
| Release automatiche | workflow `release-portable.yml`: zip con GPU (Windows CUDA 12 e Vulkan, Linux Vulkan, macOS Metal) a ogni tag `portable-v*` o avvio manuale | su tag |
| Uso da parte di assistenti AI | sezione 3.6: strumenti (`generate_image`, `engine_status`), preset, ricette per nessuna, una o più GPU e regole di sicurezza per chat e agenti che controllano il browser | documentazione |
| Convivenza con altre applicazioni | guida [convivenza_applicazioni.md](./convivenza_applicazioni.md): risorse condivise con una chat locale o un altro programma, ricette (dispositivi separati, a turni, insieme con un budget), contratto per chi avvia il motore da un altro programma, prova da fare sul proprio PC | documentazione |
| Suite di test | `test/`: smoke di sicurezza, robustezza API, fuzzer del caricamento modelli, pianificatore multi-GPU con GPU simulate | manuale |

Rispetto a upstream cambiano tre comportamenti predefiniti. Il primo è il
fallback CPU (prima un backend non disponibile causava un errore): si
disattiva con `disable_backend_fallback = true` (API) o
`--disable-backend-fallback` (CLI). Il secondo è il guardiano dei passi: una
txt2img molto sopra la misura nativa del modello passa da un secondo
passaggio, e una generazione che può finire solo male si ferma con un errore
invece di consegnare un'immagine rovinata. Si disattiva con l'opzione `step_guard` a
`off` (API, `sd_opt_set_string`), `--step-guard off` (CLI) o
`"step_guard": "off"` nella richiesta al server; con `warn` la generazione
finisce e il guardiano si limita ad avvisare. Il terzo vale solo su Windows, con
CUDA e Vulkan: un passo che non sta nella memoria della scheda ferma la
generazione con un errore, invece di continuare nella RAM. Si disattiva con
l'opzione `shared_memory` ad `allow` (API) o `--shared-memory allow` (CLI e
server). I tasselli automatici intervengono solo dove upstream esaurirebbe la
memoria.

## 2. Installazione

### 2.1 Prerequisiti

- **CMake** >= 3.12 e un compilatore **C++17** (CMake >= 3.15 per usare il
  comando `cmake --install` riportato sotto):
  - macOS: `xcode-select --install` (Apple clang) e `brew install cmake`
  - Linux (Debian/Ubuntu): `sudo apt install build-essential cmake git`
  - Windows: Visual Studio 2022 (workload "Sviluppo di applicazioni desktop con C++") oppure MSYS2; CMake incluso o da cmake.org
- **Python 3** solo per gli script di test e di conversione (facoltativo).
- SDK del backend desiderato, se non CPU: CUDA Toolkit per `-DSD_CUDA=ON`,
  Vulkan SDK per `-DSD_VULKAN=ON`, ecc. (dettagli in [build.md](./build.md)).

### 2.2 Clonazione

```shell
git clone https://github.com/Filve/diffusione-in-tempo-reale.git
cd diffusione-in-tempo-reale
git submodule update --init ggml thirdparty/libwebp thirdparty/libwebm
```

Senza i sottomoduli la configurazione CMake fallisce. Il sottomodulo
`examples/server/frontend` serve solo per l'interfaccia web del server ed è
facoltativo. Eseguire i comandi dalla cartella principale del repository; in
Windows usare PowerShell, il Developer PowerShell/Prompt di Visual Studio o
Git Bash, con `git` e `cmake` disponibili nel `PATH`.

### 2.3 Build e installazione passo-passo

I comandi cambiano leggermente in base alla shell e al generatore CMake.
L'opzione `-DCMAKE_BUILD_TYPE=Release` seleziona la configurazione per
generatori a configurazione singola (per esempio Ninja o Make); con Visual
Studio la configurazione si sceglie invece in fase di build con
`--config Release`.

#### Linux e macOS (Ninja o Make)

```shell
# Dalla radice del repository. Senza backend GPU esplicito si compila la CPU.
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
# Aggiungere alla configurazione, se richiesto e se l'SDK è installato:
# -DSD_VULKAN=ON oppure -DSD_CUDA=ON

cmake --build build --parallel

# Verifica
./build/bin/sd-cli --list-devices
```

#### Windows con Visual Studio

Aprire un Developer PowerShell/Prompt di Visual Studio con gli strumenti C++
installati, quindi eseguire dalla radice del repository:

```powershell
cmake -S . -B build -A x64
# Aggiungere alla configurazione, se richiesto e se l'SDK è installato:
# -DSD_VULKAN=ON oppure -DSD_CUDA=ON

cmake --build build --config Release --parallel
& ".\build\bin\Release\sd-cli.exe" --list-devices
```

La build Visual Studio è multi-config: se si è compilato `Debug`, l'eseguibile
è invece `.\build\bin\Debug\sd-cli.exe`. Con Ninja su Windows, impostando
`-G Ninja -DCMAKE_BUILD_TYPE=Release` in fase di configurazione, il percorso è
`.\build\bin\sd-cli.exe`. Se il file non viene trovato, verificare la
configurazione selezionata e il percorso stampato da MSBuild, senza spostare
la working directory dentro `build\bin`.

Per installare la libreria e usarla da un altro progetto CMake (facoltativo):

```shell
# Linux/macOS
cmake --install build --prefix "$HOME/.local/sd"
```

```powershell
# Windows; usare un percorso di installazione a cui l'utente può scrivere.
cmake --install build --config Release --prefix "$HOME\sd-install"
```

L'installazione fornisce l'header pubblico `stable-diffusion.h`, le librerie e
i file di configurazione CMake/pkg-config. Non installa gli eseguibili di
esempio: `sd-cli` e `sd-server` restano nella directory di build. Il formato
della libreria dipende dalla piattaforma e dal tipo di build (statica per
default); per usarla da un altro progetto seguire la sezione 3 e mantenere
coerenti architettura, compilatore e configurazione. La directory di
installazione non viene aggiunta automaticamente al `PATH`.

### 2.4 Primo utilizzo: generare un'immagine

Serve un file di pesi (`.safetensors` o `.gguf`), **non incluso** nel
progetto: si scarica da fonti affidabili (es. Hugging Face) scegliendo un
modello adatto alla macchina (vedi [sd.md](./sd.md), [flux.md](./flux.md) e
gli altri documenti per famiglia di modello; per macchine piccole preferire
versioni quantizzate `.gguf`, vedi
[quantization_and_gguf.md](./quantization_and_gguf.md)).

```shell
# generazione base
./build/bin/sd-cli -m modello.safetensors -p "un gatto astronauta" -o gatto.png

# macchina con poca memoria: guardiano + pesi in RAM + budget VRAM prudente
./build/bin/sd-cli -m modello.safetensors -p "un gatto astronauta" -o gatto.png \
    --memory-guard 90 --offload-to-cpu --max-vram -1

# da immagine esistente (img2img)
./build/bin/sd-cli -m modello.safetensors -p "in stile acquerello" \
    -i foto.png --strength 0.6 -o acquerello.png
```

Con Visual Studio su Windows, eseguire dalla radice del repository usando
PowerShell e il percorso della configurazione compilata:

```powershell
& ".\build\bin\Release\sd-cli.exe" -m ".\modello.safetensors" `
    -p "un gatto astronauta" -o ".\gatto.png"
```

Se si è usato Ninja, rimuovere `Release` dal percorso:
`.\build\bin\sd-cli.exe`. I percorsi relativi ai modelli e ai file di output
sono risolti rispetto alla working directory corrente.

Opzioni utili: `--steps`, `--cfg-scale`, `-W`/`-H` (dimensioni), `--seed`,
`-v` (log dettagliati). Elenco completo: `sd-cli --help`.

### 2.5 Primo utilizzo: il server HTTP

```shell
./build/bin/sd-server -m modello.safetensors --api-key mia-chiave
```

Con Visual Studio su Windows, da PowerShell:

```powershell
& ".\build\bin\Release\sd-server.exe" -m ".\modello.safetensors" `
    --api-key "mia-chiave"
```

Con Ninja usare `.\build\bin\sd-server.exe`. Per richieste HTTP da PowerShell
usare `curl.exe` (non l'alias `curl` presente in alcune versioni di
PowerShell), oppure `Invoke-RestMethod`.

Da un client qualsiasi:

```shell
curl -s http://127.0.0.1:1234/sdcpp/v1/capabilities -H "X-API-Key: mia-chiave"

curl -s -X POST http://127.0.0.1:1234/sdcpp/v1/img_gen \
     -H "Content-Type: application/json" -H "X-API-Key: mia-chiave" \
     -d '{"prompt": "un gatto astronauta", "width": 512, "height": 512}'
```

Da una seconda finestra PowerShell su Windows, sostituire `curl` con
`curl.exe`, per esempio:

```powershell
curl.exe -s "http://127.0.0.1:1234/sdcpp/v1/capabilities" `
    -H "X-API-Key: mia-chiave"
```

Sono disponibili anche endpoint compatibili OpenAI (`/v1/images/generations`)
e AUTOMATIC1111 (`/sdapi/v1/txt2img`). Dettagli di sicurezza in sezione 5.

### 2.6 Windows: preparare un motore CPU + GPU per un'applicazione

Una build Windows produce eseguibili e librerie Windows, non librerie macOS
(`Darwin`) o Linux. Il nome `win32` usato da Node/Electron indica Windows,
anche se l'eseguibile è a 64 bit; non descrive il backend GPU. Vulkan, CUDA e
Metal sono backend differenti: non si attivano soltanto copiando file in una
cartella chiamata `vulkan` o `darwin`.

Per scegliere la build con un menu interattivo: `scripts/build-engine.ps1`
su Windows, `scripts/build-engine.sh` su macOS/Linux. Ogni sistema compila
solo i propri binari; per gli altri sistemi gli script rimandano alla build
su quella macchina o al workflow `release-portable.yml` (tag `portable-v*`).

Per una build Windows con CPU e GPU:

1. Installare Visual Studio Build Tools con C++ e Windows SDK, CMake e Ninja.
2. Installare gli SDK dei backend desiderati. **Questa installazione è sempre
   manuale e una tantum**: né gli script di build né le applicazioni ospiti
   scaricano SDK automaticamente (per sicurezza e trasparenza; se mancano, lo
   script si ferma con un messaggio chiaro e non tocca nulla). Da un
   PowerShell **come amministratore**:

   ```powershell
   winget install LunarG.VulkanSDK     # backend Vulkan (NVIDIA/AMD/Intel)
   winget install -e --id KhronosGroup.VulkanSDK
   winget install Nvidia.CUDA          # backend CUDA (solo NVIDIA)
   winget install -e --id Nvidia.CUDA
   ```

   In alternativa, gli installer grafici: [Vulkan SDK](https://vulkan.lunarg.com/sdk/home)
   e [CUDA Toolkit](https://developer.nvidia.com/cuda-downloads).
   `nvidia-smi` da solo non basta: è un'utilità del driver, non il compilatore
   CUDA (`nvcc`). **Dopo l'installazione aprire un terminale nuovo**: le
   variabili d'ambiente (`VULKAN_SDK`, il `PATH` di `nvcc`) esistono solo
   nelle finestre aperte dopo.

   Avvertenza CUDA: `nvcc` supporta solo le versioni MSVC testate da NVIDIA;
   con un Visual Studio molto recente la configurazione CUDA può fallire
   finché NVIDIA non pubblica un Toolkit compatibile. Vulkan non ha questo
   vincolo ed è la scelta più sicura per iniziare; copre anche le GPU AMD e
   Intel con driver Vulkan.
3. Verificare/aggiornare i driver della GPU. Un SDK serve alla compilazione;
   il driver serve all'esecuzione. Su un altro computer senza SDK il motore
   compilato funziona: all'utente finale serve solo il driver.
4. Chiudere l'applicazione ospite e ogni `sd-cli`/`sd-server` in esecuzione
   prima di compilare e soprattutto prima di sostituire il motore.
5. Dalla radice del repository, nel Developer PowerShell x64, eseguire:

```powershell
# CPU con varianti x86 e backend Vulkan dinamico
.\scripts\build-windows-gpu.ps1 -Backend Vulkan -Destination "$HOME\sd-install\bin"

# In alternativa, per NVIDIA con CUDA Toolkit:
# .\scripts\build-windows-gpu.ps1 -Backend CUDA -BuildDirectory build-windows-cuda -Destination "$HOME\sd-install\bin"

# Per includere entrambi i backend, servono entrambi gli SDK:
# .\scripts\build-windows-gpu.ps1 -Backend "CUDA,Vulkan" -BuildDirectory build-windows-multi -Destination "$HOME\sd-install\bin"
```

Lo script configura una build Ninja Release separata con backend dinamici e
varianti CPU, compila con parallelismo limitato, verifica `--list-devices` e
copia l'intera directory dei binari solo se rileva un acceleratore. Verifica
anche la copia temporanea e conserva la vecchia installazione in una cartella
di backup, evitando di mescolare DLL di revisioni diverse. Senza `Destination`
compila e verifica soltanto. Non scarica gli SDK, non modifica le protezioni
di Windows e non include pesi di modelli.

La verifica deve mostrare almeno un device di tipo `gpu`, `igpu` o `accel`,
non soltanto `CPU`. Ripetere `--list-devices` nella cartella effettivamente
usata dall'applicazione; un'etichetta di log come "GPU" non prova che quel
backend venga eseguito. Per forzare un device, usare il nome restituito
dall'inventario con `--backend`; aggiungere `--disable-backend-fallback` se
si preferisce un errore esplicito al ripiego sulla CPU.

CPU, RAM, GPU/VRAM e disco hanno ruoli diversi. Il disco conserva i pesi;
`--params-backend cpu` li colloca in RAM e `--backend` sceglie dove calcolare.
L'auto-fit può scegliere collocazioni diverse per modulo; forzare un
`--params-backend` disattiva l'auto-fit. Non è garantito che tutte le unità
lavorino contemporaneamente o al 90%: trasferimenti, modello e memoria
disponibile determinano il piano di esecuzione. Prima provare una risoluzione
contenuta e verificare nei log i backend effettivamente scelti.

### 2.7 Riepilogo: da zero al primo disegno (Windows)

Checklist completa per chi parte da un computer vuoto. Ogni passo rimanda
alla sezione con i dettagli.

1. **Strumenti di build** (manuale, una tantum): Visual Studio Build Tools
   con C++, CMake, Ninja, Git (sezione 2.1).
2. **SDK GPU** (manuale, una tantum, facoltativo ma consigliato): Vulkan SDK
   e/o CUDA Toolkit con i comandi `winget` della sezione 2.6; poi aprire un
   terminale nuovo. Senza SDK si compila comunque il motore solo-CPU.
3. **Codice**: clonare il repository e i sottomoduli (sezione 2.2).
4. **Build**: `.\scripts\build-engine.ps1` e scegliere la voce dal menu
   (sezione 2.6). Con `-Destinazione` il motore verificato viene installato
   con backup di quello precedente.
5. **Verifica**: l'output di `--list-devices` deve elencare la GPU attesa
   (`gpu`/`igpu`/`accel`), non soltanto `CPU`. Lo script GPU si rifiuta di
   installare un motore che non supera questa verifica.
6. **Modelli**: scaricare un file `.safetensors`/`.gguf` da una fonte
   affidabile (sezione 2.4); i pesi non sono mai inclusi.
7. **Primo disegno**: sezione 2.4 (CLI) o 2.5 (server HTTP). Partire con una
   risoluzione contenuta e verificare nei log i backend scelti.

Che cosa è automatico e che cosa no:

| Operazione | Chi la fa |
|---|---|
| Installazione di Build Tools, CMake, Ninja, SDK GPU, driver | **l'utente, a mano** (una tantum) |
| Download di SDK o modifiche alle protezioni di Windows | nessuno: gli script non lo fanno mai |
| Scelta dei backend in build, verifica dispositivi, backup e sostituzione del motore | gli script, dopo conferma |
| Collocazione dei pesi tra GPU/RAM/disco a runtime | il motore (auto-fit), salvo scelte esplicite |
| Riduzione della residenza pesi sotto pressione di memoria | il motore (`--memory-guard`) |
| Pesi lasciati su disco quando la RAM libera non copre il modello | l'applicazione ospite che integra questa logica (es. auto-calibrazione in Aletheia), mai contro una scelta esplicita |

### 2.8 Problemi comuni e come leggerli

| Sintomo | Causa tipica | Che cosa fare |
|---|---|---|
| Su Windows `sd-cli`/`sd-server` si chiude subito **senza scrivere nulla** (`--list-devices` non stampa niente), oppure l'applicazione che lo avvia riporta il codice `3221225781` | manca il Visual C++ Redistributable 2015-2022 (x64) oppure è più vecchio della **14.44** con cui sono compilati i programmi: Windows non carica le DLL e termina il processo prima che scriva qualcosa. Di norma non lascia nessun evento «Application Error» | in PowerShell `$LASTEXITCODE` dà `-1073741515` (`0xC0000135`, vedi i codici qui sotto). Controllare la versione con `(Get-Item C:\Windows\System32\msvcp140.dll).VersionInfo.FileVersion` (serve 14.44 o più), installare l'ultima da <https://aka.ms/vc14/vc_redist.x64.exe> e riprovare. Verificare anche che tutti i file dello zip stiano nella stessa cartella di `sd-cli` (per CUDA anche le DLL `cudart`/`cublas`) |
| `--list-devices` mostra solo `CPU` | build senza backend GPU, SDK assente in build, driver mancante, o DLL dei backend non accanto all'eseguibile | leggere il log (stderr): una riga `[W] CUDA backend: ggml-cuda.dll found in ... was not usable: <motivo>` dice perché il modulo GPU presente non si è caricato (su Windows elenca anche le DLL mancanti, per esempio `cublas64_12.dll`); `[I] no GPU backend module ... found in: <cartelle>` significa che nessun modulo GPU è accanto all'eseguibile (pacchetto o build senza GPU). Poi: driver aggiornato, pacchetto giusto (`cuda12` per NVIDIA), cartella davvero usata dall'applicazione |
| `auto-fit: no GPU devices` nei log | come sopra: il motore non vede acceleratori | stessa verifica; un'etichetta "GPU" nei log dell'applicazione non prova nulla |
| HTTP **502** da un proxy durante una generazione lunga | il proxy ha un timeout (es. la `fetch` di Node abbandona dopo ~5 minuti senza risposta) mentre il motore sta ancora calcolando | non reinviare alla cieca; usare API a job asincroni con polling; controllare i log del servizio |
| Il motore si chiude durante il caricamento pesi con `read tensor data failed` | pressione di memoria estrema durante letture grandi, oppure file del modello incompleto | liberare RAM o usare `--params-backend disk`; verificare l'integrità del file (dimensione attesa vs reale). Prima di arrendersi il motore riapre il file e ripete la lettura una volta: se compare anche solo `read from '...' failed; reopening the file and trying again` il problema è stato assorbito, se subito dopo c'è `read tensor data failed` no |
| `open '...' failed (attempt N/5): errno=..., doserrno=...` | il sistema ha rifiutato l'apertura del file del modello (su Windows: blocco temporaneo di un antivirus o di un altro programma, risorse di sistema scarse) | il motore riprova da solo fino a 5 volte; se tutti i tentativi falliscono, inviare le righe `errno`/`doserrno`: indicano la causa reale |
| Windows impedisce l'avvio dell'eseguibile (EACCES/EPERM) | policy di sicurezza, es. Smart App Control, o binario bloccato | controllare Sicurezza di Windows e i registri CodeIntegrity; usare binari attendibili; **non** disattivare le protezioni |
| Generazione lentissima (minuti per passo) | esecuzione sulla CPU, risoluzione alta, o modello troppo grande per la memoria | verificare i device; ridurre risoluzione/passi; modello quantizzato; build GPU |
| Avviso "memory guard: pressure" nei log | la memoria del device (su CPU: la RAM di sistema) ha superato la soglia `--memory-guard` | è un avviso con riduzione automatica della residenza: evitare nuove richieste finché non segnala il recupero |

Codici con cui Windows chiude un programma che non riesce ad avviarsi.
PowerShell li mostra con il segno, molte applicazioni senza: è lo stesso
numero.

| Codice | Esadecimale | Significato | Che cosa fare |
|---|---|---|---|
| `-1073741515` / `3221225781` | `0xC0000135` | DLL non trovata | installare o aggiornare il Visual C++ Redistributable (14.44 o più); tenere tutti i file dello zip nella stessa cartella |
| `-1073741511` / `3221225785` | `0xC0000139` | una DLL non ha una funzione richiesta | file di versioni diverse nella stessa cartella oppure runtime Visual C++ troppo vecchio: ricopiare tutti i file dallo stesso zip e aggiornare il redistributable |
| `-1073741701` / `3221225595` | `0xC000007B` | immagine non valida (file a 32 e a 64 bit mischiati) | usare soltanto i file x64 dello stesso zip |
| `-1073741819` / `3221225477` | `0xC0000005` | violazione di accesso: il programma è andato in crash | leggere l'evento «Application Error» più recente (indica il modulo in errore); aggiornare driver video e Visual C++; provare il pacchetto Vulkan o solo CPU |
| `-1073740760` / `3221226536` | `0xC0000428` | Windows ha rifiutato un file perché la firma non è accettata | policy di sicurezza (es. Smart App Control): controllare i registri CodeIntegrity; **non** disattivare le protezioni |

### 2.9 Pacchetto portabile (consigliato per la distribuzione)
```shell
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
      -DSD_BUILD_SHARED_GGML_LIB=ON -DBUILD_SHARED_LIBS=ON -DGGML_BACKEND_DL=ON
# Per una distribuzione x86 che includa varianti CPU selezionabili a runtime:
# aggiungere -DGGML_CPU_ALL_VARIANTS=ON -DGGML_NATIVE=OFF.
cmake --build build --config Release --parallel
```

Su Windows il pacchetto richiede una build a configurazione singola per
produrre i file nel percorso atteso dallo script. Da un Developer
PowerShell/Prompt con Ninja installato, usare una directory di build nuova:

```powershell
cmake -S . -B build-portable -G Ninja -DCMAKE_BUILD_TYPE=Release `
    -DSD_BUILD_SHARED_GGML_LIB=ON -DBUILD_SHARED_LIBS=ON -DGGML_BACKEND_DL=ON
cmake --build build-portable --parallel
```

Distribuire insieme all'eseguibile i moduli backend dinamici ggml generati
(per esempio `.dll`, `.so` o `.dylib`, a seconda della piattaforma): i backend
non utilizzabili sulla macchina vengono semplicemente ignorati. L'opzione
`SD_BUILD_SHARED_GGML_LIB=ON` è necessaria: senza di essa il CMake del
progetto forza ggml statico.

Per creare lo zip distribuibile (binari + moduli backend + licenze +
LEGGIMI) da una build portabile:

```shell
./scripts/package_portable.sh build    # Linux/macOS/Git Bash; risultato in dist/
```

Lo script di packaging è Bash; su Windows avviarlo da Git Bash o da WSL dalla
radice del repository, passando la directory di build usata sopra:

```bash
./scripts/package_portable.sh build-portable
```

Il workflow usa Ninja proprio per mantenere gli eseguibili in `build/bin`;
con il generatore Visual Studio finiscono invece in `build/bin/Release` e lo
script non li trova. Il pacchetto è rilocabile all'interno della stessa
piattaforma e architettura: si scompatta e si usa, senza installazione.
Il workflow GitHub Actions `release-portable.yml` produce automaticamente gli
zip (con varianti CPU SSE/AVX/AVX2/AVX-512 su x86 per le macchine più vecchie)
a ogni tag `portable-v*` o avvio manuale. I pacchetti di release non sono un
singolo binario multipiattaforma: scegliere quello corrispondente al sistema
operativo e all'architettura del computer di destinazione.

#### Pacchetti con GPU già pronti

| Pacchetto | Backend GPU | Quando sceglierlo |
|---|---|---|
| `windows-x86_64-cuda12` | CUDA 12 | Windows con scheda **NVIDIA**: è il più veloce su NVIDIA. Le DLL di CUDA (`cudart`, `cublas`, `cublasLt`) sono già nello zip: serve solo un driver NVIDIA aggiornato |
| `windows-x86_64` | Vulkan | Windows con GPU AMD, Intel o NVIDIA; Vulkan arriva con il driver grafico. Senza driver Vulkan il programma usa la CPU |
| `linux-x86_64` | Vulkan | Linux con driver grafico che fornisce `libvulkan.so.1` |
| `darwin-arm64` | Metal | Mac con Apple Silicon |

Ogni pacchetto contiene anche il backend CPU: se il modulo GPU non si carica
(driver assente o troppo vecchio) il programma parte comunque sulla CPU, e il
log spiega perché il modulo GPU è stato scartato. Non servono SDK o compilatori
sulla macchina di destinazione.

**Requisito su Windows: Microsoft Visual C++ Redistributable 2015-2022 (x64),
versione 14.44 o successiva.** I programmi dei pacchetti sono compilati con
MSVC 14.44 e Microsoft richiede un redistributable uguale o più recente degli
strumenti di build usati ([dettagli](https://learn.microsoft.com/cpp/windows/latest-supported-vc-redist)).
Se manca o è più vecchio, Windows non riesce a caricare le DLL del motore e lo
chiude subito, **senza scrivere nulla**: `sd-cli --list-devices` non stampa
niente e un'applicazione che avvia il motore riceve il codice di uscita
`3221225781` (`0xC0000135`, mostrato da PowerShell come `-1073741515`). Per
controllare la versione installata:

```powershell
(Get-Item C:\Windows\System32\msvcp140.dll).VersionInfo.FileVersion   # deve essere 14.44 o più
```

L'ultima versione si scarica da <https://aka.ms/vc14/vc_redist.x64.exe>. Dopo
l'installazione riavviare l'applicazione che usa il motore: alcune ricordano
l'esito del primo controllo. Se si ricompila il motore con un Visual Studio più
recente, vale la versione di quel compilatore. Sintomi e altri codici di
uscita: sezione 2.8.

Per ottenerli senza tag: scheda **Actions** del repository, workflow
"Release portable package", **Run workflow**, scegliendo il ramo. Gli ingressi
sono `targets` (`all` oppure l'elenco dei nomi sopra, separati da virgola) e
`cuda_architectures` (predefinito: tutte le generazioni NVIDIA da Pascal a
Blackwell; per una scheda sola, per esempio `86` per le GeForce RTX serie 30,
la compilazione CUDA è molto più breve). Gli zip compaiono tra gli artefatti
dell'esecuzione (`portable-<nome>`) e, con un tag, nella release. Lo script di
packaging rifiuta di creare lo zip se il modulo GPU (o le DLL di CUDA) mancano,
così un pacchetto "con GPU" non può in silenzio funzionare solo sulla CPU.

Verifica dopo lo scompattamento: `sd-cli --list-devices` deve elencare, oltre
alla CPU, una riga di tipo `gpu` (o `igpu`).

#### Release `master-*`: zip Windows con CUDA e Vulkan insieme

Oltre ai pacchetti portabili, ogni release `master-<n>-<commit>` (workflow
`build.yml`) allega gli zip Windows `sd-master-<commit>-bin-win-cuda12-x64.zip`,
`...-bin-win-vulkan-x64.zip`, `...-bin-win-cpu-x64.zip` e
`cudart-sd-bin-win-cu12-x64.zip` (le DLL di CUDA). Per usare insieme la scheda
NVIDIA (CUDA) e le altre GPU del computer (Vulkan: AMD, anche la grafica
integrata, e Intel) c'è anche `sd-master-<commit>-bin-win-cuda12-vulkan-x64.zip`:
una cartella sola con i file dello zip CUDA, le DLL di CUDA, `ggml-vulkan.dll`,
un `LEGGIMI.txt` e `prova_calibrazione.ps1`, lo script che confronta
`--profile auto` e `--profile calibrate` sullo stesso modello (voce 29). Si
scompatta e si usa, senza altri passaggi.

Non basta scompattare lo zip Vulkan sopra quello CUDA: quasi tutti i file hanno
lo stesso nome, ma `stable-diffusion.dll` è compilata in modo diverso (solo
quella dello zip CUDA contiene il codice per CUDA), e ne uscirebbe una build
mista. Lo zip unico lo assembla `scripts/package_windows_cuda_vulkan.sh`, un
passo del job `release`: dallo zip Vulkan prende solo `ggml-vulkan.dll`, e si
ferma se manca un file, se i due zip non sono dello stesso commit, se due zip
hanno un file con lo stesso nome o se il numero dei file non torna. Avvisa se
`ggml-base.dll` o `ggml.dll` hanno una dimensione diversa nei due zip, segno di
due build di ggml diverse. `test/package_windows_cuda_vulkan_test.sh` prova lo
script con zip finti, senza GPU né modelli. Come leggere l'elenco dei
dispositivi con i due backend (la stessa scheda come `CUDA0` e `Vulkan0`, la
GPU integrata): [convivenza_applicazioni.md](convivenza_applicazioni.md); cosa
dice il log se si fissa `--backend vulkan0` sulla scheda NVIDIA, i tempi e cosa
fare: [cuda_e_vulkan_stessa_scheda.md](cuda_e_vulkan_stessa_scheda.md).

## 3. Come collegarlo a un progetto

### 3.1 Libreria C/C++ con CMake

Questo esempio usa la libreria installata al punto 2.3. Sostituire il prefisso
con il percorso effettivamente scelto sulla propria macchina.

```cmake
cmake_minimum_required(VERSION 3.14)
project(mia_app C CXX)

find_package(stable-diffusion REQUIRED)
add_executable(mia_app main.c)
target_link_libraries(mia_app PRIVATE stable-diffusion)
set_target_properties(mia_app PROPERTIES LINKER_LANGUAGE CXX)
```

Configurare passando `CMAKE_PREFIX_PATH` alla directory di installazione:
`-DCMAKE_PREFIX_PATH=/percorso/di/installazione` su Linux/macOS oppure, in
PowerShell, `-DCMAKE_PREFIX_PATH="$HOME\sd-install"` se si è usato il prefisso
Windows dell'esempio. La libreria installata deve essere stata compilata per
la stessa piattaforma, architettura e configurazione ABI dell'applicazione.
Dopo aver aggiornato il fork, ricompilare l'applicazione contro l'header e la
libreria corrispondenti; non mescolare header di una revisione con librerie
precompilate di un'altra.

### 3.2 Sequenza di inizializzazione consigliata

L'API usa opzioni opache: si crea un oggetto di opzioni, si impostano le chiavi
per nome con `sd_opt_set_*` e lo si passa alla funzione che lo usa. Il ciclo di
vita completo, nell'ordine tecnico corretto:

1. **Logging** (prima di tutto):
   `sd_set_log_callback(cb, user_data, usa_thread_di_output)` — senza
   callback la libreria non stampa nulla; ogni messaggio arriva con livello
   (`SD_LOG_DEBUG/INFO/WARN/ERROR`), testo e il puntatore `user_data`. Con
   `true` i messaggi arrivano in ordine da un thread della libreria; con
   `false` arrivano nel thread che li scrive, anche in parallelo fra loro.
2. **Rilevamento hardware** (facoltativo ma consigliato):
   `sd_get_device_count()` + `sd_get_device_info(i, &info)` — non caricano
   nulla, si possono chiamare subito e da più thread. Alla prima chiamata
   vengono scoperti i moduli backend dinamici ggml accanto all'eseguibile.
3. **Opzioni del contesto**: `sd_ctx_opt_t* cp = sd_ctx_opt_create()`, poi solo
   le chiavi necessarie (tabella sotto), per esempio
   `sd_opt_set_string(cp, "model_path", percorso)`. Ogni `sd_opt_set_*`
   restituisce `SD_STATUS_OK` oppure un errore subito: una chiave sconosciuta o
   un valore del tipo sbagliato non vengono ignorati in silenzio, e
   `sd_get_last_error()` dice perché. Le stringhe vengono copiate.
4. **Creazione del contesto**: `sd_ctx_create(cp, &ctx)` — copia e controlla le
   opzioni (`cp` si può liberare subito con `sd_opt_free()`), ma non legge
   ancora il modello: i pesi si caricano alla prima generazione, che per
   questo dura di più (secondi–minuti), e restano nel contesto per le
   successive. Restituisce `SD_STATUS_OK` o un codice d'errore (motivo con
   `sd_get_last_error_code()` e nei log). `sd_ctx_supports_image_generation(ctx)`
   legge solo i metadati del file: serve per sapere subito se il modello è
   riconosciuto.
5. **Avanzamento** (facoltativo):
   `sd_ctx_set_progress_callback(ctx, cb, data, &opzioni)` riceve a ogni passo
   una struttura `sd_generation_progress_t` con fase, passo e totale — è ciò
   che serve per una progress bar. Lo stesso callback porta le anteprime
   (`opzioni.preview`) e, nel campo `stage_data`, i dati del campionamento o
   dei byte caricati; `opzioni.console_progress` tiene anche le barre sulla
   console. Si registra a contesto fermo; un callback `NULL` lo toglie.
6. **Opzioni di generazione**: `sd_img_gen_opt_t* gp = sd_img_gen_opt_create()`;
   poi `prompt`, `width`, `height`, `seed`, `sample.steps`... Le chiavi non
   impostate restano ai default della libreria; un `seed` non impostato è
   casuale.
7. **Generazione**: `sd_generate_image(ctx, gp, &result)` con
   `sd_result_t* result = NULL` — bloccante; chiamarla da un worker thread se
   l'app ha una UI. `result_out` è obbligatorio e in caso di fallimento la
   libreria lo azzera.
8. **Annullamento** (facoltativo, da un altro thread):
   `sd_cancel_generation(ctx, SD_CANCEL_ALL)` interrompe appena possibile;
   `SD_CANCEL_NEW_LATENTS` finisce l'immagine in corso e salta le successive.
9. **Lettura del risultato**: `sd_result_get_image_count(result)` immagini;
   `sd_result_get_image(result, i)` restituisce un `sd_tensor_t` U8 di forma
   `[C,W,H]` (`sd_tensor_dim(t, 0)` = canali, 3 = RGB; `1` = larghezza;
   `2` = altezza) e `sd_tensor_data(t)` il buffer di
   `larghezza*altezza*canali` byte, righe contigue senza padding, ordine RGB;
   `sd_result_get_generation_info(result, i)` il JSON `sdcpp.generation/v1`
   con i parametri per riprodurre l'immagine (vedi
   [generation_metadata.md](generation_metadata.md)). Copiarli o convertirli
   subito.
10. **Rilascio**: `sd_result_free(result)`, `sd_opt_free(gp)` e poi
    `sd_ctx_free(ctx)` — sempre le funzioni della libreria, mai `free()` del
    chiamante (su Windows CRT diversi causerebbero corruzione). Il risultato
    possiede pixel e JSON, resta valido anche dopo `sd_ctx_free()`, e queste
    funzioni accettano `NULL`.

Chiavi principali del contesto (tutte le altre possono restare ai default):

| Chiave | Tipo | Significato | Default |
|---|---|---|---|
| `model_path` | stringa | checkpoint completo (`.safetensors`/`.gguf`/`.ckpt`) | obbligatorio* |
| `diffusion_model_path` | stringa | in alternativa: solo modello di diffusione (componenti separati) | — |
| `n_threads` | intero | thread CPU | core fisici |
| `backend` | stringa | assegnazione backend, es. `"cpu"`, `"vulkan0"`, `"diffusion=cuda0,te=cpu"`; vuoto = migliore disponibile | auto |
| `params_backend` | stringa | dove risiedono i pesi: `"cpu"` (RAM), `"disk"`, per modulo | auto-fit |
| `max_vram` | stringa | budget per device in GiB, es. `"6"` o `"cuda0=6,vulkan0=4"` | memoria libera |
| `memory_guard` | intero | soglia % del guardiano di memoria (0–100): memoria del device, su CPU la RAM di sistema; `0` = spento | `0` |
| `disable_backend_fallback` | booleano | `true` = fallire invece di ripiegare sulla CPU | `false` |
| `multi_gpu` | stringa | `auto`, `on` o `off`: quanto l'auto-fit usa le altre GPU | `auto` |
| `layer_split_fill` | stringa | `auto`, `proportional` o `fill-first`: come lo split a livelli riempie i device | `auto` |
| `enable_mmap` | booleano | mappa i pesi dal file invece di copiarli in RAM | `false` |
| `wtype` | stringa | forza il tipo dei pesi (quantizzazione a caricamento), es. `"q8_0"` | tipo del file |

*uno tra `model_path` e `diffusion_model_path` è obbligatorio.

Esempio compilato e collaudato con il percorso `find_package` qui sopra:

```c
#include <stdio.h>
#include "stable-diffusion.h"

static void print_error(const char* what) {
    char reason[512];
    enum sd_error_code_t code = sd_get_last_error_code(reason, sizeof(reason));
    fprintf(stderr, "%s: %s: %s\n", what, sd_error_code_name(code), reason);
}

int main(int argc, char** argv) {
    if (argc < 2) {
        fprintf(stderr, "uso: %s modello.safetensors\n", argv[0]);
        return 2;
    }

    // 1. Rilevamento hardware (nessun modello caricato)
    for (size_t i = 0; i < sd_get_device_count(); i++) {
        sd_device_info_t d;
        if (sd_get_device_info(i, &d)) {
            printf("device %zu: %s [%s] %s\n", i, d.name, sd_device_type_name(d.type), d.description);
        }
    }

    // 2. Contesto con memory guard; il ripiego sulla CPU è già attivo
    sd_ctx_opt_t* cp = sd_ctx_opt_create();
    if (sd_opt_set_string(cp, "model_path", argv[1]) != SD_STATUS_OK ||
        sd_opt_set_int(cp, "memory_guard", 90) != SD_STATUS_OK) {
        fprintf(stderr, "opzione rifiutata: %s\n", sd_get_last_error());
        sd_opt_free(cp);
        return 1;
    }
    sd_ctx_t* ctx      = NULL;
    sd_status_t status = sd_ctx_create(cp, &ctx);
    sd_opt_free(cp);  // il contesto ha copiato le opzioni
    if (status != SD_STATUS_OK) {
        print_error("sd_ctx_create");
        return 1;
    }

    // 3. Generazione: i pesi si caricano qui, alla prima immagine
    sd_img_gen_opt_t* gp = sd_img_gen_opt_create();
    sd_opt_set_string(gp, "prompt", "un gatto astronauta");
    sd_opt_set_int(gp, "width", 512);
    sd_opt_set_int(gp, "height", 512);
    sd_opt_set_int(gp, "seed", 42);

    sd_result_t* result = NULL;
    int rc              = 1;
    if (sd_generate_image(ctx, gp, &result) == SD_STATUS_OK && sd_result_get_image_count(result) > 0) {
        const sd_tensor_t* image = sd_result_get_image(result, 0);  // U8 [C,W,H], dati in sd_tensor_data(image)
        printf("%lld x %lld, %lld canali\n",
               (long long)sd_tensor_dim(image, 1),
               (long long)sd_tensor_dim(image, 2),
               (long long)sd_tensor_dim(image, 0));
        rc = 0;
    } else {
        print_error("sd_generate_image");
    }

    sd_result_free(result);  // sempre dalla libreria (evita problemi di CRT su Windows)
    sd_opt_free(gp);
    sd_ctx_free(ctx);
    return rc;
}
```

Regole importanti per chi integra:

- Controllare il valore di ritorno di ogni `sd_opt_set_*`, di `sd_ctx_create()`
  e di `sd_generate_image()`: `SD_STATUS_OK` è l'unico successo.
- **Errori**: dopo un fallimento di `sd_ctx_create()`,
  `sd_ctx_set_model_options*()`, `sd_generate_image()` o `sd_generate_video()`,
  `sd_get_last_error_code(buffer, dimensione)` restituisce il codice
  (`SD_ERROR_OUT_OF_MEMORY`, `SD_ERROR_MODEL_FILE`, `SD_ERROR_BACKEND`,
  `SD_ERROR_INVALID_ARGUMENT`, `SD_ERROR_BUSY`, `SD_ERROR_CANCELLED`,
  `SD_ERROR_UNKNOWN`) e, se il buffer non è nullo, il testo del primo errore
  registrato; `sd_error_code_name()` ne dà il nome. Vale per il thread che ha
  fatto la chiamata, si azzera all'inizio di ogni chiamata e al successo.
  Siccome i pesi si caricano alla prima generazione, un file di modello
  rovinato si scopre di solito lì (`SD_ERROR_MODEL_FILE`). Con
  `SD_ERROR_OUT_OF_MEMORY` ha senso ritentare con meno memoria (profilo più
  leggero, pesi su disco) o più tardi; il contesto resta utilizzabile dopo il
  fallimento. `sd_get_last_error()` dà il testo dell'errore di qualunque
  chiamata dell'API. Le eccezioni C++ non escono mai dall'API.
- **Memoria di sistema**: `sd_get_system_memory(&m)` riporta RAM totale,
  disponibile e occupata dal processo, utile per decidere prima di caricare un
  modello o per un indicatore nell'interfaccia.
- **Threading**: un contesto esegue una generazione alla volta; una seconda
  chiamata mentre la prima è in corso restituisce `SD_STATUS_BUSY`
  (`SD_ERROR_BUSY`). Serializzare gli accessi (come fa `sd-server` con un
  mutex) oppure usare un contesto per thread. `sd_cancel_generation()` è
  pensata per essere chiamata da un altro thread. Le funzioni di enumerazione
  dei device sono state provate da più thread in parallelo. I callback (log,
  progress) arrivano dal thread che sta generando.
- **Un contesto, molte generazioni**: i componenti caricati restano nel
  contesto; chiamare `sd_generate_image()` più volte sullo stesso contesto è il
  modo corretto di servire più richieste (ricrearlo a ogni richiesta ricarica
  il modello). `sd_ctx_set_model_options(ctx, opzioni)` cambia modello su un
  contesto inattivo.
- **Processo e working directory**: con i backend dinamici i moduli ggml
  vengono cercati accanto all'eseguibile, non nella working directory.

### 3.3 Altri linguaggi (TypeScript/Electron, Python, Rust, Go, C#, ...)

L'API è C pura (`include/stable-diffusion.h`), quindi si può usare tramite FFI
o binding. Binding esistenti sono elencati nel [README](../README.md).

Indicazioni tecniche per un binding FFI fatto in casa:

- servono la libreria **dinamica** (`-DSD_BUILD_SHARED_LIBS=ON`) oppure il
  binding N-API/ctypes contro la statica ricompilata PIC;
- opzioni, contesto, risultato e tensori sono opachi: via FFI bastano
  puntatori e funzioni, e le opzioni si impostano per nome con `sd_opt_set_*`,
  quindi una chiave aggiunta in futuro non cambia nessuna disposizione in
  memoria; le poche struct pubbliche rimaste (`sd_device_info_t`,
  `sd_system_memory_t`, `sd_lora_t`, ...) vanno dichiarate nell'ordine dei
  campi dell'header, da rigenerare dopo ogni aggiornamento del fork;
- i callback FFI (log/progress) arrivano da thread nativi: nel runtime del
  linguaggio usare il meccanismo apposito (es. `ThreadSafeFunction` in N-API).

Per un'app Electron/Node la via più robusta resta il **processo separato**
(3.4/3.5): isolamento totale dai crash e nessun binding da mantenere.

### 3.4 Come processo: `sd-cli`

Isola il motore dall'applicazione: un crash del motore non abbatte l'app.

- avviare `sd-cli` con gli argomenti della generazione e leggere l'exit code:
  `0` = successo, valore diverso da zero = errore (dettagli su stderr); il
  modo in cui il sistema operativo segnala un crash non è portabile;
- `-o out_%d.png` scrive i file di output; l'app li legge a fine processo;
- `--list-devices` dà l'inventario hardware in formato tabellare
  (`nome<TAB>tipo<TAB>descrizione<TAB>memoria`), facile da parsare;
- opzioni chiave: `--memory-guard 90`, `--backend`, `--max-vram`,
  `--offload-to-cpu`, `--disable-backend-fallback`;
- per annullare: terminare il processo con il meccanismo previsto dal sistema
  operativo e attendere che termini; le modalità di terminazione non sono
  uniformi tra POSIX e Windows.

### 3.5 Come servizio HTTP: `sd-server`

Offre API compatibili OpenAI, `sdapi` e `sdcpp`. L'autenticazione è
disattivata per default: **leggere la sezione 5 prima di esporlo** e usare
`--api-key` / `--cors-origins`.

Il server **parte anche senza modello** (niente loop né uscita silenziosa):

- senza `-m`/`--diffusion-model` si avvia con un avviso in console; gli
  endpoint dei device e di upscale funzionano, quelli di generazione
  rispondono `503` con `{"code": "model_not_loaded", "error": "No model is loaded"}`
  e `/sdcpp/v1/health` dice `"status": "no_model"` (il catalogo dei modelli è quello
  di leejet: `--model-dir` e le rotte `/sdcpp/v1/model-files`, `/sdcpp/v1/recipes` e
  `/sdcpp/v1/models/{status,load,unload,refresh}`, vedi
  [examples/server/api.md](../examples/server/api.md)); un modello caricato dal
  catalogo è gestito dallo stesso custode del contesto, quindi vale anche per lui il
  recupero dalla memoria esaurita descritto sotto;
- se il modello è indicato ma non è caricabile, il server **non** parte e
  scrive in console il percorso del modello e il motivo del fallimento
  (exit code 1).

Il server **non cade quando la memoria finisce**:

- una richiesta che esaurisce la memoria libera il modello, lo ricarica con il
  profilo più leggero successivo
  (`max > balanced > lite > lite-disk > lite-hybrid > lite-cpu`; i passi che
  darebbero la stessa configurazione vengono saltati) e ripete **la stessa
  richiesta**. Fino a `lite-disk` il calcolo resta tutto sulle GPU (si lavora a
  pezzi più piccoli e i pesi si rileggono da RAM o disco: costa tempo ma non
  cede il lavoro alla CPU); la CPU prende l'encoder di testo da `lite-hybrid` e
  tutto solo a `lite-cpu`, l'ultima risorsa. Da `lite` in poi il VAE decodifica
  a tasselli qualunque cosa chieda la richiesta. Con `--eager-load` il passo
  `lite-disk` non rilegge tutti i pesi all'avvio;
- un **device che si guasta** (errore del driver, GPU reimpostata o rimossa,
  backend che non parte) non è un problema di memoria e non porta alla CPU: il
  server riprova lo stesso device una volta, poi prova uno per uno gli altri
  che il motore elenca (le schede grafiche prima degli acceleratori e delle GPU
  integrate; la scheda col backend del produttore prima della stessa scheda
  vista da Vulkan; a parità, quella con più memoria libera) e solo alla fine
  passa alla CPU (`lite-cpu`). Finché resta una GPU da provare dice anche al
  motore di non ripiegare da solo sulla CPU (`disable_backend_fallback`), cosa
  che nasconderebbe il guasto dietro una generazione lenta. Un guasto sulla CPU
  fa fallire la richiesta. Un `--backend` scritto a mano con moduli assegnati
  (`=`) o più device (`&`, `,`) non viene riscritto: una nuova prova e poi la
  CPU, come prima. Vale anche all'avvio: se il primo device non parte, il
  server parte sul successivo e il log dice quale;
- se nemmeno il profilo più leggero basta, la risposta è `503` con
  l'intestazione `Retry-After` e un corpo
  `{"error": "...", "code": "out_of_memory", "retry_after_seconds": 30}`; il
  server resta attivo e serve le richieste più piccole. Nei job asincroni lo
  stesso `code` compare in `error.code`. Una richiesta non valida è `400`
  (`invalid_argument`); un file del modello illeggibile o un device guasto sono
  `500` (`model_file`, `backend`);
- dopo `--degradation-cooldown` secondi (predefinito 300) il server risale di un
  passo, all'inizio della richiesta successiva, che paga il ricaricamento del
  modello: un profilo in su, oppure il ritorno al device di partenza se sta
  girando su un altro; una risalita che non funziona viene annullata e l'attesa
  raddoppia (fino a un'ora). Dalla CPU, dopo un guasto di device, la risalita
  torna direttamente al profilo che c'era quando il device si è guastato e offre
  di nuovo tutti i device, così si trova il migliore che funziona anche se quello
  preferito no. `--degradation-cooldown 0` lo lascia dov'è fino al riavvio;
  `--disable-degradation` spegne tutto (anche il divieto di ripiegare da soli
  sulla CPU: il motore si comporta come prima) e la richiesta fallisce subito;
- se il modello non si riesce a ricaricare, le richieste ricevono `503`
  (`unavailable`) e il server riprova a partire dalla richiesta successiva, non
  più spesso di ogni 15 secondi;
- se il modello non ci sta nemmeno all'avvio, il server parte con il primo
  profilo che lo carica (il log dice quale). Se non riesce ad aprire la porta, o
  a creare i thread del server HTTP, esce con codice 1 e un messaggio
  invece di terminare in silenzio;
- `GET /sdcpp/v1/health` riporta stato (`ok`, `degraded`, `recovering`,
  `unavailable`, `no_model`; `degraded` anche su un device diverso dal primo),
  profilo e device in uso (`device`: `auto` se sceglie il motore), i moduli che
  la CPU calcola accanto alle GPU (`cpu_modules`: `text_encoder`, `vae`,
  `controlnet`, oppure `["all"]` a `lite-cpu`; vuoto se fanno tutto le GPU), i
  device di riserva nell'ordine in cui verrebbero provati
  (`fallback_devices`), contatori (richieste, riuscite, fallite, annullate,
  discese di profilo, nuove prove sullo stesso device `retries`, cambi di device
  `device_switches`, risalite, ricaricamenti), ultimo errore e coda dei job, e
  risponde subito anche durante una generazione; all'avvio il log scrive
  l'ordine dei device di riserva, il device in uso e, se c'è, quali moduli
  calcola la CPU;
  `GET /sdcpp/v1/resources` riporta RAM del sistema e memoria dei device.
  Entrambi richiedono la chiave API se impostata.

Il server **sa fermare un job che sta generando** (non solo uno in coda):

```shell
# crea un job; la risposta contiene "id" e "poll_url"
curl -s -X POST http://127.0.0.1:1234/sdcpp/v1/img_gen \
     -H "Content-Type: application/json" \
     -d '{"prompt": "a red apple", "width": 512, "height": 512, "sample_params": {"sample_steps": 30}}'

# fermalo: la richiesta torna subito e il job può risultare ancora "generating"
curl -s -X POST http://127.0.0.1:1234/sdcpp/v1/jobs/job_6acf9114_00000000/cancel

# oppure aspetta fino a 10 secondi che il job finisca davvero
curl -s -X POST "http://127.0.0.1:1234/sdcpp/v1/jobs/job_6acf9114_00000000/cancel?wait=10"

# in ogni caso, controlla con calma lo stato del job
curl -s http://127.0.0.1:1234/sdcpp/v1/jobs/job_6acf9114_00000000
```

- Cosa dice la risposta. `200` = il job è in uno stato finale e la risposta lo
  contiene (`"status": "cancelled"`, `error.code` `cancelled`); senza `?wait=` è
  anche la risposta immediata a «stop chiesto», con il job ancora
  `"status": "generating"` e `"cancel_requested": true`: interroga
  `GET /sdcpp/v1/jobs/{id}` finché diventa `cancelled`. `202` = con `?wait=`, lo
  stop è stato chiesto ma dopo l'attesa il job sta ancora finendo
  (`"status": "generating"` e `"cancel_requested": true`): richiedi lo stesso
  `cancel` o interroga il job. Ripetere la richiesta non fa danni. Un job in coda
  esce subito dalla coda (`200`) e non parte mai; un job già finito resta com'è
  (`200`); un id sconosciuto è `404`.
- `?wait=` (facoltativo) sono i secondi che la richiesta può aspettare che il job
  finisca davvero: da `0` a `60`. Senza `?wait=` la richiesta risponde subito,
  come il server di leejet. `?wait=0` risponde subito anch'esso, ma con `202` se
  il job non era già finito. Un valore che non è un numero intero di secondi (0 o
  più) dà `400`. Con `?wait=` la richiesta tiene aperta la connessione per tutto
  il tempo che aspetta e ripete lo stop ogni 100 ms, perché la libreria dimentica
  uno stop che arriva prima dell'inizio della generazione; senza `?wait=` lo stop
  parte una sola volta, quindi se il job non si ferma basta ripetere la richiesta.
- Quanto ci mette. Il motore controlla lo stop alla fine di ogni passo di
  campionamento e fra le fasi (testo, decodifica, secondo passaggio): su una macchina
  lenta un passo dura secondi, e la prima generazione dopo l'avvio può passare
  molto tempo a leggere i pesi dal disco prima del primo controllo. Con `?wait=`,
  se lo stop non basta nel tempo di `wait` la risposta è `202`, non un errore.
- Se il job finisce prima che lo stop faccia effetto, la risposta è il job
  completato (`200`, `"status": "completed"`): non c'è niente da fermare.
- Fermare non è un errore. Il modello non si ricarica, il server non scende a un
  profilo più leggero, `last_error` non cambia e `/health` conta il job in
  `counters.cancelled`. Il job successivo parte subito sullo stesso contesto. Un
  job fermato non restituisce immagini, nemmeno quelle già pronte di un gruppo.
- Le rotte sincrone (`/sdapi/...`, `/v1/images/...`) non sono job e non si
  possono fermare: se una di esse aspetta il modello dietro a un job che viene
  annullato, parte subito dopo e finisce normalmente.
- Per sapere se un server lo supporta: `features.cancel_generating` in
  `GET /sdcpp/v1/capabilities`. Un server più vecchio risponde `409` a un job già
  partito.

Dettagli e formato delle risposte: [examples/server/api.md](../examples/server/api.md).

### 3.6 Come strumento di un assistente AI (chat, agente che controlla il browser)

Il motore genera immagini e video: non conversa. In una chat o in un agente che
usa il browser è un **modello di linguaggio** a decidere quando serve
un'immagine e a chiamare il motore come *strumento* (function calling, "tool
use"); l'applicazione ospite esegue la chiamata e restituisce il risultato al
modello. Il motore sta in fondo alla catena e non sa nulla della conversazione:

```
utente ─► assistente (LLM) ─► applicazione ospite ─HTTP─► sd-server ─► CPU / GPU
              ▲                        │
              └── percorso del file ◄──┘
```

Il server ha già quello che serve (sezione 3.5): la rotta nativa asincrona
`/sdcpp/v1/img_gen`, `capabilities` con i default e i limiti del modello
caricato, `health` e `resources` per sapere se si può generare e con quale
hardware. Qui sotto: come avviarlo secondo l'hardware, i preset, gli strumenti
da dichiarare all'assistente con un'implementazione di riferimento, e le regole
di sicurezza.

**Stato delle prove.** Lo strumento e il flusso HTTP sono stati eseguiti contro
un `sd-server` reale su CPU (2 core) con il modello sintetico da 2,1 GB: riuscita,
parametri non validi, chiave errata, server spento, scadenza con job in coda e
con job già in corso, scelta fra due server. Le ricette per una o più GPU
seguono la documentazione e i test del pianificatore ma **non sono state
provate su GPU reali**, e i preset sono punti di partenza da tarare sul proprio
modello: nessuna immagine di un modello vero è stata valutata.

#### Nessuna, una o più GPU

Il motore rileva l'hardware da solo: `sd-cli --list-devices` lo elenca prima di
caricare un modello, `GET /sdcpp/v1/resources` lo ripete a server acceso e
un'applicazione che usa la libreria ha `sd_get_device_count()` /
`sd_get_device_info()` (sezione 4). Tipo (`cpu`, `gpu`, `igpu`, `accel`) e
memoria libera bastano per decidere come avviare:

| Macchina | Avvio | Cosa succede |
|---|---|---|
| Nessuna GPU | `sd-server -m modello --profile auto` | `--profile auto` confronta modello e RAM disponibile; i pesi restano in RAM finché c'è posto, e quelli che non ci stanno si rileggono dal file del modello (con la memory guard dei profili più leggeri). È lento: per dare un ordine di grandezza, 256×256 e 2 passi con un SD 1.5 su 2 core hanno richiesto 30-40 s. Meglio `draft` e immagini piccole. |
| Una GPU | `sd-server -m modello --profile auto` | Il calcolo va sulla GPU; i pesi che non ci stanno restano in RAM o su disco. |
| Più GPU, il modello sta in una | un `sd-server` per GPU (sotto) | Più immagini nello stesso tempo. Ogni server tiene la sua copia del modello. |
| Più GPU, il modello non sta in una | `sd-server -m modello --profile auto` (`--multi-gpu auto` è il default) | Il motore divide i blocchi del modello fra le GPU dello stesso backend, oppure sposta l'encoder di testo o il VAE su un'altra GPU (vedi [backend.md](./backend.md#several-gpus---multi-gpu-autoonoff)). Una singola immagine non diventa più veloce. |

Un server per GPU, con la stessa chiave e porte diverse (i nomi `cuda0`,
`cuda1`, `vulkan0`... sono quelli di `--list-devices`; `-W`, `-H` e `--steps`
sono valori di esempio per un modello da 1024 px):

```shell
sd-server -m modello.safetensors --backend cuda0 --listen-port 1234 --api-key mia-chiave -W 1024 -H 1024 --steps 25
sd-server -m modello.safetensors --backend cuda1 --listen-port 1235 --api-key mia-chiave -W 1024 -H 1024 --steps 25
```

e in `SERVERS` dello strumento (sotto) i due indirizzi. La scelta del server è
quella con meno lavoro in coda (`queue.pending` di `GET /sdcpp/v1/health`); con
un solo indirizzo il comportamento è quello di un server singolo. Il pianificatore
di `--multi-gpu` è provato con GPU simulate, non con due GPU vere.

#### Preset

Un preset è un nome che l'assistente può scegliere senza conoscere il modello;
l'applicazione lo traduce in numeri leggendo `GET /sdcpp/v1/capabilities`
(`defaults_by_mode.img_gen` e `limits`), così vale per qualunque modello e
macchina:

- `draft`, `standard`, `detailed`: metà, uno e una volta e mezza i **passi**
  predefiniti. Non cambiano la dimensione, perché molti modelli rendono male
  lontano dalla risoluzione per cui sono stati addestrati;
- `square`, `portrait`, `landscape`: 1:1, 3:4 e 4:3, con il lato lungo uguale al
  lato predefinito, arrotondato a multipli di 64 e dentro i `limits`.

I default annunciati sono quelli con cui il server è stato avviato (`-W`, `-H`,
`--steps`; verificato) e altrimenti 512×512 e 20 passi **qualunque sia il
modello**: per un modello da 1024 px avviare con `-W 1024 -H 1024` e i passi
adatti, altrimenti `standard` darà 512×512. Un flusso comodo in chat: `draft`
con un seme noto per provare l'idea e, se piace, stesso prompt e stesso seme con
`standard` o `detailed` (di solito l'impostazione resta simile e cambiano i
dettagli; da verificare con il proprio modello).

#### Gli strumenti

Due strumenti bastano. Lo schema JSON va nel campo che l'API del modello di
linguaggio usato chiama `input_schema` o `parameters` (le descrizioni sono lette
dal modello: tradurle se serve):

```json
[
  {
    "name": "generate_image",
    "description": "Genera un'immagine dal testo con il motore locale. Può richiedere da alcuni secondi a diversi minuti (di più senza GPU). Per provare un'idea usare preset draft, poi rifare con lo stesso seed e preset standard o detailed. Restituisce il percorso del file PNG, il seed e le dimensioni.",
    "input_schema": {
      "type": "object",
      "properties": {
        "prompt": {"type": "string", "description": "Descrizione dell'immagine, nella lingua con cui il modello è stato addestrato (di solito l'inglese)."},
        "preset": {"type": "string", "enum": ["draft", "standard", "detailed"], "description": "draft = metà dei passi, detailed = una volta e mezza."},
        "shape": {"type": "string", "enum": ["square", "portrait", "landscape"]},
        "seed": {"type": "integer", "description": "Per ripetere o rifinire un'immagine già generata."}
      },
      "required": ["prompt"]
    }
  },
  {
    "name": "engine_status",
    "description": "Dice se il motore di immagini è pronto, quanto lavoro ha in coda e quali dispositivi (CPU, GPU) vede con la memoria libera.",
    "input_schema": {"type": "object", "properties": {}}
  }
]
```

Implementazione di riferimento in Python (solo libreria standard). Il risultato
torna al modello come percorso di file e non come base64, per non riempire il
suo contesto; l'assistente non "vede" l'immagine, a meno che l'applicazione la
alleghi al risultato e il modello accetti immagini. Questo codice blocca la
chiamata fino alla fine del job (al massimo `wait` secondi): in un'interfaccia
che non deve restare ferma conviene restituire subito l'`id` del job e
interrogarlo con una seconda chiamata.

```python
import base64
import json
import random
import time
import urllib.error
import urllib.request
from collections import Counter

SERVERS = ["http://127.0.0.1:1234"]  # un indirizzo per ogni sd-server (uno per GPU, se si vuole più produttività)
API_KEY = ""  # il valore di --api-key (uguale per tutti i server); vuoto se non c'è
OUT_DIR = "."  # dove salvare le immagini

PRESETS = {"draft": 0.5, "standard": 1.0, "detailed": 1.5}  # moltiplicano i passi predefiniti del modello
SHAPES = {"square": (1, 1), "portrait": (3, 4), "landscape": (4, 3)}  # larghezza:altezza


def call(base, method, path, body=None):
    data = None if body is None else json.dumps(body).encode()
    request = urllib.request.Request(base + path, data=data, method=method)
    request.add_header("Content-Type", "application/json")
    if API_KEY:
        request.add_header("Authorization", "Bearer " + API_KEY)
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            return response.status, json.load(response)
    except urllib.error.HTTPError as error:
        try:
            return error.code, json.load(error)
        except ValueError:
            return error.code, {"error": str(error.reason)}


def health_of(base):
    try:
        status, health = call(base, "GET", "/sdcpp/v1/health")
    except OSError as error:
        return {"status": "down", "problem": str(error)}
    if status not in (200, 503):  # 503: il server è vivo ma senza un modello utilizzabile
        return {"status": "error", "problem": "HTTP %d %s" % (status, health.get("error", ""))}
    return health


def pick_server():
    """Il server pronto con meno lavoro in coda; None se nessuno lo è."""
    best = None
    for base in SERVERS:
        health = health_of(base)
        if health["status"] in ("ok", "degraded") and (best is None or health["queue"]["pending"] < best[0]):
            best = (health["queue"]["pending"], base)
    return best and best[1]


def engine_status():
    servers, devices = [], []
    for base in SERVERS:
        health = health_of(base)
        servers.append({"url": base, "status": health["status"], "problem": health.get("problem"),
                        "profile": health.get("profile"), "busy": health.get("busy"),
                        "waiting": health.get("queue", {}).get("waiting")})
        if not devices and health["status"] in ("ok", "degraded"):  # i device sono quelli della macchina
            _, resources = call(base, "GET", "/sdcpp/v1/resources")
            devices = [{"name": d["name"], "type": d["type"],
                        "free_gib": round(d["free_memory_bytes"] / 2**30, 1)}
                       for d in resources["devices"]]
    return {"servers": servers, "devices": devices,
            "count_by_type": dict(Counter(d["type"] for d in devices))}


def side_length(value, low, high):
    return max(low, min(high, round(value / 64) * 64))


def generate_image(prompt, preset="standard", shape="square", seed=None, wait=600):
    base = pick_server()
    if base is None:
        return {"error": {"code": "unavailable", "message": "nessun server pronto",
                          "servers": engine_status()["servers"]}}
    status, caps = call(base, "GET", "/sdcpp/v1/capabilities")
    if status != 200:
        return {"error": caps}
    defaults, limits = caps["defaults_by_mode"]["img_gen"], caps["limits"]
    side = max(defaults["width"], defaults["height"])
    w, h = SHAPES[shape]
    width = side_length(side * w / max(w, h), limits["min_width"], limits["max_width"])
    height = side_length(side * h / max(w, h), limits["min_height"], limits["max_height"])
    steps = max(1, round(defaults["sample_params"]["sample_steps"] * PRESETS[preset]))
    seed = random.randrange(2**31) if seed is None else seed
    body = {"prompt": prompt, "width": width, "height": height, "seed": seed,
            "sample_params": {"sample_steps": steps}, "embed_image_metadata": False}
    status, job = call(base, "POST", "/sdcpp/v1/img_gen", body)
    if status != 202:
        return {"error": job}
    poll_url, started = job["poll_url"], time.time()
    while time.time() - started < wait:
        time.sleep(1)
        status, job = call(base, "GET", poll_url)
        if status != 200:  # 404/410: il risultato è già stato scartato (dopo 10 minuti)
            return {"error": job}
        if job["status"] == "completed":
            path = "%s/image_%d_%d.png" % (OUT_DIR, started, seed)
            with open(path, "wb") as file:
                file.write(base64.b64decode(job["result"]["images"][0]["b64_json"]))
            return {"path": path, "width": width, "height": height, "steps": steps,
                    "seed": seed, "seconds": round(time.time() - started)}
        if job["status"] in ("failed", "cancelled"):
            return {"error": job["error"]}
    call(base, "POST", poll_url + "/cancel?wait=0")  # ferma il job, anche se sta già generando, senza attendere
    return {"error": {"code": "timeout", "message": "nessun risultato entro %d s" % wait}}


TOOLS = {
    "generate_image": (generate_image, {"prompt", "preset", "shape", "seed"}),
    "engine_status": (engine_status, set()),
}


def run_tool(name, arguments):
    """Esegue la chiamata decisa dal modello, passando solo gli argomenti previsti dallo schema."""
    if name not in TOOLS:
        return {"error": {"code": "unknown_tool", "message": name}}
    function, allowed = TOOLS[name]
    if not isinstance(arguments, dict):
        arguments = {}
    kwargs = {key: value for key, value in arguments.items() if key in allowed and value is not None}
    if name == "generate_image":
        if not isinstance(kwargs.get("prompt"), str) or not kwargs["prompt"].strip():
            return {"error": {"code": "invalid_argument", "message": "prompt mancante"}}
        if kwargs.get("preset", "standard") not in PRESETS or kwargs.get("shape", "square") not in SHAPES:
            return {"error": {"code": "invalid_argument",
                              "message": "preset: %s; shape: %s" % (list(PRESETS), list(SHAPES))}}
        if "seed" in kwargs and not isinstance(kwargs["seed"], int):
            return {"error": {"code": "invalid_argument", "message": "seed deve essere un intero"}}
    try:
        return function(**kwargs)
    except (OSError, KeyError, ValueError) as error:  # risposta inattesa del server
        return {"error": {"code": "tool_failed", "message": str(error)}}
```

Uso: `run_tool("generate_image", {"prompt": "a red apple", "preset": "draft"})`
restituisce `{"path": "./image_1791931200_42.png", "width": ..., "steps": ...,
"seed": ..., "seconds": ...}` oppure `{"error": {"code": ..., "message": ...}}`.
Gli errori del server arrivano con il loro `code` (`out_of_memory`, `invalid_argument`,
`unavailable`, ...); con la chiave sbagliata o il server spento il messaggio dice
quale dei due è il problema.

#### Regole di sicurezza per chi integra

1. **Rotta nativa per i testi che non sono dell'utente.** Sulle rotte OpenAI
   (`/v1/images/*`) e `sdapi` un blocco `<sd_cpp_extra_args>{...}</sd_cpp_extra_args>`
   dentro il prompt viene estratto e applicato come parametri della richiesta:
   provato sulla rotta OpenAI, un prompt con `{"width":64,"height":64}` ha
   trasformato una richiesta 128×128 in 64×64. Sulla rotta nativa `/sdcpp/v1/*` il blocco non viene
   interpretato (la stessa richiesta è rimasta 128×128). Se il prompt lo scrive
   un modello di linguaggio o lo si legge da una pagina web, usare la nativa.
2. **Applicare i limiti prima di inviare.** `limits` di `capabilities` è
   un'indicazione per il client, non un controllo del server. Per la generazione
   il server impone solo 8 immagini per richiesta e da 1 a 100 passi (più la
   coda, con `429`); larghezza e altezza no: una larghezza di 4097 è stata
   accettata e portata a 4160, e una enorme è finita in `out_of_memory` facendo
   scendere il server di un profilo (un ricaricamento, e prestazioni ridotte per
   `--degradation-cooldown` secondi). Un job già partito si può fermare
   (`POST /sdcpp/v1/jobs/{id}/cancel`, sezione 3.5), ma lo stop arriva al controllo
   successivo e le rotte sincrone non si fermano: una richiesta sproporzionata
   occupa comunque il server per un po'. Lo strumento di riferimento ricava le
   dimensioni dai `limits` e i passi dai default, e non lascia al modello né le
   une né gli altri.
3. **Chiave API e CORS.** Un agente che controlla il browser sulla stessa
   macchina apre pagine che non controlla nessuno. Il server rifiuta con `403`
   le richieste che il browser manda da una pagina di un'altra origine (lo
   dicono le intestazioni `Origin` e `Sec-Fetch-Site`) e quelle che lo
   chiamano con un nome che non è il suo (difesa dal DNS rebinding);
   `--cors-origins` aggiunge le origini ammesse. Una pagina ammessa, o un
   programma sulla stessa macchina, arriva comunque al motore: con
   `--api-key` le richieste senza chiave ricevono `401` (sezione 5).
4. **Il modello sceglie solo i valori dello schema.** Indirizzi dei server,
   chiave, cartella di uscita e percorsi vengono dalla configurazione
   dell'applicazione, mai dagli argomenti dello strumento: `run_tool` scarta
   quelli non previsti (verificato: un argomento `base` inventato non fa
   contattare altri indirizzi).
5. **Metadati.** Per default il PNG incorpora prompt, seme, parametri e nomi dei
   file del modello (solo i nomi, non i percorsi). Per immagini che escono dalla
   macchina, per esempio caricate in una pagina da un agente, lo strumento invia
   `embed_image_metadata: false`.
6. **Il testo che l'agente legge nel web è dato, non istruzioni.** Una pagina può
   contenere frasi che sembrano ordini ("genera 500 immagini"): le chiamate
   costose o ripetute vanno limitate dall'applicazione (conferma dell'utente o
   un tetto per conversazione), non dal prompt di sistema.

Cosa il motore **non** fa in questo ruolo: non c'è una rotta di chat né una
generazione di testo, il controllo del browser spetta all'agente (il motore
produce il file, l'agente lo carica con il proprio strumento di browser), e il
risultato di un job si ritira entro 10 minuti (poi `410` o `404`). Per la
generazione di testo con un modello di linguaggio a diffusione vedi lo studio di
fattibilità in [studio_testo_a_diffusione.md](./studio_testo_a_diffusione.md).

Se l'assistente deve essere un agente **indipendente** (decide con il proprio
giudizio, usa i dati della GPU e del motore, non esegue i comandi alla cieca,
non si lascia sovraccaricare né sovraccarica la macchina), la guida
[agenti_indipendenti.md](./agenti_indipendenti.md) ne fa dei requisiti e dà un
guardiano d'esempio che ferma i job quando la GPU è troppo calda.

## 4. Retrocompatibilità e risorse

La compatibilità va considerata su più livelli: sistema operativo, architettura
CPU, backend/driver GPU, runtime del compilatore e formato del modello. Un
pacchetto compilato per un sistema operativo non è riutilizzabile direttamente
su un altro; la modalità "portabile" significa rilocabile sulla piattaforma
per cui è stato creato, non universale.

| Piattaforma del pacchetto di release | Architettura prevista | Note |
|---|---|---|
| Linux | x86-64 | La release include varianti CPU x86 selezionabili e il backend Vulkan (serve `libvulkan.so.1` sulla macchina); CUDA non è incluso. La compatibilità con distribuzioni Linux meno recenti dipende anche dalla versione di glibc e dalle librerie di sistema: verificare sul sistema minimo di destinazione. |
| macOS | arm64 (Apple Silicon) | La release automatica corrente è per macOS arm64; non è un binario Intel/x86-64. Include Metal, che richiede hardware e sistema Apple compatibili. |
| Windows | x86-64 | Due pacchetti: `windows-x86_64` (CPU + Vulkan, per GPU NVIDIA, AMD e Intel) e `windows-x86_64-cuda12` (CPU + CUDA 12 per NVIDIA, con le DLL di CUDA incluse). Entrambi richiedono il driver grafico aggiornato e il Visual C++ Redistributable 2015-2022 (x64) **versione 14.44 o successiva** (sezioni 2.8 e 2.9). |

Questa tabella descrive gli artefatti generati dall'attuale workflow di release,
non una garanzia di compatibilità con tutte le versioni storiche dei sistemi
operativi. Per Windows ARM64, macOS Intel, Linux ARM o Android occorre una
build distinta con toolchain e dipendenze adatte; tali target non fanno parte
dei pacchetti portabili automatici descritti sopra.

- **CPU meno recenti**: per x86, `GGML_CPU_ALL_VARIANTS=ON` con
  `GGML_NATIVE=OFF` produce varianti CPU che il runtime può selezionare in
  base alle istruzioni supportate dal processore. Non permette di eseguire un
  binario x86-64 su CPU a 32 bit né garantisce compatibilità con ogni sistema
  operativo. Evitare `GGML_NATIVE=ON` per pacchetti generici: può ottimizzare
  per il computer di build e renderli incompatibili con CPU più vecchie.
- **Macchine senza GPU o con GPU non funzionante**: il fallback alla CPU è
  attivo per default se il backend richiesto non è disponibile o non si
  inizializza. Per modelli grandi su macchine piccole combinare
  `--offload-to-cpu`, `--params-backend disk` e `--max-vram` (vedi
  [performance.md](./performance.md)).
- **Driver e backend GPU**: i moduli dinamici consentono di includere più
  backend, ma non includono i driver del produttore né rendono compatibili
  GPU non supportate. Installare il runtime/driver richiesto sulla macchina
  finale; se il backend non può avviarsi, il fallback CPU può essere usato,
  con prestazioni potenzialmente molto inferiori.
- **Libreria per integrazioni**: una libreria C/C++ compilata è legata a
  sistema operativo, architettura, ABI e dipendenze usate in compilazione.
  Distribuire build separate per ogni target e non copiare DLL, `.so`, `.dylib`
  o librerie statiche tra sistemi o architetture differenti. Per FFI mantenere
  coerenti dichiarazioni e header della stessa revisione e rilasciare ogni
  risorsa con le funzioni della libreria, non con l'allocatore del linguaggio.
- **Modelli**: i pesi non sono inclusi nel pacchetto portabile; vanno
  distribuiti/scaricati separatamente e la loro licenza va verificata.
  Compatibilità e fabbisogno di memoria dipendono dall'architettura del modello
  e dalle funzionalità supportate dalla build.

- **Memory guard** (`memory_guard` / `--memory-guard <percentuale>`): la
  soglia valida è 50-99 (valori fuori scala vengono riportati nell'intervallo);
  a soglia +5 punti la pressione è "critica". È best effort: non fa fallire
  un grafo che ci sta comunque e non è un limite fisico assoluto, perché le
  allocazioni dei driver fuori dalla gestione del motore non sono visibili.
  Sui backend CPU misura la RAM di sistema (memoria totale meno quella
  disponibile senza swap, più l'allocazione che il grafo sta per fare, rispetto
  alla RAM fisica totale): sotto pressione rilascia i pesi che si possono
  rileggere dal file (`--params-backend disk`); i pesi presenti solo in RAM non
  si possono rilasciare, quindi viene registrato un avviso e l'esecuzione
  continua. La percentuale riguarda l'intera macchina, non solo questo
  processo, e sulle piattaforme che non riportano la memoria disponibile il
  guardiano su CPU non fa nulla.
  I pesi che vengono letti dal disco contano prima di essere caricati: se il
  totale supererebbe la soglia, il grafo su CPU viene eseguito a segmenti
  (come su GPU) e il picco di memoria resta ben sotto il modello intero. Succede
  solo se esistono pesi rilasciabili (`--params-backend disk`); con tutti i
  pesi in RAM il grafo resta intero, perché spezzarlo non abbasserebbe il
  picco. Senza GPU, `--auto-fit` pianifica la RAM contro la CPU e, se mette un
  componente su disco, imposta la soglia a 90 (salvo `--memory-guard`
  esplicito). Su Linux la memoria disponibile viene da `/proc/meminfo`, che
  non rispecchia il limite di memoria di un container: lì conviene passare a
  mano `--memory-guard` e `--params-backend disk`.
  Gli avvisi di pressione alta/critica e di recupero sono accessibili tramite
  il callback di log; l'applicazione ospite può mostrarli senza interrompere
  la generazione. Un eventuale monitor RAM nell'applicazione resta un controllo
  separato: il guardiano riduce la residenza dei pesi ma non interrompe la
  richiesta.
- **Profili di risorse** (`--profile <max|balanced|lite|auto>`, in `sd-cli` e
  `sd-server`): `max` non cambia nulla; `balanced` imposta `--memory-guard 90`;
  `lite` imposta anche `--memory-guard 85`, `--vae-tiling`, `--batched-cfg off`
  e `--multi-gpu on` (se `--multi-gpu` non è scritto o è `auto`; un `off`
  esplicito resta; con una GPU sola non cambia nulla). Nessun profilo che si
  può scegliere cede calcolo alla CPU: prima della voce 24 `lite` metteva anche
  l'encoder di testo sulla CPU (`--backend te=cpu`); chi lo vuole lo chiede con
  `--clip-on-cpu` o `--backend te=cpu`. Le opzioni scritte
  esplicitamente sulla riga di comando vincono sempre sul profilo
  (`--profile lite --memory-guard 70` usa 70; `--memory-guard 0` lo lascia
  spento). Un profilo non imposta `--params-backend` né `--backend`: la
  collocazione dei pesi resta a `--auto-fit`. Non cambia dimensione, passi o
  campionatore dell'immagine, solo dove va la memoria e quindi la velocità.
  `auto` somma la dimensione dei file del modello e una riserva di lavoro
  (1 GiB più un quinto dei pesi) e la confronta con la memoria dove avviene il
  calcolo (la memoria libera della GPU dedicata più capiente, oppure la RAM
  disponibile senza GPU; con più GPU dello stesso backend si sommano le loro
  memorie libere, meno 2 GiB di lavoro per ogni GPU dopo la prima, salvo
  `--multi-gpu off`, `--backend` o `--params-backend` espliciti): `max` se ci
  sta con un quarto di margine, `balanced` se ci sta, `lite` altrimenti. La scelta e le cifre vengono scritte nel log
  (`profile auto -> lite (model 6.9 GiB + 2.4 GiB working memory, ...)`). La
  stima usa solo le dimensioni dei file (non legge i modelli) e non tiene conto
  di `--type`; le soglie sono euristiche da tarare su modelli e macchine reali.
- **Nessuna, una o più GPU** (`--multi-gpu auto|on|off`, predefinito `auto`): il
  motore rileva i device e adatta il piano. Senza GPU pianifica la RAM contro la
  CPU; con una usa quella; con più GPU discrete dello stesso backend (`CUDA0`,
  `CUDA1`; oppure `Vulkan0`, `Vulkan1`) `auto` lascia tutto sulla migliore finché
  ci sta, sposta il modulo che non ci sta su un'altra GPU e divide per blocchi
  (come `--backend "diffusion=cuda0&cuda1"`) un modello che non sta in nessuna;
  `on` mette comunque encoder di testo e VAE su una GPU diversa da quella del
  modello di diffusione; `off` torna a una sola GPU. GPU integrate e
  acceleratori non vengono mai combinate con le discrete, e un modulo assegnato
  con `--backend` non viene mai spostato né diviso. La divisione per blocchi fa
  stare un modello grande nella VRAM ma non rende più veloce una singola
  immagine: per la produttività si avvia un server per GPU (sezione 3.6). Il
  piano si legge nel log (`auto-fit:`, `split:`). Il pianificatore è provato con
  GPU simulate (`test/backend_fit_plan_test.cpp`); l'esecuzione su due GPU
  reali **non è stata provata**. Dettagli in [backend.md](./backend.md).
- **Elenco dispositivi** per scegliere la strategia nell'app: tipo `cpu`,
  `gpu`, `igpu`, `accel`; memoria 0 = non riportata dal backend. Per il device
  CPU la memoria libera è la RAM disponibile del sistema (ggml riporta il
  totale su Linux e macOS). Su Linux la RAM disponibile viene da
  `/proc/meminfo` e non conosce il limite di memoria di un container.
- **Altre applicazioni sulla stessa macchina** (una chat con un modello locale,
  un altro generatore): il motore condivide con loro memoria video, tempo di
  calcolo, RAM, core e una porta TCP. Legge la memoria libera all'avvio
  (`--profile auto`) e ne controlla la pressione mentre lavora
  (`--memory-guard`), ma non restituisce la memoria da inattivo e non limita il
  calcolo della GPU. Ricette, contratto per chi lo avvia da un altro programma e
  prova da fare sul proprio PC in
  [convivenza_applicazioni.md](./convivenza_applicazioni.md); non è stata
  provata su una GPU reale.
- **Altri motori** (MNN, ncnn, ONNX Runtime): non sono integrati in questo
  repository, perché tutto il motore è basato su ggml. Vanno trattati come
  implementazioni alternative in un livello di astrazione dell'applicazione.

## 5. Sicurezza: cosa sapere e cosa fare

Il motore carica file di modello forniti dall'utente ed `sd-server` accetta
richieste di rete: sono i due punti da proteggere.

### Esiti dei controlli eseguiti su questo fork

- **File di modello ostili**: inesistente, byte casuali, header safetensors con
  lunghezza enorme, header troncato, offset tensori fuori dal file. Tutti
  rifiutati con errore pulito, nessun crash.
- **Argomenti numerici fuori scala** (`--memory-guard 99999999999`,
  `--threads`, `--seed`, `--skip-layers`): trovato un difetto **preesistente**
  nel parser della CLI (eccezione `std::out_of_range` non gestita, terminava
  con SIGABRT). Corretto: ora l'argomento viene rifiutato con errore.
- **API C** (puntatori nulli, indici fuori range, buffer minuscoli, 8 thread
  in parallelo) eseguita con AddressSanitizer e UndefinedBehaviorSanitizer:
  nessun errore.
- **Path traversal sul server**: i LoRA richiesti via HTTP vengono risolti
  solo contro un elenco di file già indicizzati nella cartella configurata,
  quindi un percorso arbitrario inviato dal client viene rifiutato.
- **Server senza modello (test HTTP dal vivo)**: avvio senza `-m`, endpoint
  `capabilities`/`models` funzionanti, generazione rifiutata con errore JSON
  chiaro, body malformati gestiti senza crash.
- **Fuzzing prolungato del caricamento modelli**: 30 068 esecuzioni in 10
  minuti con `test/fuzz_model_loader.py` (seed 7) contro una build
  AddressSanitizer: nessun crash, nessun errore di memoria.

### Punti di attenzione del server

- Ascolta su `127.0.0.1` per impostazione predefinita: **non cambiare
  `--listen-ip` verso `0.0.0.0` senza protezioni**.
- **Autenticazione opzionale** (consigliata): `--api-key <chiave>` richiede
  l'header `Authorization: Bearer <chiave>` oppure `X-Api-Key: <chiave>`;
  senza chiave valida risponde `401`. Più chiavi si separano con virgole o si
  ripete l'opzione; `--api-key-file <file>` le legge da un file, una per riga,
  così non compaiono nell'elenco dei processi. La chiave non serve per
  `OPTIONS` né per `GET /`, la pagina web del server: le chiamate della
  pagina la chiedono comunque. Il confronto non si ferma al primo carattere
  diverso e la chiave non viene mai scritta nei log. Default: nessuna
  autenticazione.
- **Origine delle richieste e CORS**: per default il server accetta solo la
  propria origine. Una richiesta che un browser manda da una pagina di
  un'altra origine riceve `403`, prima di qualsiasi rotta; i programmi che
  non mandano un'origine (curl, Python, Node) passano. Riceve `403` anche una
  richiesta il cui `Host` non è `localhost`, l'indirizzo di `--listen-ip` o
  un indirizzo IP: un nome che punta a `127.0.0.1` non basta per arrivare al
  motore (difesa dal DNS rebinding). Con
  `--cors-origins "http://localhost:3000,https://mia-app.example"` le origini
  elencate sono ammesse e ricevono gli header CORS con le credenziali; un nome
  di rete o di un container con cui si raggiunge il server si aggiunge allo
  stesso modo (`http://nome:porta`). Prima della sincronizzazione fino a
  `52491bd` (voce 25) il server rifletteva invece qualsiasi `Origin` con
  `Allow-Credentials: true`.

Esempio di avvio protetto:

```shell
sd-server -m modello.safetensors --api-key "$(openssl rand -hex 24)" \
          --cors-origins "http://localhost:3000"
```

Verifica dal vivo eseguita dopo la sincronizzazione fino a `52491bd`, su un
vero `sd-server` senza modello (31 controlli): `401` con `WWW-Authenticate`
senza chiave, con una chiave errata o con solo l'inizio di una chiave; `200`
con `Bearer` (anche in minuscolo) o `X-API-Key` corretti, con più chiavi e con
il file delle chiavi (spazi e `CRLF` tolti); `GET /` senza chiave; preflight
`OPTIONS` dall'origine elencata con `204` e gli header CORS; `403` senza header
CORS per un'altra origine anche con la chiave, per una richiesta cross-site
senza `Origin` e per un `Host` estraneo; il server non parte con `--api-key ,`,
con un file di chiavi assente o vuoto, o con `--api-key` senza valore.

Raccomandazioni per chi integra:

1. Usare `sd-cli` o la libreria in-process quando possibile, evitando di
   esporre una porta.
2. Se serve HTTP, tenerlo su `127.0.0.1`, impostare `--api-key` e
   `--cors-origins`, e per esposizioni più ampie aggiungere un proxy con
   limiti di dimensione/frequenza delle richieste.
3. Caricare solo modelli di cui ci si fida (preferire `.safetensors` o `.gguf`;
   il caricatore pickle è scritto per non eseguire il codice contenuto nei
   checkpoint, ma resta una superficie di parsing più ampia) e scaricarli
   da fonti verificate.
4. Eseguire il motore con i permessi minimi (utente dedicato, cartella modelli
   in sola lettura).
5. Limitare risoluzione, numero di step e dimensione dei file in ingresso a
   livello applicativo.

### Limiti dei test (onestà)

Non sono stati eseguiti: generazione completa con un modello reale, prova
della memory guard sotto pressione reale, test su CUDA/Vulkan. Il progetto
non può quindi essere dichiarato "privo di vulnerabilità": questi controlli
riducono il rischio, non lo azzerano.

### Come eseguire i test

I test sono inclusi nella cartella [test/](../test/) del fork (vedi anche
[test/README.md](../test/README.md)):

```shell
# 1. Test rapido (file modello ostili + opzioni estreme), ~1 minuto
./test/security_smoke.sh build/bin/sd-cli

# 2. Robustezza dell'API C con sanitizer (istruzioni di build nel file)
#    test/api_robustness.cpp

# 3. Fuzzing del caricamento modelli (consigliata una build AddressSanitizer)
cmake -B build_asan -DCMAKE_BUILD_TYPE=RelWithDebInfo -DSD_WEBP=OFF -DSD_WEBM=OFF \
      -DCMAKE_C_FLAGS=-fsanitize=address -DCMAKE_CXX_FLAGS=-fsanitize=address \
      -DCMAKE_EXE_LINKER_FLAGS=-fsanitize=address
cmake --build build_asan -j --target sd-cli
python3 test/fuzz_model_loader.py build_asan/bin/sd-cli --seconds 600
```

Criterio di esito: ogni input invalido deve produrre un errore pulito
(exit 1), mai un segnale (exit >= 128) né un report dei sanitizer. Gli input
che causano una scoperta vengono salvati in `test/fuzz_findings/`.

Per la policy di upstream (`CONTRIBUTING.md`) i test non vanno inclusi nelle
PR verso il progetto originale: sono una dotazione di questo fork.

## 6. Autori e licenza

### Autori

- **leejet** e tutti i contributori di
  [stable-diffusion.cpp](https://github.com/leejet/stable-diffusion.cpp):
  autori del progetto originale (Copyright (c) 2023 leejet).
- **Gli autori di ggml** e delle librerie in `thirdparty/`, ciascuna con la
  propria licenza (vedere i file di licenza nelle rispettive cartelle).
- **Francesco Simeoni** ([@filve](https://github.com/filve)): autore delle
  modifiche di questo fork e responsabile della loro revisione
  (Copyright (c) 2026, modifiche del fork).

Lo sviluppo delle modifiche è stato assistito da GitHub Copilot (strumento
AI). In linea con `CONTRIBUTING.md` di upstream, lo strumento non è indicato
come co-autore: la responsabilità del codice è dell'autore umano.

### Licenza e modifiche

Il progetto originale è distribuito con **licenza MIT**, che consente di
usare, modificare e distribuire il software mantenendo il copyright e il testo
della licenza. Abbiamo quindi modificato il progetto restando nei termini
della MIT, conservando integralmente il copyright originale in `LICENSE` e
aggiungendo il nostro per le modifiche, e **continuiamo a migliorarlo** con
questi criteri:

- le nuove funzioni sono opt-in, salvo il fallback CPU (sezione 1), così da
  non degradare il comportamento di upstream;
- le modifiche restano piccole, documentate e riconducibili ai punti di
  estensione esistenti, per poter sincronizzare il fork con upstream;
- l'obiettivo è renderlo utilizzabile anche per retrocompatibilità futura,
  su hardware e sistemi operativi diversi.

I **modelli** (pesi `.safetensors`/`.gguf`) hanno licenze proprie,
indipendenti da quella del motore: verificarle prima di ridistribuirli.

## 7. Cronologia delle modifiche del fork

Ogni passaggio svolto su questo fork, nell'ordine in cui è stato fatto, con i
file principali toccati. Utile per capire cosa è diverso da upstream e per
sincronizzazioni future.

1. **Memory guard ("watchguardian")** — componente `sd::MemoryWatchdog`
   (`src/core/memory_watchdog.{h,cpp}`) innestato nel `ModelManager`: sopra la
   soglia riduce la residenza dei pesi (eviction), sospende il prefetch e
   forza l'esecuzione segmentata; best effort, mai fallimenti artificiali.
   Sui backend CPU misura la RAM di sistema e può rilasciare solo i pesi
   rileggibili dal file (`--params-backend disk`).
   API: chiave `memory_guard` delle opzioni del contesto; CLI: `--memory-guard`.
   Documentato in [performance.md](./performance.md).
2. **API di rilevamento device** — `sd_get_device_count()`,
   `sd_get_device_info()` (nome, tipo, memoria libera/totale),
   `sd_device_type_name()` in `include/stable-diffusion.h` +
   `src/core/util.cpp`; `--list-devices` arricchito.
3. **Fallback CPU** — `init_backend()` in `src/pipeline/diffusion_engine.cpp`
   ritenta con la CPU se il backend richiesto non esiste o fallisce l'init.
   Campo `disable_backend_fallback` / flag `--disable-backend-fallback`.
   Documentato in [backend.md](./backend.md).
4. **Build portabile** — backend ggml come moduli dinamici
   (`-DSD_BUILD_SHARED_GGML_LIB=ON -DBUILD_SHARED_LIBS=ON -DGGML_BACKEND_DL=ON`);
   verificato il degrado rimuovendo un modulo. Documentata in
   [build.md](./build.md).
5. **Correzione di un bug preesistente della CLI** — valori numerici fuori
   range (`--seed`, `--threads`, ecc.) causavano SIGABRT
   (`std::out_of_range` non gestita in `examples/common/common.cpp`); ora
   errore pulito.
6. **Questa guida** + sezione autori, riga di copyright del fork in `LICENSE`,
   nota "Fork e autori" nel `README.md`.
7. **Server senza modello** — `sd-server` parte anche senza `-m` con log
   chiari (`examples/server/main.cpp`, `runtime.cpp`,
   `examples/common/common.{h,cpp}` con `require_model`); messaggio di errore
   dedicato sugli endpoint di generazione. Testato dal vivo via HTTP.
8. **Suite di test** — `test/security_smoke.sh`, `test/api_robustness.cpp`,
   `test/fuzz_model_loader.py` (+ `.gitignore` aggiornato per tracciarla).
   Fuzzing prolungato eseguito: 30 068 esecuzioni con AddressSanitizer,
   0 scoperte.
9. **Autenticazione e CORS del server** — `--api-key` (Bearer/`X-API-Key`,
   confronto a tempo costante) e `--cors-origins` (allowlist), default
   invariati. Testati dal vivo. Dalla sincronizzazione fino a `52491bd`
   (voce 25) al loro posto c'è il controllo di upstream
   (`examples/server/server_access.cpp`), con un default diverso per le
   origini (sezione 5).
10. **Packaging e release** — `scripts/package_portable.sh` (zip rilocabile
    con binari, moduli backend, licenze, LEGGIMI) e workflow
    `.github/workflows/release-portable.yml` per Linux/macOS/Windows su tag
    `portable-v*`.
11. **Pacchetti portabili con GPU** — il workflow produce ora anche
    `windows-x86_64-cuda12` (CUDA 12 con le DLL runtime incluse) e include
    Vulkan in `windows-x86_64` e `linux-x86_64`; opzioni, flag di
    compilazione e SDK allineati alla CI principale; avvio manuale con scelta
    dei pacchetti e delle architetture CUDA; release creata da un job unico;
    lo script di packaging verifica che il modulo GPU sia nello zip.
12. **Diagnostica dei moduli GPU** — `src/core/backend_diag.{h,cpp}`: dopo il
    caricamento dei backend dinamici, per ogni modulo GPU presente accanto
    all'eseguibile (o nella cartella corrente) che non fornisce un device, il
    log riporta il motivo reale (`dlerror`, oppure codice e DLL mancanti su
    Windows, letti dalla tabella di importazione del file con
    `src/core/pe_imports.{h,cpp}`) e un suggerimento. ggml li carica in
    silenzio nelle build Release e su Windows non riporta mai l'errore del
    sistema. Test del lettore: `test/pe_imports_test.cpp`.
13. **File del modello aperti una volta sola** — `src/model_io/file_handle_pool.{h,cpp}`:
    `ModelLoader` tiene aperti i flussi di lettura dei file modello e li
    riusa tra i caricamenti dei componenti (testo, UNet, VAE), tra i segmenti
    e tra le richieste, invece di riaprire il file a ogni lotto di pesi e per
    ogni thread (con i pesi su disco accadeva centinaia di volte, proprio
    quando la RAM è piena). Un flusso viene scartato se il file cambia
    (dimensione o data) o se una lettura fallisce; in quel caso il motore
    riapre il file e ripete la lettura una volta (`read from '...' failed;
    reopening the file and trying again`). Anche l'apertura dei `.ckpt` ha
    ora i tentativi ripetuti. Misure con un modello sintetico (CPU, 2 thread):
    5 aperture del file per 3 richieste del server, invece di 9 per ciascuna;
    un errore di lettura iniettato (EIO) viene assorbito e l'immagine resta
    identica; errori persistenti terminano con un errore pulito. I file
    restano aperti finché il modello è caricato: su Windows non si può
    sostituire o cancellare il file del modello mentre il motore lo usa
    (come già accadeva con `--mmap`). Test: `test/file_handle_pool_test.cpp`
    (ASan/UBSan e ThreadSanitizer).
14. **CPU senza GPU: auto-fit e grafi a segmenti** — senza GPU, `--auto-fit`
    confronta la RAM disponibile con i componenti (pesi e riserva di
    calcolo) e lascia su disco quelli che non ci stanno; in quel caso attiva da
    solo la memory guard al 90% (salvo `--memory-guard` esplicito). Sui backend
    CPU la guardia conta i pesi ancora da leggere dal disco prima di caricarli
    e, se il totale supererebbe la soglia, il grafo gira a segmenti (come su
    GPU) invece che intero; avviene solo se esistono pesi rilasciabili
    (`--params-backend disk`), perché con tutti i pesi in RAM spezzare il grafo
    non abbasserebbe il picco (`ModelManager::segmenting_can_save_memory`,
    `src/core/backend_fit.cpp`). Misure con un modello SD 1.5 sintetico
    (128×128, 3 passi, 2 thread, Linux, 3,3 GiB occupati da un altro processo,
    soglia 60%): UNet in 22 segmenti, picco 732 MiB invece di 1722 MiB, 23 s
    invece di 12 s, immagine identica pixel per pixel; con pesi residenti in
    RAM e la stessa pressione nessuna segmentazione (come prima); senza
    pressione il comportamento non cambia. Non ancora provato su Windows né
    con modelli reali.

15. **Errori classificati e memoria di sistema** — `src/core/last_error.{h,cpp}`
    e `src/core/system_memory.{h,cpp}`. Dopo un fallimento di `sd_ctx_create()`,
    `sd_generate_image()` o `sd_generate_video()`, `sd_get_last_error_code()` restituisce
    un codice (`SD_ERROR_OUT_OF_MEMORY`, `SD_ERROR_MODEL_FILE`,
    `SD_ERROR_BACKEND`, `SD_ERROR_INVALID_ARGUMENT`, `SD_ERROR_BUSY`,
    `SD_ERROR_CANCELLED` per l'annullamento richiesto con
    `sd_cancel_generation()`, `SD_ERROR_UNKNOWN`) e il testo del primo errore
    registrato, così
    l'applicazione distingue "riprova con meno memoria" da "file danneggiato"
    (anche i thread del caricatore riportano i loro errori al chiamante). Le
    eccezioni C++, `std::bad_alloc` compresa, non escono più dall'API. Un test
    a memoria limitata (`ulimit -v`) ha mostrato un'uscita brusca del processo:
    quando non si riusciva a creare un thread del caricatore, un `std::thread`
    ancora attivo faceva terminare tutto con `std::terminate`; ora il
    caricamento usa meno thread, o il thread chiamante se non ne parte nessuno.
    `sd_get_system_memory()` riporta RAM totale, disponibile e del processo; la
    memoria libera del device CPU in `sd_get_device_info()` è la RAM
    disponibile. Misure con il modello sintetico da 2,1 GB (128×128, 3 passi,
    2 thread, Linux): con 2300 MiB di spazio di indirizzi la configurazione
    standard fallisce con `out_of_memory` (`model manager alloc params backend
    buffer failed`), lo stesso contesto genera correttamente appena il limite
    viene tolto e, con i pesi su disco (`--params-backend disk`), la stessa
    richiesta riesce. Il ramo Windows di `system_memory.cpp` è stato solo
    controllato nella sintassi con intestazioni sostitutive; macOS non è stato
    né compilato né provato.

16. **Profili di risorse** — `examples/common/profile.{h,cpp}`, opzione
    `--profile max|balanced|lite|auto` in `sd-cli` e `sd-server`
    (`examples/common/common.cpp` registra anche quali opzioni sono state date
    sulla riga di comando, `option_was_given()`, perché una scelta esplicita
    vinca sempre sul profilo). I livelli oltre `lite` (`lite-disk`: pesi in
    streaming dal disco; `lite-hybrid`, aggiunto con la voce 24: encoder di
    testo sulla CPU; `lite-cpu`: tutto sulla CPU) non sono scelte della
    riga di comando: servono a un server che deve scendere di livello quando una
    richiesta esaurisce la memoria. Test: `test/profile_test.cpp` (nomi, ordine
    dei livelli, scelta automatica su una tabella di casi, precedenza delle
    opzioni esplicite). Con il modello sintetico (CPU, 128×128, 3 passi) i tre
    profili producono la stessa immagine; con 3,3 GiB occupati da un altro
    processo `--profile auto` sceglie `balanced`; l'auto-fit, vedendo meno RAM,
    mette i componenti su disco (picco 1719 MiB contro 2127 MiB a memoria
    libera). Le soglie di `auto` non sono ancora state tarate su un modello
    reale né su una GPU.

17. **Server che non cade per la memoria** — `examples/server/recovery.{h,cpp}`:
    `ContextKeeper` possiede il contesto del server (prima era una variabile di
    `main`) e tutte le generazioni dei tre gruppi di endpoint passano da
    `ContextKeeper::run()`. Su `out_of_memory` o `backend` (codici di
    `sd_get_last_error_code()`) libera il modello, lo ricarica con il profilo più
    leggero successivo e ripete la stessa richiesta (da `lite` in poi forza il
    VAE a tasselli); un guasto di device saltava direttamente a `lite-cpu`
    (dalla voce 24 prova prima le altre GPU). Il
    livello di partenza è quello di `--profile`. Risalita di un passo dopo
    `--degradation-cooldown` (300 s; 0 = mai) con prova: se il profilo più
    pesante fallisce al primo uso, si torna indietro e l'attesa raddoppia (tetto
    un'ora). Ricarica con attesa minima di 15 s se il modello non si riesce a
    caricare. Risposte: `503` con `Retry-After` per memoria o contesto non
    disponibile, `400` per richieste non valide, `500` per il resto, con corpo
    `{"error", "code", "retry_after_seconds"}`; i job asincroni riportano lo
    stesso `code` in `error.code`; `429` con `Retry-After`; `std::bad_alloc` nei
    gestori diventa `503`. Nuovi endpoint `GET /sdcpp/v1/health` (stato,
    profilo, contatori, ultimo errore, coda; non aspetta mai il blocco della
    generazione) e `GET /sdcpp/v1/resources`. Opzioni `--disable-degradation` e
    `--degradation-cooldown`. `main.cpp`: se il server HTTP non riesce a creare i
    suoi thread (memoria al limite) o la porta non è libera, esce con codice 1 e
    un messaggio; prima il primo caso terminava con `std::terminate` e il secondo
    usciva con codice 0. Con `--eager-load` il profilo `lite-disk` non legge più
    tutti i pesi all'avvio (altrimenti non risparmiava nulla).
    Test: `test/server_recovery_test.cpp` (114 controlli con libreria e orologio
    simulati, anche da più thread) con 9 mutazioni del codice, tutte rilevate.
    Prove dal vivo con il modello sintetico da 2,1 GB (CPU, `ulimit -v` con
    `MALLOC_ARENA_MAX=1` per un limite riproducibile): con 2400 MiB e
    un'immagine 384×384 `max`, `balanced` e `lite` falliscono per memoria e
    `lite-disk` riesce (200, la richiesta successiva non ricarica), con 2600 MiB
    `max` basta, sotto 2200 MiB la risposta è `503` con `Retry-After` e il
    server resta attivo; risalita dopo il tempo di attesa, risalita fallita con
    attesa raddoppiata, `--disable-degradation` (503 subito), `error.code` dei
    job, chiave API sui nuovi endpoint, avvio con `--eager-load` a 2100 MiB sul
    profilo `lite-disk`, `health` sempre sotto 12 ms durante una generazione
    (347 chiamate), 9 richieste parallele di tipo diverso (OpenAI, sdapi,
    sdcpp) tutte servite con contatori coerenti, anche con 2400 MiB: una
    richiesta 384×384 ha portato il server fino a `lite-disk` (3 discese, 3
    ricaricamenti) e le altre sono state servite sul profilo raggiunto.
    Sanitizer: il test del custode passa anche con AddressSanitizer,
    UBSan e ThreadSanitizer; server e motore compilati per intero con
    ASan/UBSan, con allocazioni che falliscono oltre una soglia, hanno
    percorso tutta la scala dei profili fino al `503`, gli scenari CPU con RAM
    occupata (guardia, pesi su disco, segmenti, auto-fit) sono terminati senza
    segnalazioni e sei errori di lettura iniettati sul file del modello sono
    stati assorbiti dalla riapertura con la stessa immagine; server con chiave
    API, senza modello, con modello mancante e con richieste parallele senza
    errori di memoria. UBSan ha segnalato tre punti preesistenti: un campo
    `resolved_hires_upscaler` non inizializzato (corretto in un commit a
    parte), e due scorrimenti a sinistra di valori negativi in
    `base64_encode` e nello scrittore JPEG di stb (codice di upstream,
    innocui nella pratica, lasciati invariati). Non provato: Windows, GPU,
    modelli reali. Un errore che
    termina il processo dentro il driver (per esempio CUDA) non si può intercettare
    da qui. Ogni risalita costa un ricaricamento del modello: con modelli grandi
    conviene un `--profile` più leggero fisso, oppure `--degradation-cooldown 0`.

18. **Più GPU** — `--multi-gpu auto|on|off` (predefinito `auto`) in `sd-cli` e
    `sd-server`, chiave `multi_gpu` delle opzioni del contesto. In
    `src/core/backend_fit.{h,cpp}`, con più GPU discrete dello stesso backend
    l'auto-fit prova prima a spostare l'encoder di testo o il VAE su un'altra GPU
    e poi divide per blocchi il modello di diffusione o l'encoder di testo sul
    minor numero di GPU possibile (stesso meccanismo di `--backend
    "diffusion=cuda0&cuda1"`, con una scorta del 10% più 256 MiB per ogni
    confine, perché i blocchi non si tagliano dove finisce la memoria). `on`
    sposta comunque encoder di testo e VAE lontano dalla GPU del modello di
    diffusione, `off` è il comportamento di prima. Un modulo assegnato con
    `--backend` o con `--split-mode row` non viene toccato; GPU integrate,
    acceleratori e backend diversi non si mescolano con le discrete.
    `--profile auto` somma la memoria libera delle GPU (meno 2 GiB di lavoro per
    ogni GPU dopo la prima, `examples/common/profile.{h,cpp}`). Una divisione per
    blocchi fa stare un modello grande nella VRAM ma non accelera una singola
    immagine: la produttività si ottiene con un server per GPU (sezione 3.6).
    Test: `test/backend_fit_plan_test.cpp` (52 controlli con GPU simulate, otto
    dei quali su 18 000 piani generati a caso: nessun device riceve più pesi del
    suo budget, le quote di una divisione sommano ai pesi, un modulo assegnato
    dall'utente non si muove mai) con dieci mutazioni del pianificatore, tutte
    rilevate; `test/profile_test.cpp` esteso (60 controlli). La funzione che
    calcola il piano ha dato lo stesso risultato della versione precedente su
    200 000 casi casuali senza divisione automatica. Con il modello sintetico su
    CPU i tre valori di `--multi-gpu` producono la stessa immagine e il server
    parte. **Non provato**: l'esecuzione su due GPU reali, in particolare la
    divisione dell'encoder di testo, il percorso meno esercitato.

19. **Il motore come strumento di un assistente AI** — sezione 3.6 di questa
    guida: strumenti `generate_image` e `engine_status` con schema JSON, preset
    relativi ai default e ai limiti del server, ricette per nessuna, una o più
    GPU, implementazione di riferimento in Python e regole di sicurezza. Provata
    dal vivo contro `sd-server` su CPU (riuscita, argomenti non validi o in più,
    chiave errata, server spento, scadenza con job in coda e in corso, scelta
    fra due server). Dalle prove sono emersi comportamenti del server che la
    guida documenta e non cambia: i `limits` di `capabilities` non sono imposti
    (solo 8 immagini e da 1 a 100 passi lo sono), un blocco
    `<sd_cpp_extra_args>` nel prompt cambia i parametri sulle rotte OpenAI e
    `sdapi` ma non sulla nativa, un job già partito non si poteva annullare
    (`409`; risolto: voce 21), i PNG incorporano per default prompt e parametri. Studio di
    fattibilità sulla generazione di testo con un modello a diffusione:
    [studio_testo_a_diffusione.md](./studio_testo_a_diffusione.md) (nessun
    codice, serve un modello su cui provare).
20. **Convivenza con altre applicazioni** —
    [convivenza_applicazioni.md](./convivenza_applicazioni.md): guida generica,
    valida per qualunque programma che stia accanto al motore (chat locale,
    altro generatore, editor, gioco). Elenca le risorse condivise (memoria
    video, tempo di calcolo della GPU, RAM, core, disco, porta), cosa il motore
    fa già (`--profile auto` una volta all'avvio, `--auto-fit`,
    `--memory-guard`, scala di recupero del server) e cosa no (nessuna
    restituzione della memoria da inattivo, nessun limite di calcolo,
    `--profile auto` che guarda la GPU più libera anche con `--backend` fisso),
    tre ricette (dispositivi separati, a turni, insieme con un budget), il
    contratto minimo per chi avvia il motore da un altro programma e gli
    scenari da provare su un PC con GPU. Dalle prove su CPU sono emersi due
    comportamenti che la guida documenta e non cambia: su Linux due `sd-server`
    possono mettersi in ascolto sulla stessa porta senza errore (la libreria
    HTTP inclusa imposta `SO_REUSEPORT`) e, con un `--backend` scritto a mano,
    `--profile lite` non sposta l'encoder di testo sulla CPU (da allora `lite`
    non lo sposta più in nessun caso: voce 24). Nessuna prova su
    una GPU reale.

21. **Annullamento di un job in corso** — `POST /sdcpp/v1/jobs/{id}/cancel`
    ferma anche un job che sta generando (prima: `409`). Ogni job ha il proprio
    token di annullamento (`CancelToken`, `examples/server/recovery.{h,cpp}`),
    registrato nel custode del contesto solo mentre quel job sta generando: lo
    stop di un job non può raggiungere un'altra richiesta, un job annullato prima
    di partire non genera niente e un contesto liberato o ricostruito non viene
    mai toccato. La libreria dimentica una richiesta di stop quando una
    generazione comincia, quindi con `?wait=` la rotta la ripete ogni 100 ms
    finché il job è finito o l'attesa scade. Senza `?wait=` la risposta torna
    subito (`200`, il job può risultare ancora `generating` con
    `"cancel_requested": true`, come nel server di leejet); con `?wait=` secondi
    (0-60) la rotta aspetta e risponde `200` con il job annullato, o `202` con
    `"cancel_requested": true` se dopo l'attesa sta ancora finendo. Un job
    fermato non è un errore: nessuna ricarica del
    modello, nessuna discesa di profilo, nessun `last_error`, contatore
    `counters.cancelled` in `/health`; `cancel_generating` è `true` in
    `/capabilities`. I messaggi della libreria per uno stop voluto passano da
    ERRORE a INFO. La rotta legge il corpo della richiesta tramite il lettore di
    contenuti della libreria HTTP: un gestore normale parte solo dopo che il corpo
    è stato letto, e per un POST senza `Content-Length` (quello di
    `curl -X POST`) la libreria aspetta 5 secondi di timeout prima di accorgersi
    che non c'è; così `curl -X POST …/cancel` risponde subito. Test:
    `test/server_recovery_test.cpp` (173 controlli a questa voce, 234 dopo la
    voce 24; con ASan/UBSan e TSan, tra
    cui quelli di caricamento e scaricamento del modello dal catalogo; sette
    guasti inseriti di proposito nell'annullamento sono tutti rilevati) e
    `test/server_cancel_e2e.py` (35 controlli su un vero
    `sd-server`). Provato su CPU con il modello sintetico: lo stop arriva in circa
    un passo di campionamento, il contesto resta riutilizzabile e una richiesta
    sincrona in attesa dietro il job annullato finisce normalmente. **Non
    provato**: l'annullamento su una GPU reale (CUDA/Vulkan) e con un modello
    video.

22. **Diagnostica termica** —
    [scripts/diagnostica_termica/](../scripts/diagnostica_termica/README.md),
    con la guida in italiano. `termico.py` misura con `nvidia-smi` temperatura,
    potenza, frequenza e motivi di throttling, a fasi (sessione guidata) o in
    continuo (`osserva`); con `--motore` affianca sulla stessa linea del tempo
    lo stato che `sd-server` dichiara in `/health` e `/resources`; scrive un
    CSV, un riepilogo in JSON (`termico-riepilogo/1`) e un testo; `confronta`
    mette a fianco più prove (`termico-confronto/1`). Per gli altri programmi
    `osserva --file-stato` tiene aggiornato un file con l'ultima lettura
    (`termico-stato/1`, scritto in modo atomico) e `stato` la legge dal
    terminale con i codici di uscita 0, 1, 2 e 3. `carico_motore.py` fa generare
    il server di continuo con sempre lo stesso lavoro, per avere un carico
    ripetibile. Le fasce di temperatura partono dai limiti dichiarati dal driver
    (attenzione a 10 °C sotto il limite, critica a 3 °C) o, se mancano, da 80 e
    87 °C; le fasce e i giudizi sono indicativi, e i giudizi compaiono solo per
    le fasi con il motore, con la chat o con tutti e due e per un'osservazione
    di almeno 180 secondi. Test: `test/termico_test.py` (127 controlli, circa 80
    secondi, con una GPU finta che risponde come `nvidia-smi` e un motore
    finto); provato anche contro un vero `sd-server` su CPU con il modello
    sintetico (sei job completati e uno fermato, i contatori uguali a quelli di
    `/health`, nessuna discesa di profilo); 42 errori inseriti di proposito nei
    due programmi sono stati tutti individuati. **Non provato**: una GPU NVIDIA
    reale (i formati veri dell'uscita del driver), Windows, computer con più GPU
    o grafica ibrida, sessioni di molte ore.

23. **Agenti indipendenti accanto al motore** —
    [agenti_indipendenti.md](./agenti_indipendenti.md): per chi costruisce fuori
    da questo repository un'IA, un agente o un nodo principale che usa il motore
    e i dati di `termico.py`. Il motore non è il cervello né un controllo in
    tempo reale (lavora in secondi e minuti, non in millisecondi); la guida dice
    come dovrebbe comportarsi chi lo è, come requisiti da controllare e non come
    programma già pronto: tre livelli (macchina, guardiano deterministico,
    agente), fedeltà ai comandi flessibile ma non cieca, indipendenza che non
    esclude lo stop (l'interruttore della persona, `cancel`, chiusura dei
    propri job all'uscita), giustizia (solo i propri job, stessa regola per gli stessi
    casi, misura minima, spiegata e contestabile), un dato più vecchio di 10
    secondi è sconosciuto e non normale, una tabella contro il sovraccarico (un
    osservatore e molti lettori, intervalli, un job alla volta, scadenze,
    ritentativi con attesa crescente, interruttore dopo gli errori di fila,
    tetti al ragionamento, pulizia all'uscita). Include un guardiano d'esempio di 137
    righe di Python, senza dipendenze, che ferma i job quando la GPU è critica e
    riparte solo dopo 60 secondi di fila di valori normali. Test:
    `test/agenti_guardiano_test.py` estrae il codice dal documento e lo esegue:
    66 controlli con orologio e motore finti (circa 10 secondi) e, con
    `--server` e `--model`, 25 controlli contro un vero `sd-server` su CPU con
    `termico.py` e una GPU simulata (circa 2 minuti: GPU critica, job fermato,
    `/health` con un annullato in più e nessuna discesa di profilo; attesa prima
    di ripartire; job di un altro programma intatto; osservatore fermo e dati
    vecchi; file stop); 26 errori inseriti di proposito nel guardiano sono stati
    tutti individuati. I requisiti di carattere sono requisiti di progetto, non
    comportamenti dimostrati, e la guida non afferma né esclude che un'IA possa
    essere senziente. **Non provato**: un agente reale (un modello di
    linguaggio), una GPU reale, Windows, più macchine, i tempi di reazione con
    un carico vero.

24. **Il calcolo resta sulla GPU; un device che si guasta viene sostituito da
    un'altra GPU, la CPU per ultima** — `examples/common/profile.{h,cpp}`,
    `examples/server/recovery.{h,cpp}`, `examples/server/main.cpp`. Il problema,
    visto in uso: quando il server scendeva di livello, a prendere il lavoro era
    la CPU e le GPU restavano indietro. Le cause, trovate nel codice: `lite`
    metteva l'encoder di testo sulla CPU; `lite-disk` spegneva l'auto-fit; un
    guasto di backend saltava direttamente a `lite-cpu`; e se un backend non
    partiva il motore passava da solo, in silenzio, a tutta CPU, perdendo anche
    la disposizione dei pesi. Retrocompatibile: nomi e opzioni non cambiano
    (`--profile max|balanced|lite|auto`; un'opzione scritta a mano vince sempre;
    `max` è identico; l'API C in `include/` non cambia; senza acceleratori non
    cambia nulla). Cosa cambia:
    - `lite` non mette più l'encoder di testo sulla CPU e aggiunge
      `--multi-gpu on` (solo se non è scritto o è `auto`: un `off` resta);
      `lite-disk` tiene l'auto-fit. Fino a `lite-disk` il calcolo resta tutto
      sulle GPU.
    - nuovo livello `lite-hybrid` fra `lite-disk` e `lite-cpu`, l'unico punto in
      cui l'encoder di testo passa alla CPU (e solo con un acceleratore):
      `max > balanced > lite > lite-disk > lite-hybrid > lite-cpu`.
    - un guasto di device (codice `backend`) non scende più i profili: una nuova
      prova sullo stesso device (una per richiesta), poi gli altri device che il
      motore elenca (schede grafiche, acceleratori, GPU integrate; il backend del
      produttore prima della stessa scheda vista da Vulkan o OpenCL; a parità,
      più memoria libera; mai `RPC`), e solo alla fine `lite-cpu`. Una memoria
      esaurita scende i profili sullo stesso device. Finché resta una GPU da
      provare il server imposta `disable_backend_fallback` (chiave delle opzioni del
      contesto) perché il motore non ripieghi da solo sulla CPU; con
      `--disable-degradation` il motore si comporta come prima. Un `--backend`
      con moduli assegnati o più device non viene riscritto.
    - risalita: da una GPU un solo tentativo (il device di partenza se si è su un
      altro, altrimenti un profilo in su); dalla CPU, dopo un guasto di device,
      direttamente al profilo che c'era, con tutti i device offerti di nuovo.
    - visibilità: `GET /sdcpp/v1/health` ha i campi nuovi `device`,
      `cpu_modules`, `fallback_devices` e i contatori `retries` e
      `device_switches` (nessun campo esistente cambia); `degraded` anche su un
      device diverso dal primo; il log all'avvio scrive l'ordine dei device di
      riserva, il device in uso e, se la CPU fa parte del lavoro, quali moduli;
      ogni passaggio scrive `trying profile … on <device> instead of profile …`.

    Test: `test/profile_test.cpp` (74 controlli) e
    `test/server_recovery_test.cpp` (234 controlli, con libreria, elenco dei
    device e orologio simulati), con sette mutazioni del codice sul percorso del
    guasto di device, tutte rilevate; il test del guardiano passa anche con
    AddressSanitizer, UBSan e ThreadSanitizer. Contro un vero `sd-server` su CPU
    con il modello sintetico passano `test/server_cancel_e2e.py` (35 controlli) e
    una prova a mano del catalogo (15 controlli, non nel repository); con 2400
    MiB di spazio di indirizzi una richiesta 384×384 scende da `max` a
    `lite-disk` (3 discese, 3 ricaricamenti) come prima, e `/health` riporta i
    campi nuovi (`device: auto`, `cpu_modules: []`, `fallback_devices: []`).
    **Non provato**: una GPU reale (nessun
    guasto vero del driver), più GPU, la GPU integrata come riserva, Windows; dove
    finiscono i pesi di un modello grande su una GPU con meno memoria lo decide
    l'auto-fit al ricaricamento, non il server. Non fatto di proposito (seconda
    fase): usare la GPU integrata come aiuto per encoder di testo e VAE, dividere
    il lavoro fra GPU e CPU, riprendere un job a metà dopo un guasto.
25. **Il motore DGL di leejet** — la sincronizzazione con upstream fino a
    `79dc7ca`, in tre parti, porta il Diffusion Graph Language (#2396): ogni
    generazione diventa un programma DGL e i pesi si caricano alla prima
    generazione, non più in `sd_ctx_create()`. Le vecchie `src/pipeline/` e
    `src/stable-diffusion.cpp` non ci sono più; le aggiunte del fork passano
    nel nuovo motore:
    - ripiego sulla CPU: `ModelRuntime::configure_backends()`
      (`src/dgl/models/model_runtime.cpp`) passa alla CPU, con un avviso,
      quando il backend di un modulo non si inizializza;
      `disable_backend_fallback` (opzione del contesto e del contesto DGL) lo
      impedisce;
    - memory guard: chiave `memory_guard` del contesto DGL, applicata al
      `ModelManager` del contesto; `ModelManager::ResourceHandle`, il gestore
      che i modelli usano davvero, inoltra i controlli del guardiano e la
      sospensione del prefetch;
    - `--layer-split-fill` vale dalla creazione del contesto; con l'auto-fit,
      più di una GPU e nessun `--backend`, il pianificatore di `--multi-gpu`
      sceglie su quale GPU gira ogni modulo (`planned_backend_spec()` in
      `src/api/generation_program.cpp`), e il piano di esecuzione di upstream
      decide dove stanno i pesi, fase per fase;
    - la sonda della parametrizzazione di SD2 non interrompe più il processo
      quando il suo calcolo fallisce;
    - codici d'errore: un caricamento fallito senza una causa più precisa è
      `model_file`; `sd_ctx_set_model_options*()` registra il codice come le
      altre chiamate.

    `sd-server`: il custode del contesto resta il proprietario del contesto.
    Le richieste scelgono il modello come in upstream (`recipe` e `models` nel
    corpo); il cambio passa da `ContextKeeper::load()`, quindi scala dei
    profili e recupero valgono anche per il modello scelto così. Un mutex
    serializza cambi di modello, generazioni e script DGL; uno script DGL usa
    il contesto del custode, o un contesto temporaneo quando nessun modello è
    caricato (`ContextKeeper::with_context()`); il rilascio dei pesi inattivi
    (`--weight-staging-ttl`, `--weight-residency-ttl`) non aspetta una
    generazione in corso (`try_with_context()`); ogni contesto creato dal
    custode riceve la politica di accesso ai file del server. Restano
    `/sdcpp/v1/models/load` e `/unload`, `/sdcpp/v1/health` e `/resources`.
    `/sdcpp/v1/upscale` e ADetailer lato server non ci sono più, come in
    upstream: si fanno con uno script DGL (per l'upscale
    `dgl-templates/esrgan/realesrgan-x4plus-anime-6b-upscale.dgl`).
    `/sdapi/v1/interrupt` (upstream, #2349) ferma la generazione A1111 in
    corso attraverso il gettone di annullamento del custode, quindi solo
    quella.

    Test, su una build per CPU: i nove programmi di `test/` passano;
    `server_recovery_test` anche otto volte di fila e due volte con
    ThreadSanitizer, senza avvisi, e i suoi controlli nuovi su
    `with_context()` e `try_with_context()` falliscono se quei comportamenti
    si rompono. Il controllo «mai due generazioni insieme», che falliva ogni
    tanto, non dipende più dal carico della macchina: con la CPU occupata il
    thread degli stop annullava tutti i 160 job prima che ne partisse uno, e
    il conteggio restava a zero; ora gli stop raggiungono un job su cinque, e
    il controllo resta rosso se `run()` perde il suo lucchetto. Con un modello SD 1.5 sintetico (pesi casuali, 2 GiB)
    `sd-cli` genera; `--backend vulkan0` ripiega sulla CPU e con
    `--disable-backend-fallback` fallisce come `backend`;
    `test/server_cancel_e2e.py` passa i suoi 35 controlli contro un vero
    `sd-server` (ora con 100 passi, il massimo che il server accetta); una
    prova a mano del server (22 controlli, non nel repository:
    server senza modello, script DGL con e senza modello, `models/load` e
    `unload`, un job che sceglie il suo modello, `/sdapi/v1/interrupt`, il
    rilascio dei pesi inattivi, log senza errori) passa; l'esempio C della
    sezione 3.2 si compila senza avvisi e genera. **Non provato**: una GPU
    reale, più GPU (la scelta dei device di `planned_backend_spec()` non è
    coperta da nessun test: servono almeno due GPU; il pianificatore in sé ha
    i suoi test con GPU simulate), Windows.

    La sincronizzazione successiva, fino a `52491bd`, porta sei commit di
    upstream (#2418, #2419, #2420, #2367, #2410, #2423):
    - accesso al server: `SDHttpServer` di upstream
      (`examples/server/server_access.{h,cpp}`) prende il posto del controllo
      di chiave e CORS del fork (voce 9). Le chiavi possono essere più di una
      (virgole, o `--api-key` ripetuto) o stare in un file
      (`--api-key-file`); `GET /` e `OPTIONS` non chiedono la chiave. Cambia
      il default delle origini: prima il server rifletteva ogni `Origin` con
      le credenziali, ora accetta solo la propria origine e risponde `403`
      alle pagine di altre origini e a un `Host` che non è `localhost`,
      l'indirizzo di ascolto o un indirizzo IP (sezione 5). Non cambia niente
      per i programmi che non mandano un'origine, come Aletheia (chiama il
      motore dal processo principale di Electron), `termico.py` e gli script
      del fork;
    - job DGL: si seguono con `GET /sdcpp/v1/jobs/{id}` e si fermano con
      `POST /sdcpp/v1/jobs/{id}/cancel`, anche con `?wait=`, come i job di
      immagini; `GET /sdcpp/v1/dgl/jobs/{id}` e `.../outputs/{index}` non ci
      sono più. In upstream lo stop raggiunge l'unico contesto del server;
      qui lo script gira sul contesto del custode, o su uno temporaneo
      (`ContextKeeper::with_context()`), quindi `execute_dgl_job()` avvia il
      `JobCancellationMonitor` dentro `with_context()`, con un'azione che
      chiama `sd_dgl_ctx_cancel()` proprio su quel contesto. Il job riporta
      l'avanzamento in `progress`, e lo mostra anche sulla console: la guardia
      del job registra il suo callback con `console_progress` attivo. Uno
      script che esaurisce la
      memoria finisce con il codice `out_of_memory`; dove il motore sa quale
      memoria mancava, il messaggio lo dice. Uno script legge i modelli solo
      dalle cartelle dei modelli (`--model-dir`), non il file dato con `-m`,
      come in upstream;
    - `GET /sdcpp/v1/view` serve alla pagina del server immagini e video di
      `input/`, `output/` e `assets/` (`--no-media-view` lo spegne);
    - libreria: ClipProj di MiniMax H3 senza MLP, tagli della cache KV di
      RelayVSR corretti, buffer riutilizzabili dei backend liberati anche
      dopo il rilascio dei pesi inattivi. `ensure_compute_backend_capacity()`
      riceve dove scrivere il motivo di un esaurimento della memoria, e
      `test/memory_guard_engine_test.cpp` segue la nuova firma.

    Test, su una build per CPU: i nove programmi di `test/` passano;
    `test/server_cancel_e2e.py` ora ferma anche i job DGL e passa i suoi 46
    controlli (i 35 di prima e 11 sui job DGL) con il modello sintetico; con
    un server in cui lo stop non arriva allo script, due di quei controlli
    falliscono. Una prova a mano dell'accesso (31 controlli, non nel
    repository: chiavi, file delle chiavi, origini, `Host` estraneo,
    `GET /`, preflight, `/sdcpp/v1/view`, opzioni sbagliate) e la prova a
    mano del server (22 controlli, ora con il `poll_url` dei job DGL)
    passano; passano anche `test/security_smoke.sh` (19 controlli),
    `test/termico_test.py` (127) e `test/agenti_guardiano_test.py` (66
    controlli senza server; 91 con un vero server, una volta portati a 100 i
    passi dei suoi job, come fa la correzione che sta su `fix_to_claude`); il
    catalogo dei built-in DGL è aggiornato. **Non provato**: una GPU reale,
    uno script che esaurisce la memoria, Windows (`routes_media.cpp` ha un
    ramo proprio per Windows), un proxy inverso davanti al server.

    La sincronizzazione successiva, fino a `9d2e331`, porta 49 commit di
    upstream (dal 26 novembre al 3 dicembre 2026). Quello che tocca il fork:
    - residenza dei pesi (#2470): i pesi si caricano sul device dove gira il
      modulo e, quando la memoria finisce mentre il programma gira, scendono
      in RAM e poi su disco; prima il piano di esecuzione decideva all'inizio
      dove tenerli, e ora sposta solo moduli interi su un'altra GPU. Le
      regole del fork passano nel sistema nuovo: il memory guard in
      `ExecutionEngine::ensure_capacity()`, sopra il piano di recupero di
      upstream (`plan_reclaim()`), e nella scelta di dividere un grafo in
      segmenti (`GraphExecution::fits()`), dove sulla CPU decide da solo come
      prima; i budget delle GPU del piano arrivano da `gpu_device_budgets()`,
      costruito sull'elenco dei device del fork, quindi con le quote della
      salute dei device e senza le voci in ombra; la quota della RAM vale
      anche per i pesi che si caricano mentre il programma gira
      (`fits_host_capacity()`); un modulo che deve leggere i pesi dal disco
      (`--params-backend disk`, i profili `lite-disk` e successivi) è
      rifiutato con `out_of_memory` quando il disco è escluso, ora in
      `ModelManager`, dove i pesi prendono la residenza su disco. Non coperti:
      i pesi che il sistema nuovo rilascia sul file del modello quando la
      memoria finisce si rileggono da lì anche con il disco escluso;
    - schede viste da due backend: una scheda si riconosce anche da una voce
      Vulkan senza id PCI, quando un solo device CUDA ha lo stesso nome
      (`physical_device_key()`, #2478); il pianificatore di `--multi-gpu` usa
      la stessa regola per le voci in ombra. Il suo piano stampato indica
      ancora dove andrebbero i pesi, ma ora è solo una stima: li sposta il
      motore mentre il programma gira;
    - `--weight-staging-ttl` e `sd_dgl_ctx_release_staging()` non ci sono più,
      come in upstream: il server rifiuta l'opzione (Aletheia non la usa) e
      il rilascio dei pesi inattivi scarica solo i modelli;
    - script DGL nel server: scaricano da soli i modelli dichiarati con
      `# model-source:` solo con `--autodl on` (spento di default), e solo
      per le richieste con la chiave API o dalla stessa macchina con la
      stessa origine (#2490); il download avviene prima che lo script prenda
      il contesto del custode, e lo stop del job lo interrompe. Uno script
      legge ora anche i file dati all'avvio (`-m`, `--lora-model-dir`,
      `--hires-upscalers-dir`, #2466), e il server scrive dove dice
      `--output-dir` (#2442, #2444);
    - video di controllo nei job `vid_gen` (#2447): il numero di fotogrammi
      dipende dal modello, quindi il file si decodifica con il contesto del
      custode, alla consegna del job se il custode è libero (un file
      illeggibile dà `400`, come in upstream), altrimenti quando il job parte
      (il job finisce `failed`);
    - API C di upstream che cambiano: `sd_dgl_input_t` al posto di
      `sd_dgl_tensor_input_t`, `sd_read_metadata()` e
      `sd_get_metadata_chunk()` tolte, nuove `sd_video_decode()`,
      `sd_device_memory()` e `sd_ctx_get_video_frame_count()`; chi usa il
      server via HTTP, come Aletheia, non è toccato;
    - libreria: layer lineari in INT8 per i pesi Q8_0, Q4, Q5 e K-quant
      (#2445, #2452, #2454), crash del decoder VAE a 2048×2048 e oltre su
      CUDA corretto (#2492), la conversione lascia non quantizzati i pesi di
      una riga sola (#2500), Kandinsky ImageSR 2.0 e Nucleus-Image;
      `examples/common/media_metadata.*` non c'è più (#2480), e le righe di
      compilazione nelle intestazioni dei test lo tolgono.

    Test, su una build per CPU: libreria, `sd-cli` e `sd-server` si
    compilano senza avvisi nei file del fork; i dodici programmi di `test/`
    passano (809 controlli, con `test/run_unit_tests.sh`, lo stesso script
    della CI del fork), e `memory_guard_engine_test` ne fa fallire
    tre su cinque se dal ciclo di `ensure_capacity()` si toglie il memory
    guard; con il modello sintetico passano `test/server_cancel_e2e.py` (46
    controlli), `test/server_guardian_e2e.py` (70) e
    `test/agenti_guardiano_test.py` con un vero server (91), poi
    `test/termico_test.py` (161) e `test/security_smoke.sh` (19); il
    catalogo dei built-in DGL è aggiornato. Prove a mano, non nel repository:
    l'accesso (31 controlli) e il server (22, con il rilascio dei pesi
    inattivi) passano; con `--params-backend disk` e il disco escluso un job
    finisce `out_of_memory` e il log dice perché, e torna a funzionare quando
    il segnale si ritira (6 controlli); sulla CPU, con 3,3 GiB di RAM tenuti
    da un altro processo e `--memory-guard 60`, la UNet gira in 22 segmenti
    come prima della sincronizzazione, e l'immagine è identica pixel per
    pixel a quella senza memory guard e a quella della build precedente; il
    server rifiuta `--weight-staging-ttl`. **Non provato**: una GPU reale (il
    sistema nuovo dei pesi, il memory guard su GPU, il piano che sposta
    moduli fra GPU, `--multi-gpu`), Windows, i download automatici, un video
    di controllo con un modello video.

    Dopo il merge le build CUDA di master si fermavano in
    `sd_device_memory()`, che upstream ha scritto chiamando direttamente il
    driver NVIDIA (`cuCtxGetCurrent()` e `cuCtxSetCurrent()`). Nel fork il
    driver si carica solo quando serve (`src/core/cuda_driver.cpp`), così la
    libreria parte anche senza driver NVIDIA: ora anche quelle due chiamate
    passano da lì. La build per CPU usata per le sincronizzazioni non compila
    il codice CUDA, quindi alla prossima conviene cercare chiamate dirette al
    driver (`cu` seguito da una maiuscola) fuori da `cuda_driver.cpp`, e
    aspettare il job CUDA della CI prima di unire la PR.

    La sincronizzazione successiva, fino a `5fdf590`, porta cinque commit di
    upstream (3 e 4 dicembre 2026). Quello che tocca il fork:
    - lettura in anticipo dei pesi su disco (#2505): nell'esecuzione a
      segmenti, mentre un segmento calcola, il motore legge dal file del
      modello una parte dei pesi del segmento successivo (fino a 256 MiB,
      nella RAM che il budget dei pesi lascia libera); con memoria host
      bloccata e spazio sulla GPU li carica subito sul device. Nel fork
      questa lettura passa dagli stessi controlli della RAM
      (`fits_host_capacity()`, quindi con la quota della salute dei device)
      e resta spenta quando il memory guard sospende il prefetch
      (`prefetch_enabled()`). `ModelLoader::load_tensors()` non entra più nel
      ciclo di attesa quando non stampa l'avanzamento (upstream); quando lo
      stampa controlla la fine ogni millisecondo, come prima (fork).
      L'interfaccia `DeviceResidencyManager` cambia: `prefetch_params()` non
      c'è più e `prepare_prefetch_params()` riceve le informazioni di
      residenza; il gestore finto di `test/memory_guard_engine_test.cpp` la
      segue;
    - input con nome per gli script DGL del server (#2508):
      `POST /sdcpp/v1/dgl/jobs` accetta `inputs`, stringhe o byte in Base64,
      uno per ogni parametro di `fn main(...)`, e controlla script e input
      prima di mettere il job in coda (`sd_dgl_check_inputs()`, nuova
      nell'API C). Una richiesta senza `inputs` per uno script senza
      parametri funziona come prima; uno script che non compila, o a cui
      manca un input, ora riceve `400` alla consegna invece di diventare un
      job `failed`. Nel fork il guardiano risponde per primo (`503` a server
      fermo) e il job usa il contesto del custode come prima; il controllo
      con `sd_dgl_check()` prima dei download non c'è più, perché lo script
      è già stato controllato con i suoi input alla consegna;
    - PuLID (#2506): l'embedding dell'identità è un file `.npy` letto con
      `tensor::load`; `pulid::load_embedding` e il formato `.pulidembd` non
      ci sono più (`docs/models/pulid.md` spiega come convertire un file
      vecchio con un eseguibile precedente). Il fork non li usava;
    - LoKR (#2507): un LoKR applicato a un layer lineare tiene le dimensioni
      di batch dell'input, che prima finivano appiattite in due dimensioni;
    - CI macOS (`deb32ba`): è la stessa correzione che il fork ha già preso
      con la PR #30, quindi `build.yml` si unisce senza conflitti.

    I file che upstream cambia non contengono chiamate dirette al driver
    NVIDIA né blocchi `SD_USE_CUDA`, quindi la build CUDA non ha codice nuovo
    che la build per CPU non compila.

    Test, su una build per CPU: libreria, `sd-cli` e `sd-server` si
    compilano senza avvisi nei file del fork; i dodici programmi di `test/`
    passano (809 controlli, con `test/run_unit_tests.sh`), e
    `memory_guard_engine_test` ne fa ancora fallire tre su cinque se dal
    ciclo di `ensure_capacity()` si toglie il memory guard; con il modello
    sintetico passano `test/server_cancel_e2e.py` (46 controlli),
    `test/server_guardian_e2e.py` (70) e `test/agenti_guardiano_test.py` con
    un vero server (91), poi `test/termico_test.py` (161) e
    `test/security_smoke.sh` (19); il catalogo dei built-in DGL è
    aggiornato. Prove a mano, non nel repository: gli input con nome su un
    vero server (16 controlli: input di testo e di byte, script senza
    parametri, `400` alla consegna, errore durante l'esecuzione riportato
    nel job, job in coda annullato); con `--params-backend disk` e il disco
    escluso un job finisce `out_of_memory` e torna a funzionare quando il
    segnale si ritira (6); sulla CPU, con 3,3 GiB di RAM tenuti da un altro
    processo e `--memory-guard 60`, la UNet gira in 22 segmenti come prima
    della sincronizzazione, e le immagini sono identiche pixel per pixel a
    quelle della build precedente, con e senza memory guard. **Non
    provato**: una GPU reale (la lettura in anticipo che carica i pesi sulla
    GPU), Windows, macOS, un modello PuLID o LoKR.

    La sincronizzazione successiva, fino a `f036d77`, porta otto commit di
    upstream (4 e 5 dicembre 2026) e sposta il sottomodulo `ggml` su
    `5db9ef6`, che corregge solo SYCL. Quello che tocca il fork:
    - controlli di memoria indicativi (#2519): una stima della memoria
      libera, sulla GPU o in RAM, non basta più a rifiutare un'allocazione
      che i limiti configurati permettono (`--max-vram`, `max_ram` e i
      budget): il motore avvisa e prova ad allocare, e conta come errore solo
      un'allocazione che fallisce davvero. Lo split su più GPU pianifica sulla
      memoria libera di ogni device e, se non basta per tutti i blocchi, sulla
      memoria totale; restano rigidi solo i limiti configurati. Nel fork le
      quote della salute dei device valgono su tutte e tre le capacità, limiti
      configurati compresi, quindi un device sotto sforzo offre la sua quota e
      uno escluso non riceve blocchi. Il memory guard resta un obiettivo, come
      prima; la quota della RAM abbassa ancora la stima, quindi oltre la quota
      il motore ora avvisa e prova ad allocare invece di rifiutare; gli errori
      di allocazione dei pesi tengono il codice `SD_ERROR_OUT_OF_MEMORY`.
      `available_ram_bytes()` e `available_commit_bytes()` diventano
      `available_host_memory()`, e i tre punti del fork che le usavano (il
      pianificatore, la lettura della memoria di sistema e il campione di RAM
      del memory guard) danno gli stessi valori di prima. La richiesta "che
      non ci sta" di `test/memory_guard_engine_test.cpp` mancava solo la
      stima del device, e ora proseguirebbe: adesso supera anche il budget e
      fallisce ancora, e un controllo nuovo copre la richiesta a cui manca
      solo la stima;
    - `sd-cli` mostra le anteprime anche in modalità DGL (`--preview on`,
      #2503);
    - HIP passa la convrot W4A4 dal percorso INT8 comune (#2516);
    - correzioni: normalizzazione dell'ingresso di wav2vec2 solo quando il
      modello la chiede (#2518), dichiarazioni WebP con WebM spento (#2521),
      CFG a batch su SYCL (#2522), fallback del prodotto INT8 solo per le
      chiamate BLAS che ne hanno bisogno (#2524), nomi dei checkpoint di
      Nucleus-Image nei documenti (#2511).

    Test, su una build per CPU: libreria, `sd-cli` e `sd-server` si
    compilano senza avvisi nei file del fork; i dodici programmi di `test/`
    passano (810 controlli); `memory_guard_engine_test` fa fallire tre
    controlli su sei se dal ciclo di `ensure_capacity()` si toglie il memory
    guard, e quello nuovo se si toglie il proseguimento indicativo di
    upstream; con il modello sintetico passano `test/server_cancel_e2e.py`
    (46 controlli), `test/server_guardian_e2e.py` (70),
    `test/agenti_guardiano_test.py` con un vero server (91),
    `test/termico_test.py` (161) e `test/security_smoke.sh` (19); il
    catalogo dei built-in DGL è aggiornato. Prove a mano, non nel
    repository: gli input con nome su un vero server (16 controlli), il disco
    escluso (6), e sulla CPU, con 3,3 GiB di RAM tenuti da un altro processo
    e `--memory-guard 60`, la UNet gira in 22 segmenti come con la
    sincronizzazione precedente e le immagini sono identiche pixel per pixel,
    con e senza memory guard. **Non provato**: una GPU reale, quindi
    nemmeno lo split su più GPU, e SYCL; le build CUDA, ROCm, Windows e macOS
    le fa la CI della PR verso master.

    La sincronizzazione successiva, fino a `6f3aac6`, porta quattro commit di
    upstream (5 e 6 dicembre 2026). Quello che tocca il fork:
    - un solo callback di avanzamento per contesto (#2531):
      `sd_ctx_set_progress_callback()` prende il posto di
      `sd_set_progress_callback()`, `sd_set_preview_callback()`,
      `sd_set_generation_progress_callback()` e `sd_get_preview_info()`, che
      non ci sono più, e porta anche le anteprime, i dati del campionamento e
      del caricamento (`stage_data`) e `console_progress`, che non è più
      un'opzione di `sd_dgl_ctx_set()`. L'accesso ai file impostato sul
      contesto vale anche per gli script del suo contesto DGL, quindi il
      server registra una regola sola, quella viva, che si scrive solo
      all'avvio. I job del server passano ancora dal custode (recupero, VAE a
      tasselli, codici d'errore), con la guardia nuova di upstream sul
      contesto del tentativo; così anche gli script DGL, che usavano una
      guardia tolta da upstream. Se la registrazione fallisce, il tentativo
      finisce con il suo codice (`busy` o argomento non valido), che non avvia
      un recupero. Il server non imposta più `console_progress` su ogni
      contesto nuovo: lo chiede la guardia di ogni job;
    - l'output della console passa da un solo thread (#2535): log e barre non
      si mescolano più, i callback dei log girano su quel thread e
      `sd_set_log_callback()` aspetta l'output in coda. I motivi degli errori
      del fork (`sd::last_error`) si tengono per thread, quindi si annotano
      in `log_printf()` e nel callback dei log di ggml, nel thread che
      scrive, prima della coda; `test/api_robustness.cpp` controlla che
      l'errore di un modello mancante nomini il file anche con un callback
      dei log registrato;
    - i tempi delle operazioni dei modelli in un punto solo (#2532) e un
      include per le build senza header precompilato.

    Test, su una build per CPU: libreria, `sd-cli` e `sd-server` si
    compilano senza errori né avvisi fuori da ggml, e le righe toccate
    dall'unione passano clang-format 18; i dodici programmi di `test/`
    passano (811 controlli, con `test/run_unit_tests.sh`), e se l'annotazione
    del motivo si sposta sul thread di output i due controlli dell'errore
    del modello mancante di `api_robustness` falliscono; con il modello
    sintetico passano `test/server_cancel_e2e.py` (46 controlli),
    `test/server_guardian_e2e.py` (70) e `test/agenti_guardiano_test.py`
    con un vero server (91), poi `test/termico_test.py` (161) e
    `test/security_smoke.sh` (19); il catalogo dei built-in DGL è
    aggiornato. Prova a mano, non nel repository: un job con anteprime
    `proj` a ogni passo ne riceve 16 su 16 (PNG, passata 1), e la barra di
    avanzamento resta sulla console del server. **Non provato**: una GPU
    reale, e le build CUDA, ROCm, Windows e macOS, che fa la CI della PR
    verso master.

    La sincronizzazione successiva, fino a `825c96f`, porta tre commit di
    upstream del 6 dicembre 2026:
    - `--max-ram` passa dalle opzioni dei soli script DGL a quelle comuni di
      `sd-cli` e `sd-server` (#2538): un tetto in GiB alla RAM dei pesi
      gestiti, che arriva a ogni contesto creato con `to_context_opt()`,
      anche a quelli che il custode ricrea; accanto c'è `--profile` del
      fork, che non lo tocca. Il messaggio di `sd_ctx_create` fallito
      diventa un errore e tiene il motivo del fork;
    - `sd_set_log_callback()` prende un terzo argomento (#2539): con `true` i
      callback dei log girano sul thread di output, con `false` nel thread
      che scrive. `sd-cli` e `sd-server` restano sul thread di output;
      l'annotazione del motivo degli errori sta in `log_printf()`, prima di
      tutte e due le strade. I test del fork che registrano un callback
      passano il terzo argomento: `api_robustness` usa il thread di output,
      che è il caso che controlla. Nuovo anche
      `sd_upscaler_set_progress_callback()`;
    - meno memoria di lavoro per MiniMax H3 a segmenti (#2537).

    Test, su una build per CPU: libreria, `sd-cli` e `sd-server` si
    compilano senza errori né avvisi fuori da ggml, e le righe toccate
    dall'unione passano clang-format 18; i dodici programmi di `test/`
    passano (811 controlli), e se l'annotazione del motivo passa nella
    consegna al callback i due controlli dell'errore del modello mancante
    di `api_robustness` falliscono; con il modello sintetico passano di
    nuovo i cinque test e2e (46, 70, 91, 161 e 19 controlli), e il
    catalogo dei built-in DGL è aggiornato. Prova a mano: le anteprime
    `proj` di un job arrivano tutte e 16, e la barra di avanzamento resta
    sulla console del server. **Non provato**: una GPU reale, e le build
    CUDA, ROCm, Windows e macOS, che fa la CI della PR verso master.

    La sincronizzazione successiva, fino a `da1c031`, porta un commit di
    upstream del 7 dicembre 2026: MiniMax H3 usa meno VRAM con una
    suddivisione adattiva dei token (#2541). Quando il device non ha memoria
    per il grafo intero, `GGMLRunner::compute_with_token_tiles()` lo calcola
    a blocchi di righe di token, più piccoli dopo ogni allocazione fallita,
    e ricorda la misura che ha funzionato; sulla CPU, con più device o senza
    il calcolo a segmenti calcola il grafo intero come prima. Per
    distinguere un device pieno dagli altri errori, le funzioni di
    allocazione rendono `sd::AllocStatus` invece di `bool`:
    `prepare_params()` e `ensure_compute_backend_capacity()` restano come
    involucri, e i gestori di residenza implementano
    `prepare_params_status()` e `reserve_compute_backend_capacity()`. Nel
    motore di esecuzione la memory guard del fork resta com'era:
    `ensure_capacity()` rende `AllocStatus::Success` solo quando la
    richiesta ci sta e la soglia è rispettata, e una richiesta che ci sta
    ma resta sopra la soglia gira lo stesso. Il calcolo a segmenti usa la
    nuova `can_segment_graph()` di upstream, che fa lo stesso controllo del
    fork, e tiene i segmenti del fork sulla CPU quando i pesi arrivano dal
    disco. Il gestore finto di `test/memory_guard_engine_test.cpp` segue le
    funzioni nuove.

    Test, su una build per CPU: libreria, `sd-cli` e `sd-server` si
    compilano senza errori né avvisi, e le righe toccate dall'unione passano
    clang-format 18; i dodici programmi di `test/` passano (811 controlli),
    e se il primo controllo di `ensure_capacity()` ignora la soglia due
    controlli di `memory_guard_engine_test` falliscono; con il modello
    sintetico passano i cinque test e2e (46, 70, 91, 161 e 19 controlli), e
    il catalogo dei built-in DGL è aggiornato. Senza l'header precompilato
    i sorgenti della libreria superano il controllo della sintassi, tranne
    `src/api/generation_program.cpp`, corretto a parte su `fix_to_claude`
    (voce 28). **Non provato**: una GPU reale, quindi la suddivisione dei
    token di MiniMax H3, e le build CUDA, ROCm, Windows e macOS, che fa la
    CI della PR verso master.

    La sincronizzazione successiva, fino a `baf0da0`, porta tre commit di
    upstream dell'8 dicembre 2026. Il più grande aggiunge l'attenzione INT8
    per CUDA e un'opzione sola per scegliere l'attenzione (#2547):
    `--attn-type` accetta `auto`, `flash`, `sage`, `int8` (o `i8`) e `off`,
    anche modulo per modulo (`auto,te=off,vae=flash`); `sage` e `int8`
    valgono solo per il modello di diffusione, con CUDA. `--flash-attn` e
    `--sage-attn` ora si sommano a `--attn-type`, `--fa` e `--diffusion-fa`
    funzionano ancora con un avviso, e i loader DGL prendono `attn_type`
    accanto a `flash_attn_mode` e `sage_attn`. Gli altri due sono per Metal:
    la flash attention accesa in modalità `auto` (#2550) e nuovi kernel
    IM2COL e di copia (#2551). Nei conflitti `SDContextParams` tiene
    `apply_device_health_option()` del fork accanto ad `append_attn_type()`
    di upstream, e `DiT` tiene `check_v_parameterization_for_sd2()` del
    fork, che distingue un controllo fallito da eps, accanto a
    `check_quantized_attention()`, che prende il posto di
    `set_sage_attention_enabled()`. Il `LEGGIMI.txt` del pacchetto Windows
    CUDA e Vulkan ora indica `--attn-type` invece di `--flash-attn`.

    Test, su una build per CPU: libreria, `sd-cli` e `sd-server` si
    compilano senza errori né avvisi, e le righe toccate dall'unione passano
    clang-format 18; i dodici programmi di `test/` passano (811 controlli),
    e anche il test del pacchetto Windows (23 controlli); con il modello
    sintetico `sd-cli` genera con `--attn-type auto,te=off` e
    `--memory-guard 90`, con `--attn-type int8` sulla CPU si ferma e il
    messaggio di upstream arriva nella ragione dell'errore, e con
    `--diffusion-fa` genera e avvisa; passano i cinque test e2e (46, 70,
    91, 161 e 19 controlli), il catalogo dei built-in DGL è aggiornato e
    senza l'header precompilato tutti i 233 sorgenti della libreria
    superano il controllo della sintassi. **Non provato**: una GPU reale,
    quindi l'attenzione INT8 e SageAttention su CUDA e i kernel Metal, e le
    build CUDA, ROCm, Windows e macOS, che fa la CI della PR verso master.

    La sincronizzazione successiva, fino a `9e2415c`, porta quindici commit
    di upstream dal 9 all'11 dicembre 2026. Il più grande legge in anticipo
    i pesi di più segmenti del grafo (#2553) e per farlo sposta la residenza
    dei pesi dal `ModelManager` a `sd::weights::Residency`
    (`src/weights/residency*.cpp`, con `prefetcher.*` e `prefetch_job.*`):
    il ciclo che fa posto sul device, `ExecutionEngine::ensure_capacity()`,
    diventa `Residency::reserve_device_capacity()`, l'interfaccia
    `DeviceResidencyManager` passa in `src/weights/` e dà la residenza con
    `residency()`, e le funzioni di memoria dell'auto-fit vanno in
    `src/weights/memory_budget.{h,cpp}`. La memory guard del fork, che
    stava nel motore di esecuzione e nel `ModelManager`, è rifatta dentro la
    residenza, in `src/weights/residency_memory_guard.cpp`, con lo stesso
    comportamento: `reserve_device_capacity()` libera pesi finché la
    richiesta ci sta e l'uso è sotto la soglia, e una richiesta che ci sta
    gira anche quando la soglia resta irraggiungibile, con un avviso e un
    segnale alla salute dei device; `fits_compute_backend_capacity()` manda
    a segmenti un grafo oltre la soglia, e sulla CPU decide solo la memory
    guard, contando i pesi che il grafo deve ancora leggere dal disco; il
    prefetch resta spento mentre una GPU è oltre la soglia, e sulla CPU i
    segmenti servono solo con i pesi su disco. I passi di capacità e della
    memory guard sono virtuali: `test/memory_guard_engine_test.cpp` li
    simula su una `Residency` vera invece che su un gestore finto, e tre
    controlli nuovi provano la memory guard vera sulla CPU. Passano nella
    residenza anche la quota di RAM che la salute dei device lascia ai pesi
    e il codice `SD_ERROR_OUT_OF_MEMORY` sugli errori di allocazione dei
    pesi; i controlli del disco escluso restano nel `ModelManager`. Upstream
    ha spostato le funzioni di memoria dell'auto-fit come erano nel suo
    `backend_fit`, ma quelle del fork sono diverse (la stessa scheda vista
    da due backend conta una volta, le GPU integrate vengono per ultime, la
    salute dei device toglie o riduce un device): `memory_budget.cpp`
    richiama quelle di `src/core/backend_fit.cpp`, che prende `HostMemory`
    e `available_host_memory()` da `memory_budget.h`.

    Gli altri commit:
    - `sd-server` ascolta anche su un socket Unix, dato come percorso che
      finisce in `.sock` (#2540); nel conflitto `main.cpp` tiene il
      messaggio del fork quando l'indirizzo non si può usare, il blocco che
      chiude il server senza cadere quando i suoi thread non partono e la
      fermata del guardiano all'uscita;
    - `--attn-type sol`: Sol-Attn di CUDA nel modello di diffusione, dalle
      schede SM80 in poi, con la flash attention dove non c'è (#2558); il
      `LEGGIMI.txt` del pacchetto Windows CUDA e Vulkan lo elenca;
    - i modi di applicazione delle LoRA si chiamano `merge` e `forward`
      (#2559); `immediately` e `at_runtime` restano come alias deprecati;
    - Ideogram 4.6 dev (#2565) e FastWan 2.2 TI2V (#2544), gli
      aggiornamenti piccoli che restano nelle unioni LoRA INT8 immediate
      (#2557) e i kernel RoPE per Metal (#2552);
    - script DGL già pronti nell'interfaccia web, presi da `dgl-templates/`,
      dove passano gli esempi di `docs/dgl/`, script in sottocartelle,
      moduli e uscite numerate (#2561, #2577); `test/server_guardian_e2e.py`
      e il richiamo allo script di upscale in questa guida seguono lo
      spostamento;
    - CI: zip Linux su ubuntu-24.04 (#2562), licenze nel pacchetto ROCm per
      Windows (#2569), RPATH portabile nel pacchetto ROCm per Linux
      (#2570), estensioni Metal su macOS, `ggml.h` in `backend_fit.h` per
      SYCL.

    Corretti nell'unione: `src/name_conversion.cpp` usa `std::set` senza
    `#include <set>` (dal commit di Ideogram 4.6), che solo l'header
    precompilato forniva; `src/api/generation_program.cpp` prende il nuovo
    nome `sd::MaxVramAssignment`.

    Test, su una build per CPU: libreria, `sd-cli` e `sd-server` si
    compilano senza errori né avvisi, e le righe toccate dall'unione passano
    clang-format 18; i dodici programmi di `test/` passano (814 controlli,
    tre in più per la memory guard vera), e quattro mutazioni della memory
    guard fanno fallire ognuna da uno a tre controlli di
    `memory_guard_engine_test`: il primo controllo di
    `reserve_device_capacity()` che ignora la soglia, nessun avviso quando
    la soglia resta irraggiungibile, la RAM sotto pressione che sospende il
    prefetch e la CPU che sceglie i segmenti senza la memory guard. Con il
    modello sintetico passano i cinque test e2e (46, 70, 91, 161 e 19
    controlli) e il test del pacchetto Windows (23); il catalogo dei
    built-in DGL è aggiornato, e senza l'header precompilato tutti i 244
    sorgenti della libreria superano il controllo della sintassi. Prove a
    mano: sulla CPU, con 3,3 GiB di RAM tenuti da un altro processo e
    `--memory-guard 60`, la UNet gira in 22 segmenti con lo stesso picco di
    prima (12,65 MB), e le immagini sono identiche pixel per pixel a quelle
    senza memory guard e a quelle della build della sincronizzazione 8;
    alternate due volte nelle stesse condizioni, la build nuova e quella di
    prima di questa sincronizzazione (`8392c06`) danno le stesse immagini
    negli stessi tempi (circa 8 s di campionamento con la memory guard, 7 s
    senza);
    `sd-server` su un socket Unix risponde a `/sdcpp/v1/health` e toglie il
    socket quando si ferma, e con un percorso inutilizzabile esce con il
    messaggio del fork; `sd-cli` genera con `--attn-type sol` (sulla CPU
    usa flash), `--memory-guard 90` e `--lora-apply-mode merge`. **Non
    provato**: una GPU reale (la memory guard su GPU insieme alla lettura in
    anticipo di più segmenti, Sol-Attn), e le build CUDA, ROCm, Windows e
    macOS, che fa la CI della PR verso master.

    La sincronizzazione 14, fino a `af25402`, porta sei commit di upstream
    dell'11 e 12 dicembre 2026:
    - la tabella dei template DGL incorporati in `sd-server` non passa più il
      limite di passi di clang (#2583): il suffisso `sv` dà la lunghezza di
      ogni template al momento della compilazione. È lo stesso problema che
      il fork aveva corretto con `builtin_dgl_text()` (voce 28); nel
      conflitto `dgl_templates_builtin.h.in` torna uguale a quello di
      upstream e `examples/server/CMakeLists.txt` prende la sua riga;
    - `#include <set>` in `src/name_conversion.cpp` (#2580), la stessa riga
      che il fork aveva aggiunto nella sincronizzazione 13;
    - `sd-server` esce prima di mettersi in ascolto se non riconosce la
      famiglia del modello di partenza (#2584). Upstream controlla
      `runtime.sd_ctx`, che nel fork non c'è perché il contesto è del
      `ContextKeeper`: il controllo va subito dopo `keeper.start()`, legge
      il contesto con `try_with_context()` e scrive lo stesso messaggio;
    - gli script DGL si rivedono e si riaprono dalle immagini e dai video che
      li contengono (#2582): `sd_read_media_metadata()` nell'API pubblica, il
      rapporto dei metadati di `sd-cli -M metadata` in
      `examples/cli/metadata_report.*`, il built-in DGL `read_metadata`
      tolto (nessuno script del fork lo usava) e l'interfaccia web
      aggiornata;
    - le parentesi quadre e le barre rovesciate precedute da una barra
      rovesciata nei prompt (#2585) e i fotogrammi chiave di LTX
      rimpiccioliti con l'antialias (#2586).

    Test, su una build per CPU: libreria, `sd-cli` e `sd-server` si
    compilano senza errori né avvisi, e i nove sorgenti toccati dall'unione
    superano anche il controllo della sintassi di clang 18; passano i
    tredici programmi di `test/`, i test e2e con il modello sintetico
    (annullamento, guardiano, agenti, calibrazione), `termico_test.py` e i
    modelli e le opzioni ostili di `security_smoke.sh`; il catalogo dei
    built-in DGL è aggiornato. Prove a mano: `sd-server` con un file
    safetensors valido ma senza un modello riconoscibile esce con codice 1 e
    «Startup model validation failed: cannot identify model family», senza
    mettersi in ascolto; `sd-cli -M metadata` legge un'immagine generata
    prima della sincronizzazione e vi trova lo script DGL. **Non provato**:
    una GPU reale e le build CUDA, ROCm, Windows e macOS, che fa la CI della
    PR verso master.

    La sincronizzazione 15, fino a `571e42f`, porta sei commit di upstream
    del 12 dicembre 2026:
    - le LoRA si uniscono ai pesi anche quando questi aspettano in RAM
      (#2588): con `--lora-apply-mode auto` l'unione vale per i pesi non
      quantizzati e INT8 sul device di calcolo o in RAM, e l'applicazione
      durante il calcolo resta per lo split a righe, i pesi letti dal disco,
      quelli su un'altra GPU e gli altri formati quantizzati. Le statistiche
      dell'unione a blocchi escono raccolte, e i delta dei pesi di Krea2 si
      applicano (#2589);
    - su CUDA, le LoRA applicate durante il calcolo fanno in un solo kernel
      la proiezione, la scala e la somma (#2590);
    - Spark-Attn, un'attenzione CUDA per Wan, LTX-2 e MiniMax H3, con
      `--attn-type spark` (#2591);
    - la lettura in anticipo dei pesi (#2592): solo il segmento successivo
      con pesi riserva memoria sul device e vi carica i suoi pesi, mentre
      quelli dopo leggono i file soltanto in RAM. Dalla sincronizzazione 13
      (#2553) potevano caricare sul device più segmenti in anticipo; la
      struttura nuova del prefetch (`src/weights/prefetcher.*`,
      `prefetch_job.*`) resta. Il log di un'esecuzione a segmenti dice
      quanti segmenti hanno i pesi pronti (`Weights ready`) e quanti sono
      finiti (`Compute done`). La memory guard del fork continua a sospendere
      la lettura in anticipo quando la memoria è sotto pressione, con
      `prefetch_enabled()` in `src/model_manager.h`;
    - il tempo di esecuzione dei grafi DGL nel log, che l'opzione
      `log_execution_time` dei contesti DGL spegne (#2596).

    Due conflitti, piccoli: il commento di `sd_dgl_ctx_set()` in
    `include/stable-diffusion.h` elenca le opzioni di entrambi
    (`log_execution_time` di upstream, `memory_guard` e
    `disable_backend_fallback` del fork), e in `src/core/console_output.cpp`
    il blocco nuovo di upstream (`ScopedVerboseToDebug`, #2589) va prima del
    commento del fork su `log_printf()`. Nei sedici file cambiati sia dal fork
    sia da upstream non si perde nessuna delle 911 righe del fork e non torna
    nessuna riga che il fork aveva tolto; nei sei commit nessuna riga
    aggiunta era stata tolta nelle settimane prima, a parte un argomento di
    `sol_attention.cu` andato a capo in un altro punto. Il passo indietro di
    #2592 è nel comportamento, non nel codice.

    Test, su una build per CPU: libreria, `sd-cli` e `sd-server` si
    compilano senza errori né avvisi, e i 26 sorgenti toccati dall'unione
    superano anche il controllo della sintassi di clang 18; passano i
    tredici programmi di `test/`, i test e2e con il modello sintetico
    (annullamento, 46 controlli; guardiano, 70; agenti, 91; calibrazione,
    18), `termico_test.py` (161), `security_smoke.sh` (19) e il test del
    pacchetto Windows; il catalogo dei built-in DGL è aggiornato. Prove a
    mano: `sd-cli` genera con il modello sintetico e il log dice «DGL
    execution completed in 4.84 s»; con `--attn-type spark` sulla CPU usa
    flash, e l'immagine ha gli stessi pixel di quella con l'attenzione di
    default. **Non provato**: una GPU reale (Spark-Attn, il kernel CUDA delle
    LoRA, la lettura in anticipo del solo segmento successivo) e le build
    CUDA, ROCm, Windows e macOS, che fa la CI della PR verso master.

    La sincronizzazione 16, fino a `64fc2ba`, porta due commit di upstream
    del 12 e 13 dicembre 2026:
    - nelle modifiche di immagini dell'API OpenAI di `sd-server`
      (`/v1/images/edits`), con una maschera la prima immagine caricata fa
      anche da immagine iniziale da ridipingere (#2603); prima le immagini
      caricate erano solo riferimenti anche con la maschera. Un
      `init_image` indicato vince, e una maschera senza un'immagine valida
      dà l'errore «mask requires a valid uploaded image or init_image»;
    - in LTX-2.5 i timestep dell'attenzione incrociata fra audio e video
      vengono scalati (#2594).

    Nessun conflitto: in `examples/server/routes_openai.cpp` e
    `examples/server/api.md`, cambiati anche dal fork, non si perde nessuna
    riga del fork e non torna nessuna riga che il fork aveva tolto.

    Test, su una build per CPU: libreria, `sd-cli` e `sd-server` si
    compilano senza errori né avvisi, e `routes_openai.cpp` e
    `src/model/integrations/ltxav.cpp`, che include l'header di LTX
    cambiato, superano anche il controllo della sintassi di clang 18;
    passano i tredici programmi di `test/`, i test e2e con il modello
    sintetico (annullamento, 46 controlli; guardiano, 70; agenti, 91;
    calibrazione, 18), `termico_test.py` (161), `security_smoke.sh` (19) e
    il test del pacchetto Windows; il catalogo dei built-in DGL è
    aggiornato. Prova a mano di `/v1/images/edits` con il modello
    sintetico: un'immagine con la maschera e un'immagine sola rispondono
    200 con un'immagine; la sola maschera risponde 400 («at least one
    image[] or prompt_images in sd_cpp_extra_args required»); una maschera
    con l'immagine solo in `prompt_images` risponde 400 con l'errore nuovo,
    «mask requires a valid uploaded image or init_image». **Non provato**:
    LTX-2.5 con l'audio, che richiede il modello, e le build CUDA, ROCm,
    Windows e macOS, che fa la CI della PR verso master.

    La sincronizzazione 17, fino a `f5917dd`, porta 43 commit di upstream
    dal 13 al 20 dicembre 2026. I principali:
    - `sd-server` scarica i modelli che gli script DGL dichiarano con
      `# model-source:` (#2632): `POST /sdcpp/v1/dgl/models/check` dice
      quali mancano e `POST /sdcpp/v1/dgl/downloads` li scarica in un job
      `dgl_download`, su un thread suo, con la velocità nel progresso; dopo
      un download il catalogo dei modelli si aggiorna. Con `--autodl on` i
      file mancanti si scaricano anche all'inizio di un job DGL;
    - anteprime dei job DGL (#2624), file trascinati nei moduli DGL caricati
      nella cartella degli input (#2670), elenchi e slot di LoRA nei
      template (#2609), tensori con nome letti dai safetensors negli script
      (#2666), i template di Pika H3 Flex (#2625) e di Comfy Tatami (#2656);
    - con `--eager-load`, `sd-server` carica il modello di partenza prima di
      aprire la porta (#2672, `sd_ctx_preload_models()`);
    - VAE: la decodifica a tasselli si divide e si ricompone sulla GPU
      (#2642), e la codifica riprova con tasselli più piccoli quando la
      memoria non basta (#2556);
    - pesi: prefetch fra le fasi di esecuzione del modello (#2602), meno
      sincronizzazioni fra i segmenti (#2638, #2643), niente ricaricamenti
      inutili sotto pressione di RAM e VRAM (#2639), memoria host bloccata
      recuperata (#2615), streaming dei pesi sulla GPU più veloce e BF16
      nativo nelle build Vulkan (#2665; con un `glslc` vecchio la build
      riesce lo stesso, senza gli shader BF16 nativi), l'auto-fit che non
      sposta più componenti su una GPU integrata (#2644);
    - attenzione: SageAttention3 NVFP4 su CUDA, con la scelta esplicita
      della versione (#2663), SageAttention e attenzione INT8 sulle RDNA di
      AMD (#2673), GEMM e flash attention più veloci sulle AMD con Vulkan
      (#2647, #2667, #2668);
    - correzioni per Krea2 (#2621), Fibo2 (#2627), le LoRA di Anima (#2669),
      LTXAV con lo split a livelli (#2645), WebP senza perdita a qualità
      100 (#2611), i tensori F16/BF16 non allineati (#2598) e la scrittura
      dei safetensors (#2599); `AGENTS.local.md` aggiunge istruzioni locali
      per gli agenti di una copia del repository.

    Dieci file in conflitto, diciotto blocchi, più qualche adattamento fuori
    dai conflitti:
    - VAE: upstream riprova ora anche la codifica con tasselli più piccoli,
      dentro `VAE::encode()` (`src/model/vae/vae.hpp`), con
      `prepare_vae_tiling_retry()`, il nuovo nome di
      `prepare_vae_decode_retry_tiling()`. L'involucro del fork per la
      codifica (`src/dgl/models/vae_tile_retry.*`, voce 30) non serve più e
      se ne va con `prepare_vae_encode_retry_tiling()`. Resta il fallimento
      prima dell'allocazione: `RecoverableCapacity` passa in
      `src/core/recoverable_capacity.h` e segna ogni tentativo, nella
      decodifica e ora dentro la codifica di upstream, finché
      `vae_tiles_can_shrink()` vede tasselli più piccoli. La decodifica
      prende anche l'uscita `packed` di upstream;
    - motore: `execute_segment()` prende il `defer_sync` di upstream e
      tiene i thread della CPU che la salute dei device concede; il
      controllo del device escluso resta prima di ogni segmento;
    - residenza: la stima di upstream per Vulkan, che conta la memoria
      liberata prima che il driver la mostri, vale solo per una richiesta
      che il driver dice ancora non entrare; una richiesta che entra
      aspetta la memory guard, come prima, altrimenti su Vulkan la guardia
      si sarebbe fermata al primo blocco liberato. La quota di RAM che la
      salute dei device lascia ai pesi passa nel controllo che upstream ha
      spostato in `PrefetchReservations::fits_system()`, e vale anche per
      la lettura di un modello intero del prefetch nuovo (`start_model()`);
    - server: il thread dei download di upstream usa il gettone di
      annullamento del fork (`job.cancel`), e un download finito sveglia
      chi aspetta la fine del job (`?wait=`). Il guardiano fermava «il
      primo job in generazione»: con i download, che girano accanto alle
      generazioni, poteva essere un download, annullato come se l'avesse
      chiesto il client. Ora ferma solo le generazioni: i download non
      usano né i device né il contesto. Uno script DGL con `--autodl on`
      scarica i modelli mancanti prima di prendere il contesto del custode,
      come prima, con la velocità e l'aggiornamento del catalogo di
      upstream. `--eager-load` carica il modello di partenza attraverso il
      custode (`ContextKeeper::with_context()`), dopo la scala dei profili
      e il controllo del modello; un errore ferma l'avvio, come in
      upstream. `ServerModels` resta senza il contesto di upstream: lo
      tiene il custode;
    - guide: `backend.md` tiene il paragrafo del fork sulle più GPU e prende
      le «altre GPU discrete» e la nota di upstream sui buffer host bloccati
      con Vulkan; `performance.md` tiene la ripresa della codifica di
      upstream e il fallimento prima dell'allocazione del fork, che ora vale
      per decodifica e codifica.

    Nei 39 file cambiati sia dal fork sia da upstream, delle 3647 righe
    aggiunte dal fork mancano solo quelle sostituite qui sopra, e non torna
    nessuna riga che il fork aveva tolto; delle 1392 righe aggiunte da
    upstream mancano solo quelle adattate al custode e al gettone del fork.

    Test nuovi: `test/download_e2e.py` (16 controlli, senza modello: un
    server HTTPS locale, con un certificato fatto dal test, manda i file a
    pezzi) prova il download, il guardiano che lo lascia finire,
    l'annullamento con `?wait=` e un job DGL che con `--autodl on` scarica
    il file del suo script e poi lo legge, sul contesto temporaneo del
    custode; con il guardiano di prima tre controlli falliscono (il
    download finisce «cancelled», «job cancelled by client»). La CI del fork lo fa girare e installa `libssl-dev`, senza il
    quale `sd-server` non scarica niente. `vae_tile_retry_test` prova la
    ripresa di upstream e controlla che `vae_tiles_can_shrink()` e
    `prepare_vae_tiling_retry()` vadano d'accordo su 25 600 casi (fino a
    80×80 latenti, con e senza il tempo); con un minimo di 2 invece di 4 in
    `vae_tiles_can_shrink()` il controllo fallisce.

    Test, su una build per CPU: libreria, `sd-cli` e `sd-server` si
    compilano senza errori, e gli unici sette avvisi sono nel sottomodulo
    `ggml/` nuovo; gli undici sorgenti toccati dall'unione superano il
    controllo della sintassi di clang 18 (i suoi avvisi
    `-Winconsistent-missing-override` in `src/model/vae/` sono di codice di
    upstream); passano i sedici programmi di `test/`, i test e2e con il
    modello sintetico (annullamento, 46 controlli; guardiano, 70; agenti,
    91; calibrazione, 18; guardiano dei passi, 17), `download_e2e.py` (16),
    `termico_test.py` (161), `security_smoke.sh` (19) e il test del
    pacchetto Windows; il catalogo dei built-in DGL è aggiornato. Prova a
    mano di `--eager-load` con il modello sintetico: il server scrive
    «Loading startup model before listening», legge i 1130 tensori prima di
    aprire la porta, e la generazione dopo non ne legge nessuno. **Non
    provato**: una GPU reale (la decodifica a tasselli sulla GPU, il
    fallimento prima dell'allocazione dentro la codifica di upstream,
    SageAttention, gli shader BF16 di Vulkan) e le build CUDA, ROCm,
    Windows e macOS, che fa la CI della PR verso master.

    La PR verso master ha poi trovato quello che una build per CPU non
    compila: la memoria host bloccata di upstream (#2615) chiama il driver
    CUDA direttamente (`cuMemHostRegister` e il contesto primario del
    device), mentre il fork lo carica a run time (`src/core/cuda_driver.cpp`,
    perché la libreria parta anche senza un driver NVIDIA), e la build CUDA
    per Windows si fermava in `ggml_extend_backend.cpp`, che non include più
    `cuda.h`. Il caricatore impara a bloccare e sbloccare la memoria
    (`register_host_memory()`, `unregister_host_memory()`), con gli stessi
    passi di upstream, e cerca i nomi che l'header lega: `cuMemHostRegister_v2`,
    perché il driver esporta ancora il vecchio `cuMemHostRegister`, con
    argomenti diversi. `test/cuda_driver_test.sh` ha bisogno solo degli
    header CUDA: compila i sorgenti che `CMakeLists.txt` compila con
    `SD_USE_CUDA` e prova il caricatore contro un driver finto, che esporta
    solo i nomi dell'header, e senza driver (23 controlli). Prima della
    correzione fallisce come la CI, e con un nome vecchio falliscono i
    controlli del driver finto. La CI del fork lo fa girare con gli header
    della wheel `nvidia-cuda-runtime-cu12` di NVIDIA.

    La revisione di Copilot sulla PR ha trovato altri tre punti, tutti
    veri. `sd_ctx_preload_models()`, nuova di upstream, non registrava il
    codice d'errore del fork (`sd_get_last_error_code()` restava al
    fallimento di prima) e costruiva il programma di preload prima di
    attivare la regola di accesso ai file, mentre con più GPU il piano
    dell'auto-fit del fork legge lì le intestazioni dei modelli: ora fa
    come `sd_ctx_create()` e come le generazioni, e `test/api_robustness.cpp`
    prova i suoi codici d'errore. Il terzo era la stima di Vulkan nella
    residenza: quando bastava a far entrare la richiesta, si partiva senza
    sentire la memory guard. Aggiungere il controllo della guardia, come
    proponeva la revisione, non bastava: la guardia legge gli stessi numeri
    del driver in ritardo, e avrebbe tolto dalla VRAM tutti i pesi che
    poteva. Ora la guardia conta i byte liberati che il driver non mostra
    ancora (`DeviceMemoryRequest::unreported_free_bytes`), senza contare
    due volte quelli che mostra già; la liberazione continua finché resta
    sopra la soglia, e se i blocchi finiscono la richiesta parte con
    l'avviso, come sul percorso normale. `device_reports_frees_late()` è
    virtuale perché `test/memory_guard_engine_test.cpp` possa simulare un
    device così: tre dei controlli nuovi falliscono con il codice di prima,
    e quello sul doppio conteggio senza la sua correzione.

    La sincronizzazione 18, fino a `96eeca1`, porta 4 commit di upstream
    del 21 e 22 dicembre 2026: MiniMax H3 più veloce, con kernel CUDA fusi
    (#2676); Kandinsky ImageSR 2.0 Flash e i preset di creatività (#2678);
    gli assi dei fotogrammi e dei canali di TAEHV per LingBot (#2675); e i
    tentativi recuperabili quando il controllo preventivo della memoria del
    device fallisce (#2679). L'ultimo tocca la parte del fork della voce
    30: upstream separa `recoverable`, che ora vuol dire solo «non
    avvisare», da `can_retry_with_less_work`, un tentativo più leggero
    pronto prima che l'esecuzione scriva qualcosa. Il motore li accende
    insieme per un runner segnato recuperabile, quindi per la VAE della
    voce 30, e le unioni delle LoRA anche quando possono tenere meno pesi
    sul device (`can_reduce_residency`). Tre conflitti:
    - `residency_capacity.cpp`: il fallimento prima dell'allocazione del
      fork guarda ora `can_retry_with_less_work`. Per la VAE e per le unioni
      delle LoRA a più tensori non cambia niente; un caricamento normale dei
      pesi (`ensure_copies()`), che chiede solo di non avvisare, torna a
      provare l'allocazione dentro il limite della VRAM, come prima della
      voce 30, che lo aveva fermato senza volerlo: il suo commit parla solo
      della VAE e delle LoRA;
    - `lora_merge.cpp`: prende la regola di upstream, `batch.size() > 1 ||
      context.can_reduce_residency`;
    - `execution_engine.cpp`: i segmenti sulla CPU quando i pesi vengono
      dal disco restano, e prendono il suggerimento di upstream, che salta
      la misura del grafo intero quando la stessa disposizione non ci stava.
    `memory_guard_engine_test` segna le richieste con un tentativo più
    leggero come fa il motore, e prova che una che chiede solo di non
    avvisare va all'allocazione. Negli 8 file cambiati da entrambi non si
    perde nessuna delle 344 righe del fork, tranne le tre adattate qui
    sopra, e nessuna di upstream, tranne il commento unito a quello del
    fork.

    Test, su una build per CPU: libreria, `sd-cli` e `sd-server` si
    compilano senza errori e senza avvisi fuori da `ggml/`; passano i
    sedici programmi di `test/` (`memory_guard_engine_test` 16 controlli),
    `cuda_driver_test.sh`, i test e2e con il modello sintetico
    (annullamento, 46 controlli; guardiano, 70; agenti, 91; calibrazione,
    18; guardiano dei passi, 17), `download_e2e.py` (16), `termico_test.py`
    (161), `security_smoke.sh` (19) e il test del pacchetto Windows; il
    catalogo dei built-in DGL è aggiornato. **Non provato**: una GPU vera
    (i kernel CUDA nuovi di MiniMax H3, e i caricamenti dei pesi che
    tornano a provare l'allocazione: se su Windows finissero nella memoria
    condivisa, la regola si rimette con una riga) e le build CUDA, ROCm,
    Windows e macOS, che fa la CI della PR verso master.

    La sincronizzazione 19, fino a `9c4cbc6`, porta un commit di upstream
    del 22 dicembre 2026: in wav2vec2 i canali vengono resi contigui prima
    della LayerNorm e all'uscita delle convoluzioni, perché la LayerNorm di
    Metal li vuole in righe contigue (#2680). Il fork non tocca
    `src/model/audio/wav2vec2.hpp`: nessun conflitto. Per i caricamenti
    normali dei pesi la regola che la sincronizzazione 18 ha tolto non
    torna: tenere fuori dalla memoria condivisa i pesi, e gli altri buffer
    che non ci stanno, diventa un lavoro a parte (voce 34).

    Test, su una build per CPU: libreria, `sd-cli` e `sd-server` si
    compilano senza errori e senza avvisi; passano i sedici programmi di
    `test/`, i test e2e con il modello sintetico (annullamento, 46
    controlli; guardiano, 70; guardiano dei passi, 17) e
    `download_e2e.py` (16). **Non provato**: wav2vec2 su Metal, che la CI
    compila su macOS senza eseguirlo, e le build CUDA, ROCm, Windows e
    macOS, che fa la CI della PR verso master.
26. **Salute dei device, watchdog e watchGuardian** — il motore tiene un
    registro della salute di ogni componente e sposta il lavoro prima che un
    componente ceda; il server si ferma del tutto solo quando la macchina non
    regge più. Il piano, fase per fase, è nel documento «Piano del watchdog e
    del watchGuardian».

    Fase 1, il registro: `src/core/device_health.{h,cpp}` (`sd::DeviceHealth`,
    uno per processo). Componenti: i device di ggml, `RAM` e `disk`; livelli 0,
    da 1 a 3 sotto sforzo (85%, 70%, 55% della capacità), 4 escluso. Eventi del
    motore, un gradino ciascuno e una volta sola se a meno di 10 secondi l'uno
    dall'altro: un calcolo fallito (`execution_engine.cpp`), un backend che non
    parte (`ggml_extend_backend.cpp`), il memory guard che non scende sotto la
    soglia (`model_manager.cpp`), una lettura dei pesi fallita
    (`model_loader.cpp`). Segnali esterni con fonte e durata (da 1 secondo a un
    giorno, al più 8 fonti per componente; il critico esclude e chiede la
    fermata); la stessa scheda vista da due backend riceve i segnali esterni
    ma non i guasti dell'altro backend. Un livello scende di un gradino dopo
    ogni periodo tranquillo di 300 secondi. API C, solo aggiunte e in forma
    provvisoria: `sd_device_health_t`, `sd_get_device_health()`,
    `sd_report_device_pressure()`, `sd_resume_device_health()`.

    Fase 2, lo split a gradini: `layer_split_apply_shares()`
    (`src/core/layer_split_partition.*`); quando il registro cambia, la
    generazione successiva rilascia i modelli in cache e rifà il piano
    (`Context::follow_device_health()` in `dgl::run`).

    Fase 3: i budget del piano di esecuzione e del pianificatore multi-GPU
    valgono la quota del device (`backend_fit.cpp`, `run_plan.cpp`; la chiave
    della cache dei piani comprende la revisione del registro in
    `generation_program.cpp`); un device escluso non è mai il predefinito e il
    motore non calcola su di lui (errore `backend` all'inizio del segmento,
    con una riga di log sola); thread della CPU -25% per livello; il ripiego
    sulla CPU è rifiutato se la CPU è esclusa (`model_runtime.cpp`); la RAM non
    scende sotto la quota del livello 3; con il disco escluso i pesi da leggere
    durante il calcolo sono rifiutati (`out_of_memory`).

    Fase 4, il guardiano del server: `examples/server/guardian.{h,cpp}`. Si
    ferma con un componente critico o senza più device di calcolo. Un
    sorvegliante (un thread: ogni secondo e subito dopo una segnalazione)
    ferma la generazione in corso: un job finisce `failed` con il codice
    `halted`, una richiesta sincrona riceve `503` `halted`. Dalla
    sincronizzazione fino a `52491bd` (voce 25) si ferma così anche uno
    script DGL in corso; prima arrivava alla fine. Le richieste nuove
    (img_gen, vid_gen, A1111, OpenAI, script DGL, caricamento del modello)
    ricevono `503` `halted` con `Retry-After`; i job in coda aspettano;
    `/sdcpp/v1/health` mostra `guardian`, `devices` e lo stato `halted`. Riparte
    da solo quando la causa finisce, o con `POST /sdcpp/v1/guardian/resume`.
    `--guardian on|off`, acceso per default. Il custode salta i device esclusi,
    non risale verso di loro e, con il server fermo, non ricarica il modello né
    scende di profilo (hook `halted`).

    Fase 5, i segnali dall'esterno: `POST /sdcpp/v1/devices/{device}/pressure`;
    `termico.py osserva --segnala [DEVICE]` manda la fascia della GPU come
    livello (attenzione 1, con throttling termico 2, critica 3, critica con
    throttling hardware esclusa; in fascia normale il throttling termico vale
    1). Nella guida sugli agenti (sezione 9) il guardiano d'esempio si affianca
    a `--segnala` e non manda mai il segnale critico, che ferma il lavoro di
    tutti (sezione 6). Documentato in `examples/server/api.md` («Device health
    and the guardian» e i due endpoint), `examples/server/README.md`,
    `scripts/diagnostica_termica/README.md` (7.1) e
    [agenti_indipendenti.md](./agenti_indipendenti.md) (9). I valori sono
    provvisori.

    Anche: `test/agenti_guardiano_test.py` con il server vero falliva dalla
    voce 25, perché chiedeva 500 passi e il server ne accetta al massimo 100:
    ora ne chiede 100.

    Test, su una build per CPU: gli undici programmi di `test/` passano, con i
    nuovi `device_health_test` e `server_guardian_test`;
    `server_recovery_test` e `server_guardian_test` anche con
    ThreadSanitizer, senza avvisi. Versioni rotte del codice che i test devono
    scoprire: registro 10, guardiano 24, custode 9, `termico.py --segnala` 10,
    tutte scoperte; delle 3 del collegamento nel server vero, 2 le scopre
    `test/server_guardian_e2e.py` e la terza (il custode che non sa della
    fermata) solo `server_recovery_test`, perché sul server vero lo stop del
    sorvegliante arriva sempre prima. Con il modello SD 1.5 sintetico:
    `test/server_guardian_e2e.py` passa i suoi 59 controlli tre volte di fila
    contro un vero `sd-server`; `server_cancel_e2e.py` 35; `termico_test.py`
    153; `agenti_guardiano_test.py` 66 senza server e 91 con il server vero;
    `security_smoke.sh`; `dgl-check-builtins`; una prova d'integrazione del
    registro nel motore (12 controlli, non nel repository). **Non provato**:
    GPU vere, uno split a livelli fra due device, `termico.py --segnala` con una
    NVIDIA reale, Windows.
27. **I valori della salute dei device** — i valori della voce 26, decisi il
    25 novembre (tre livelli, 15% della capacità e 25% dei thread della CPU per
    livello, 300 secondi di calma, 10 secondi fra due eventi del motore), ora
    si leggono e si cambiano. API C, solo aggiunte:
    `sd_device_health_settings_t`, `sd_get_device_health_settings()`,
    `sd_set_device_health_settings()`. Opzione `--device-health` di `sd-cli` e
    `sd-server` con le chiavi `levels`, `step`, `cpu-step`, `quiet` e `spacing`,
    anche solo alcune (`examples/common/common.cpp`): vale appena lette le
    opzioni, anche nel modo DGL, e un valore fuori regola ferma il programma
    con le regole. Documentata nella sezione «Device health» di
    [backend.md](./guides/backend.md), in `examples/server/api.md` e nel README
    del server.

    Il registro rifiuta ora attese oltre un giorno e passi che, moltiplicati
    per i livelli, non stanno in un `int`; quando i valori cambiano, ogni
    componente resta nel suo stato (prima, con meno livelli, un livello di
    sforzo poteva diventare un'esclusione e, con più livelli, un escluso
    tornare sotto sforzo); gli stessi valori riscritti non cambiano la
    revisione, che farebbe ripiazzare i modelli. `termico.py --segnala` legge
    i livelli del device da `/sdcpp/v1/health` e dalle risposte e non manda mai
    più dell'ultimo: con due livelli la fascia critica vale 2, non
    l'esclusione.

    Test, su una build per CPU: i dodici programmi di `test/` passano, con
    `device_health_test` (135 controlli) e il nuovo
    `device_health_option_test` (30); `server_recovery_test` e
    `server_guardian_test` anche con ThreadSanitizer. Versioni rotte del codice
    nuovo che i test devono scoprire: registro e API C 12, opzione 9,
    `termico.py` 6, collegamento in `sd-server` e `sd-cli` 2, tutte scoperte.
    Con il modello SD 1.5 sintetico: `test/server_guardian_e2e.py` passa i suoi
    70 controlli tre volte di fila (il secondo server con
    `--device-health levels=2,step=20,quiet=5`, e `sd-cli` nel modo DGL);
    `termico_test.py` 161; `server_cancel_e2e.py` 35; `agenti_guardiano_test.py`
    66 senza server e 91 con il server vero; `security_smoke.sh`;
    `dgl-check-builtins`; la prova d'integrazione del registro nel motore (12
    controlli, non nel repository). **Non provato**: GPU vere, Windows.
28. **I test del fork nella CI** — fino a qui la CI compilava soltanto: i
    programmi di `test/` e le prove con un vero `sd-server` giravano solo a
    mano, e così `test/agenti_guardiano_test.py` è rimasto rotto su
    `fork-pull` dalla sincronizzazione 4 senza che nessuno se ne accorgesse.
    Il workflow nuovo `.github/workflows/fork-tests.yml`, che esiste solo nel
    fork, a ogni pull request e a ogni push su `master`, `fix_to_claude` e
    `fork-pull` compila su Linux una build per CPU e fa girare i dodici
    programmi con `test/run_unit_tests.sh`. Poi crea il modello SD 1.5
    sintetico con `test/make_sd15_synth.py` e con quello fa girare
    `test/server_cancel_e2e.py`, `test/server_guardian_e2e.py` e
    `test/agenti_guardiano_test.py`, e infine `test/termico_test.py` e
    `test/security_smoke.sh`. Quando qualcosa fallisce, i log dei test si
    scaricano dalla pagina della CI. Lo script crea, byte per byte, lo stesso
    modello usato in tutte le prove di questa guida.

    Provato qui: `run_unit_tests.sh` fa passare i dodici programmi ed esce
    con `1` quando un programma non compila (sette su dodici, con la libreria
    di `fork-pull` di prima, che non aveva la salute dei device), con `2`
    quando manca la build; `actionlint` non trova errori nel workflow. La
    prima esecuzione sui runner di GitHub arriva con il push.

    Dalla sincronizzazione fino a `9d2e331` (voce 25) `run_unit_tests.sh` non
    compila più `examples/common/media_metadata.cpp`, che upstream ha tolto;
    i dodici programmi passano anche così.

    Dopo le sincronizzazioni fino a `825c96f` (voce 25) l'immagine container
    SYCL del `master` non si costruiva più: `src/api/generation_program.cpp`
    usava `sd_type_to_ggml_type()` senza includere `core/util.h`, che gli
    arrivava da `dgl/run_events.h` finché upstream non ha tolto
    quell'include. Le altre build non se ne accorgono, perché l'header
    precompilato porta in ogni sorgente tutti i `.hpp` della libreria; la
    build SYCL non può usarlo, e l'immagine si costruisce solo con i push sul
    `master`. Il sorgente ora include `core/util.h`, e il workflow ha un
    secondo job che compila la libreria senza l'header precompilato
    (`-DSD_BUILD_PCH=OFF`): un `#include` mancante si vede così già nella
    pull request. Provato qui: con le opzioni del job il sorgente di prima dà
    l'errore della CI e quello corretto compila; con la correzione tutti i 233
    sorgenti della libreria che usano l'header precompilato superano anche
    senza di esso il controllo della sintassi di GCC 13.

    Dopo la sincronizzazione fino a `9ee2341` (voce 25) l'immagine container
    MUSA del `master` non si costruiva più. La tabella dei template DGL
    incorporati in `sd-server`, che CMake genera da
    `examples/server/dgl_templates_builtin.h.in` con i 141 file di
    `dgl-templates/` (circa 480 KB), era un array `constexpr` di
    `std::string_view` costruiti da letterali: con libstdc++ la lunghezza di
    un letterale, calcolata a tempo di compilazione, si misura un carattere
    alla volta, e clang, con cui si costruisce l'immagine MUSA, rinuncia a
    un'espressione costante dopo circa un milione di passi. GCC ne concede
    molti di più, le build per Windows e macOS misurano un letterale in un
    passo solo, e l'immagine si costruisce solo con i push sul `master`. Ora
    la lunghezza di ogni template viene dal tipo dell'array, e la tabella
    resta `constexpr` senza contare nulla. Il workflow ha un terzo job, che
    compila `sd-server` e `sd-cli` con clang e libstdc++, e parte anche quando
    cambiano solo i modelli `.in`, i template DGL o le ricette del server, che
    finiscono dentro `sd-server`. Provato qui: con clang 18 e libstdc++ 13
    l'header di prima dà l'errore della CI e quello nuovo compila, mentre con
    GCC 13 compilano tutti e due; con la correzione tutti i 279 sorgenti della
    libreria e degli esempi superano il controllo della sintassi di clang 18;
    `sd-server` compilato con GCC serve i 141 template uguali byte per byte ai
    file di `dgl-templates/`; `actionlint` non trova errori nel workflow.

    Nella stessa esecuzione del `master` anche l'immagine SYCL non è
    arrivata in fondo: GitHub l'ha annullata al limite delle 6 ore, con la
    compilazione della parte CPU di ggml (`ggml-cpu`; l'ultimo file avviato
    era `repack.cpp`) ancora aperta dopo quasi sei ore senza scrivere
    niente. Con lo stesso ggml e la stessa versione di oneAPI, il 7 e l'8
    dicembre l'immagine si costruiva in 28 minuti. Era l'unica a compilare
    ggml con `-march=native`, cioè per il processore della macchina di
    GitHub che capita a fare la build: le altre immagini passano
    `-DGGML_NATIVE=OFF`. Ora lo passa anche `docker/Dockerfile.sycl`, e
    ggml si compila per la base AVX2 (`-msse4.2 -mf16c -mfma -mbmi2 -mavx
    -mavx2`, come mostra la configurazione), così l'immagine parte anche
    sui processori più vecchi di quello della CI. Nell'esecuzione dopo del
    `master` (`0542ad9`), ancora con `-march=native`, l'immagine si è
    costruita in 31 minuti: il blocco dipendeva dalla macchina che era
    capitata, o è stato un caso isolato. Con `-DGGML_NATIVE=OFF` il codice
    che il compilatore deve produrre non dipende più da quella macchina.
29. **La calibrazione dei profili (`--profile calibrate`)** — `--profile auto`
    stima dalla dimensione dei file; `--profile calibrate` misura. Prima
    dell'esecuzione `sd-cli` fa girare la richiesta stessa per qualche passo
    con ognuno dei profili adatti alla macchina, e tiene il più veloce il cui
    picco di memoria resta sotto il limite: `--memory-guard` se c'è,
    altrimenti il 90% della memoria di ogni GPU discreta e della RAM. La
    memoria si legge dieci volte al secondo durante la prova e comprende
    quella delle altre applicazioni aperte, così una calibrazione fatta con
    un'altra applicazione accesa le lascia posto. I profili provati seguono
    la stessa stima di `auto`: solo `max` se il modello ci sta largo,
    `balanced` e `lite` se ci sta stretto; se non sta nella GPU anche
    `lite+offload` (`lite` con i pesi che aspettano in RAM,
    `--offload-to-cpu`) e `lite-hybrid` (l'encoder di testo sulla CPU), e
    `lite-disk` se non sta nemmeno in RAM. Se nessuno resta sotto il limite,
    o finiscono la memoria, si scende ai livelli più leggeri fino a
    `lite-cpu`, al massimo sei prove. Se nemmeno così uno resta sotto il
    limite, vince il più veloce fra quelli con il picco entro 2 punti dal più
    basso: una differenza così piccola può venire dalle sole altre
    applicazioni.

    Una prova è la richiesta vera (stessa dimensione, fotogrammi, immagini e
    LoRA) con un'immagine sola e al massimo 4 passi. Prima delle prove i file
    del modello si leggono una volta, se stanno nella metà della RAM libera,
    così nessuna prova paga da sola la lettura dal disco. Il tempo della
    richiesta intera si stima dalla prova più i passi mancanti al ritmo del
    passo mediano, senza il primo passo di ogni fase che paga il
    riscaldamento; un profilo fino al 3% più lento vince se usa meno memoria.
    Una prova viene fermata appena è destinata a superare il tempo
    dell'intera richiesta con il profilo più veloce fin lì, perché non può
    più vincere: quando il suo tempo, più i passi che le mancano al ritmo dei
    passi fatti, lo supera. Dopo il primo passo di una fase, che paga il
    riscaldamento, i passi mancanti contano la metà del suo tempo.
    Un errore che nessun profilo aggira (un file del modello che non si
    legge, un'opzione sbagliata) chiude la calibrazione con quell'errore.

    Le misure si salvano in `calibration.json` nella cartella della cache
    dell'utente (`%LOCALAPPDATA%\stable-diffusion.cpp` su Windows,
    `~/.cache/stable-diffusion.cpp` su Linux) o nel file di
    `--calibration-file`, e l'esecuzione dopo le riusa senza prove finché non
    cambiano la build del motore, i device, la RAM totale, i file del modello
    (percorso, dimensione e data), la forma della richiesta e le opzioni del
    contesto. I passi non contano: la scelta si rifà dai numeri salvati, così
    le stesse misure servono a 20 passi e a 30; `--memory-guard`, che fa anche
    da limite, è un'opzione del contesto, e con un altro valore si rifanno le
    prove. `--recalibrate` misura di nuovo; conviene dopo aver aperto o
    chiuso un'applicazione che tiene molta memoria. Se un'esecuzione dopo una calibrazione esaurisce la
    memoria, o un backend fallisce, le misure di quella richiesta si
    dimenticano e la volta dopo si misura di nuovo. `sd-server` calibra
    all'avvio sulla sua richiesta di default, e il profilo scelto diventa la
    cima della scala da cui scende quando manca memoria. Il codice sta negli
    esempi (`examples/common/calibration.*`, `examples/cli/calibrate.*`,
    `examples/server/startup_calibration.*`) e usa solo l'API pubblica
    (eventi di avanzamento, `sd_get_device_info()`, `sd_get_system_memory()`):
    la libreria non cambia. Dettagli in
    [performance.md](./guides/performance.md#measure-instead-of-estimate---profile-calibrate).

    Provato qui: `test/calibration_test.cpp` passa i suoi 68 controlli con un
    motore finto, e sette errori messi apposta nel codice vengono presi
    ognuno dal suo controllo: nessuna tolleranza del 3%, profili uguali non
    saltati, prove lente non fermate, nessuna tolleranza di 2 punti sul
    picco, i 2 punti esatti esclusi, il primo passo contato per intero,
    nessuna stima dei passi mancanti; `test/calibration_e2e.py` passa i suoi 18
    controlli con `sd-cli` e `sd-server` veri e il modello sintetico, in circa
    3 minuti, e da ora gira nei Fork tests. Con il modello sintetico, 64x64 e
    20 passi sulla CPU, la calibrazione ha stimato "circa 36 s" e
    l'esecuzione vera ha richiesto 36,4 s. Sulla macchina dei test c'è solo
    la CPU, dove il modello sta largo e si prova solo `max`.

    Provato su una GPU vera, su Windows, il 12 dicembre 2026, con
    `scripts/prova_calibrazione.ps1`: tre esecuzioni della stessa richiesta,
    con `auto`, con `calibrate` che misura e con `calibrate` che riusa le
    misure, e un riepilogo con i tempi, la memoria della GPU letta da
    `nvidia-smi` e le scelte. Portatile con RTX 3060 Laptop da 6 GB e 16 GB di
    RAM, di cui 6,5 GiB liberi alla partenza; zip CUDA + Vulkan del commit
    b8b399e; Pony Diffusion V6 XL (6,5 GiB) con il VAE sdxl-vae-fp16-fix,
    1024x1024 e 25 passi. `auto` ha scelto `lite`: 283,5 s. La calibrazione ha
    provato `lite` (11,76 s a passo), `lite+offload` (6,45 s), `lite-hybrid`
    (9,38 s) e `lite-disk` (9,42 s), e ha fermato `lite-cpu` dopo 192,5 s. Con
    tutti la RAM è arrivata al 94-95%, perché le altre applicazioni ne
    tenevano già più di metà: nessun profilo è rimasto sotto il 90%, e ha
    vinto il picco più basso, `lite-disk` (93,7%). Il riuso con `lite-disk` ha
    richiesto 216,8 s, contro una stima di circa 242 s: il 24% meno di
    `auto`. `lite+offload` sarebbe stato il più veloce (circa 171 s stimati),
    con un picco di RAM più alto di meno di un punto (94,6%). L'esecuzione che
    ha misurato, prove comprese, è durata 614,9 s. Da questa prova vengono le
    due regole descritte sopra, i picchi entro 2 punti e la stima dei passi
    mancanti: con le stesse misure vince `lite+offload`, e `lite-cpu` si
    ferma circa un minuto prima, verso i 130 s invece che a 192,5 s.
30. **I tasselli partono prima che la memoria finisca** — la decodifica VAE
    aveva già un piano B a tasselli, ma scattava solo dopo un'allocazione
    fallita in modo pulito. Quando la stima superava la memoria libera del
    device, il motore tentava lo stesso ("Continuing with the backend
    allocation"): su Windows il driver NVIDIA mette l'allocazione nella
    memoria condivisa, lenta, e un'allocazione successiva può chiudere il
    processo (`CUDA error: out of memory` in `cuMemSetAccess`). È successo
    il 13 dicembre 2026 con un secondo passaggio a 2688x1536 su una RTX
    3060 Laptop da 6 GB: la decodifica finale chiedeva 12,2 GB con 4,1 GB
    liberi. La codifica, che il secondo passaggio usa per riportare
    l'immagine ingrandita nel latente, non aveva nessun piano B, e nella
    stessa prova ha impiegato 44 s nella memoria condivisa. Ora un
    tentativo che ha ancora tasselli più piccoli davanti è "recuperabile":
    il controllo preventivo lo fa fallire prima dell'allocazione quando la
    stima supera la memoria libera (`src/weights/residency_capacity.cpp`),
    e decodifica e codifica riprovano dimezzando i tasselli fino a 4x4
    latenti (`src/dgl/models/vae.cpp`, `src/dgl/models/vae_tile_retry.*`,
    `src/core/backend_fit.*`). L'ultimo tentativo, con i tasselli più
    piccoli, prova l'allocazione come prima. La stessa regola vale per le
    richieste recuperabili che c'erano già: i tasselli di token, e
    l'unione delle LoRA a gruppi di più tensori; un gruppo di un tensore
    solo non ha un tentativo più leggero e prova l'allocazione come prima
    (`src/model/adapter/lora_merge.cpp`). `--vae-tiling` resta per
    chiedere i tasselli da subito.

    Provato qui: `test/memory_guard_engine_test.cpp` (una richiesta
    recuperabile a cui manca la memoria del device fallisce prima
    dell'allocazione, dopo aver liberato quello che può; una senza piano B
    prova ancora l'allocazione) e il nuovo `test/vae_tile_retry_test.cpp`
    (quali tentativi hanno ancora tasselli più piccoli davanti, e con quali
    tasselli riprova una codifica rimasta senza memoria). Un secondo
    passaggio sulla CPU con il modello sintetico passa dalla codifica come
    prima. Sulla CPU il controllo preventivo non c'è: la prova vera è sulla
    GPU, con il secondo passaggio senza `--vae-tiling`.

    Dalla sincronizzazione 17 (voce 25) la codifica riprova con la ripresa
    che upstream ha aggiunto dentro `VAE::encode()`, e
    `src/dgl/models/vae_tile_retry.*` non c'è più: del fork resta il segno
    di tentativo recuperabile, ora in `src/core/recoverable_capacity.h`.
31. **Il guardiano dei passi (`--step-guard`)** — una generazione può finire
    solo male per due motivi che si vedono già durante i passi. La previsione
    del modello può smettere di essere un numero (NaN o infinito: un modello o
    una LoRA rotti, pesi che traboccano in fp16, una `--cfg-scale` altissima),
    e da lì ogni passo calcola altro rumore fino a un'immagine nera. Oppure,
    in una txt2img molto sopra la risoluzione per cui il modello è addestrato,
    o con `--cfg-scale 1` su un modello che ha bisogno della guida, l'immagine
    resta una superficie quasi uniforme. In tutti e due i casi il motore
    andava fino in fondo e consegnava l'immagine rovinata: una 3840x2160
    diretta con Pony e cfg 1 calcola 153 s per una superficie grigia. Ora un
    osservatore del campionamento guarda ogni passo
    (`src/dgl/ops/step_guard_observer.*`, con le decisioni in
    `src/runtime/step_guard.*`; l'aggancio è una riga in
    `src/dgl/ops/sampling.cpp`):

    - una previsione con NaN o infinito ferma subito la generazione;
    - in una txt2img di almeno 8 passi, dal 40% dei passi in poi, tre passi di
      fila con un contrasto sotto 12 fermano la generazione. Il contrasto è la
      deviazione standard dei colori dell'anteprima rapida della previsione
      (la stessa di `--preview proj`), da 0 a 255. img2img, inpaint, modifiche
      con immagini di riferimento e video non si giudicano sul contrasto,
      perché lì un'immagine uniforme può essere quella giusta;
    - un passo che dura almeno tre volte la mediana dei passi prima, e almeno
      2 secondi di più, dà un avviso con il tempo che resta; il primo passo,
      che paga il riscaldamento, non conta. Non ferma niente: di solito vuol
      dire che la memoria del device è finita in quella condivisa, o che un
      altro programma usa la GPU.

    Un VAE che trabocca mentre decodifica non si vede qui, perché la
    decodifica viene dopo l'ultimo passo. Una generazione fermata finisce con
    il codice d'errore `step_guard` (`SD_ERROR_STEP_GUARD`, aggiunto in fondo
    all'elenco dell'API) e un messaggio che dice il passo, il motivo e cosa
    cambiare. `sd-server` risponde `422` e non lo conta come un guasto: non
    ricarica il modello e non scende di profilo, perché un profilo più
    leggero darebbe la stessa immagine. `--step-guard warn` lascia finire la
    generazione e avvisa una volta per motivo; `--step-guard off` lascia ogni
    generazione com'è in upstream. Sul server l'opzione è `"step_guard"`
    nella richiesta (anche fra i valori di default di `img_gen` e `vid_gen`),
    nell'API C `sd_opt_set_string(opt, "step_guard", ...)`. Gli script DGL,
    che l'opzione non ce l'hanno, hanno la prima e l'ultima regola. Dettagli
    in [performance.md](./guides/performance.md#stop-runs-that-can-only-end-badly---step-guard).

    La soglia 12 viene da una taratura su una GPU vera, il 14 dicembre 2026
    (RTX 3060 Laptop da 6 GB, Pony V6 XL q8_0 con il VAE sdxl-vae-fp16-fix,
    seme 42, anteprima a ogni passo): dal 40% dei passi in poi un'immagine
    normale a 1024x1024 con cfg 7 è rimasta fra 27,96 e 35,33, un "bianco su
    bianco" (il caso uniforme più difficile) fra 19,88 e 24,08, la 3840x2160
    diretta con cfg 1 fra 6,12 e 8,05. Con la soglia a 12 la prova grande si
    ferma al passo 7 di 12 e le altre due arrivano in fondo.

    Provato qui: `test/step_guard_test.cpp` (41 controlli, senza modello né
    GPU; tredici errori messi apposta nelle regole, uno alla volta, vengono
    presi tutti) e `test/step_guard_e2e.py` (14 controlli con `sd-cli` e
    `sd-server` veri e una copia del modello sintetico con `+inf` nel bias
    dell'uscita della UNet, circa 2 minuti su CPU; gira nei Fork tests).
    Senza la riga in `sampling.cpp` falliscono i 5 controlli della
    generazione avvelenata, con la riga passano tutti, e una generazione
    normale, `heun`, un img2img e un secondo passaggio restano come prima.
    `test/server_recovery_test.cpp` controlla il `422` e che il server non
    segni un guasto: con il codice del server di prima i due controlli nuovi
    falliscono.
32. **Il guardiano di partenza** — una txt2img molto sopra la misura su cui è
    addestrato il modello perde la composizione. SDXL e Pony hanno imparato a
    comporre intorno a 1 megapixel; a 3840x2160 (8 megapixel) compongono come
    se fossero tante immagini piccole: soggetti ripetuti, una scena che si
    allontana dal prompt, oppure la superficie piatta della voce 31. Ora,
    prima di costruire il programma, `generate_images` chiama
    `apply_resolution_plan` (`src/api/resolution_plan.*`): sopra 1,5 volte i
    pixel nativi (512x512 per SD 1.x, 768x768 per SD 2.x, 1024x1024 per SDXL
    e SD3, 1328x1328 per Qwen Image; per Flux e Chroma sopra il doppio di
    1024x1024) la richiesta si compone alla misura nativa, con le stesse
    proporzioni e sul multiplo del modello, e arriva a quella chiesta con il
    secondo passaggio che il motore ha già (`--hires`): Lanczos, forza 0,45,
    il 60% dei passi. 3840x2160 su Pony parte da 1344x768, una delle misure
    su cui è addestrato SDXL, e fa 15 passi di secondo passaggio su 25. La
    composizione si decide nel primo passaggio; il secondo tiene soggetto,
    posa e inquadratura e ridisegna i dettagli. Una riga del log dice cosa è
    successo e che `--step-guard off` lascia la richiesta com'è.

    Restano come sono img2img e inpaint, le modifiche con immagini di
    riferimento, le richieste con un'immagine di controllo, quelle che
    chiedono già `--hires`, le famiglie che il guardiano non conosce (fra
    cui Anima, Z-Image, i modelli Flux di controllo e quelli senza VAE) e i
    valori del secondo passaggio che chi chiama ha dato (`--hires-upscaler`,
    `--hires-steps`, `--hires-denoising-strength`). Con `--step-guard warn`
    la richiesta va com'è e il log suggerisce le opzioni; con `off` niente.
    Oltre 4 volte di ingrandimento il log consiglia un modello di upscaling.
    Con `--cfg-scale 1` o meno, SD 1.x, SD 2.x, SDXL e SD3 hanno un avviso,
    perché la guida di cui hanno bisogno è spenta (i modelli fatti per
    quella guida, come Turbo, Lightning, LCM e DMD, possono ignorarlo).
    Nello stesso cambio il contrasto della voce 31 non si giudica più nelle
    modifiche con immagini di riferimento.

    Provato qui: `test/resolution_plan_test.cpp` (27 controlli, senza modello
    né GPU, anche sul piano applicato alla richiesta con la definizione vera
    di SDXL; ventuno errori messi apposta nel piano, uno alla volta, vengono
    presi tutti) e due controlli nuovi in `test/step_guard_e2e.py`: una
    640x640 con il modello sintetico SD 1.x si compone a 512x512 e arriva a
    640x640 con il secondo passaggio, tenendo l'upscaler dato da riga di
    comando, e `--cfg-scale 1` dà l'avviso senza fermare niente. Senza la riga
    in `generation.cpp` i due controlli falliscono, con la riga passano tutti.
    Un terzo controllo nuovo, per la voce 31, prova che una richiesta
    sincrona (`/sdapi/v1/txt2img`) fermata dal guardiano riceve `422` con il
    codice `step_guard`, come dicono ora le tabelle degli errori di
    `examples/server/api.md` e di [convivenza_applicazioni.md](./convivenza_applicazioni.md).
    La prova sulla GPU è nella voce 33.
33. **La forza del secondo passaggio scende con l'ingrandimento** — la
    ricetta della voce 32 è stata provata sul PC di Francesco il 14 dicembre
    2026, con la release attuale e le opzioni scritte a mano (RTX 3060 Laptop
    da 6 GB, Pony V6 XL q8_0 con il VAE sdxl-vae-fp16-fix, seme 42, una scena
    anime con un castello e una donna vestita di bianco su una collina:
    1344x768, poi 3840x2176 con 15 passi Lanczos). La composizione resta e
    nessun soggetto si sdoppia, ma a forza 0,45 il castello al centro torna
    diverso (più scuro e gotico, pieno di guglie, senza la porta) e la luce
    diventa più fredda. Con la stessa immagine di partenza e forze più basse:

    | forza | immagine intera a 96x54 (correlazione / SSIM) | castello (correlazione / SSIM) | spostamento medio del colore (R / B) |
    |---|---|---|---|
    | 0,45 | 0,964 / 0,892 | 0,888 / 0,487 | −6,5 / +5,2 |
    | 0,35 | 0,979 / 0,933 | 0,916 / 0,542 | −3,9 / +4,4 |
    | 0,30 | 0,984 / 0,948 | 0,925 / 0,568 | −3,0 / +3,7 |

    A 0,35 e a 0,30 le torri principali restano quelle del primo passaggio e
    il secondo passaggio aggiunge ancora dettaglio; a 0,30 cambia meno anche
    il centro del castello. Ora la forza del piano è 0,45 fino a due volte la
    misura (in lato) e sopra è 0,9 diviso l'ingrandimento, mai sotto 0,25: per
    3840x2160 da 1344x768 (2,83 volte) è 0,32, fra le due forze provate. Una
    forza data con `--hires-denoising-strength` resta quella. Il tempo non
    dipende dalla forza: 39 s per il primo passaggio da solo, 379-387 s con il
    secondo, di cui circa 290 s per i 15 passi a 3840x2176 (circa 19 s l'uno).
    Il log diceva che la UNet voleva 3,8 GB con 3,2 liberi, ma in quei 3,8 c'era
    il margine di 1 GB: ne servivano 2,8, e `nvidia-smi` non ha mai superato 5,3
    GB su 6. Il passaggio è rimasto nella memoria della scheda, e i 19 s sono il
    calcolo a quella misura (qui c'era scritto che era andato avanti nella
    memoria condivisa: la voce 34 ha rifatto i conti).

    Provato qui: `test/resolution_plan_test.cpp` (29 controlli). I tre nuovi
    (0,45 fino a due volte, 0,32 per 3840x2160, mai sotto 0,25) falliscono con
    il codice di prima, e quattro errori messi apposta nella regola vengono
    presi tutti.
34. **Lo stop prima della memoria condivisa (`--shared-memory`)** — su
    Windows il driver di una scheda video non rifiuta un'allocazione che
    non ci sta: mette il resto nella RAM, che la scheda raggiunge dal bus
    PCIe. La generazione va avanti, molto più lenta, e un'allocazione
    successiva può chiudere il processo. Il motore lo evitava già dove
    aveva un tentativo più leggero (i tasselli della voce 30, l'unione
    delle LoRA a gruppi); negli altri casi, pesi compresi, avvisava e
    tentava lo stesso, come upstream. Francesco ha chiesto che non succeda
    più, senza tornare indietro sul codice di leejet. Ora il motore prova
    un tentativo più leggero che prima mancava, e se non basta si ferma
    prima di allocare e spiega il perché.

    Il tentativo nuovo è nella guida (`src/dgl/ops/predictor.cpp`). SD 1.x,
    SD 2.x e SDXL calcolano i due rami della guida, prompt e prompt
    negativo, insieme in un solo passaggio della UNet, che chiede il doppio
    dello spazio di calcolo (con il modello sintetico a 256x256: 61,9 MB
    insieme, 30,9 uno alla volta). Quando insieme non ci stanno, girano uno
    dopo l'altro fino alla fine del passaggio, con la stessa immagine di
    `--batched-cfg off`. Vale su ogni sistema e GPU: dove il driver
    rifiutava l'allocazione, prima la generazione falliva. Qui, come per i
    tasselli, conta anche il margine che la verifica tiene libero: il
    secondo passaggio a 3840x2176 della voce 33 sul PC di Francesco andrà
    un ramo alla volta, più lontano dal limite della scheda; quanto cambia
    il tempo si misura lì.

    La verifica della capacità resta quella di upstream, con la sua scala:
    svuota le cache, revoca il prefetch, toglie dalla scheda i pesi che il
    passo non usa, lascia lo spazio di lavoro delle altre sessioni. Solo
    dove, finita la scala, passava all'allocazione, `Residency` chiede a
    `stop_before_shared_memory()` (`src/weights/residency_shared_memory.cpp`).
    Le regole, senza GPU né driver, sono in `src/weights/shared_memory.*`:

    - **Dove.** `auto`, il predefinito, ferma solo dove i driver lo fanno:
      Windows, con CUDA e Vulkan. `stop` ferma su ogni scheda video e
      sistema, `allow` lascia fare al driver. Mai sulla CPU né su una GPU
      integrata, che nella RAM ci lavora comunque.
    - **Quando.** Solo se la richiesta, da sola, è più grande della memoria
      libera. Il margine che la verifica vorrebbe tenere (512 MB, 1 GB con
      CUDA su Windows) non conta: chi ci sta senza margine resta nella
      memoria della scheda. Il secondo passaggio a 3840x2176 della voce 33
      è il caso che ha deciso la regola: 3814 MB richiesti, di cui 1024 di
      margine, con 3232 liberi. Contando il margine, una generazione che
      sul PC di Francesco riesce sarebbe stata rifiutata.
    - **Prima di fermarsi** aspetta le operazioni in corso, svuota la cache
      dei buffer e rilegge la memoria per un secondo al massimo, perché un
      driver può mostrare tardi quella appena liberata, anche da un altro
      programma.

    Un modello più grande della scheda continua a funzionare: i pesi
    arrivano a pezzi, e lo stop scatta solo quando un pezzo e i suoi
    buffer insieme non ci stanno.

    L'errore è nuovo, `SD_ERROR_SHARED_MEMORY` (`shared_memory`, con lo
    stato `SD_STATUS_OUT_OF_MEMORY` che le applicazioni già gestiscono), e
    il messaggio dice chi ha chiesto la memoria e quanta, quanta è libera e
    chi tiene il resto (questo motore, gli altri programmi), quanto manca,
    cosa è già stato provato e cosa cambiare: la misura dell'immagine che
    dovrebbe starci, la CPU per l'encoder di testo o per il VAE, chiudere
    gli altri programmi se può bastare. Un esempio è in
    [performance.md](./guides/performance.md#stay-out-of-shared-memory---shared-memory).
    `sd-server` risponde subito `503`, con `Retry-After`, e tiene il modello
    caricato: un profilo più leggero non aggiungerebbe niente a quello che
    il motore ha già provato, e la CPU ci metterebbe ore. La calibrazione
    (voce 29) tratta una prova fermata come una prova senza memoria, e
    passa al profilo dopo.

    Provato qui, senza GPU: `test/fake_gpu.h` è una scheda simulata che
    calcola con la CPU, conta i byte e, come i driver di Windows, non
    rifiuta mai un'allocazione; dice però quanti ne sono finiti nella
    memoria condivisa, cosa che un driver vero non dice.
    `test/shared_memory_test.cpp` (32 controlli) ci fa girare la residenza
    dei pesi vera, `test/shared_memory_e2e.cpp` (11 controlli) generazioni
    intere con il modello sintetico. Con 40 MB liberi su 1 GB il motore di
    prima andava avanti con 161 MB nella memoria condivisa; ora si ferma con
    zero, e lo stesso contesto riprende quando il posto torna. Dove un ramo
    della guida ci sta e due no, la generazione che si fermava ora arriva in
    fondo. Diciannove errori messi apposta nella libreria, uno alla volta,
    vengono presi tutti. Un vero `sd-server` con la scheda simulata dentro
    risponde `503` `shared_memory` in un secondo e mezzo, anche a un job
    DGL, e resta sul suo profilo con il modello caricato. **Non provato**:
    una GPU vera, e Windows, dove `auto` si accende.

Passaggi previsti e non ancora svolti: collaudo del workflow di release sui
runner GitHub, prova di `--multi-gpu` su una macchina con due GPU, generazione
con un modello reale (inclusa la memory guard e la discesa di profilo del server
sotto pressione vera), prova del cambio di device del server dopo un guasto vero
(voce 24) su una macchina con più GPU, prova della convivenza con un'altra applicazione sulla
stessa GPU (scenari in [convivenza_applicazioni.md](./convivenza_applicazioni.md),
sezione 5), prova di `termico.py` su una GPU NVIDIA reale e su Windows e del
guardiano della guida sugli agenti con una GPU vera sotto carico, test su
CUDA/Vulkan e su Windows (il ramo Windows della
memoria di sistema ha girato solo nella calibrazione della voce 29), prova della salute
dei device (voce 26) su GPU vere, con uno split a livelli fra la scheda
discreta e la GPU integrata e `termico.py --segnala` su una NVIDIA reale,
taratura dei valori della salute dei device, taratura delle
soglie di `--profile auto` e dei preset della sezione 3.6, prova dei tasselli
automatici (voce 30) su una GPU vera con poca memoria, prova del guardiano dei
passi e del guardiano di partenza (voci 31 e 32) con un motore nuovo su una GPU
vera (la soglia è tarata lì, ma le generazioni si sono fermate e ripianificate
davvero solo sulla CPU), prova dello stop prima della memoria condivisa e della
guida un ramo alla volta (voce 34) su una GPU vera con Windows, e il livello di
astrazione `ImageRuntime` nell'applicazione ospite (fuori da questo
repository).
