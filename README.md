![Uploading FACE-CLASSIFIER-3.png…]()

# Face Classifier & Forensic Reporter

Strumento Python per **scansionare una directory di immagini e/o video**, rilevare tutti i visi con **ArcFace** (via InsightFace), raggrupparli per **identità** tramite clustering, e produrre un **report HTML standalone** consultabile in due modalità: *Normale* e *Forensic*.

Include una **GUI Tkinter** con preview live dei visi durante l'analisi, galleria post-elaborazione raggruppata per identità ed editor dei nomi degli ID.

## Caratteristiche principali

- **Detection + landmark + embedding** in un colpo solo (modello `buffalo_l` di InsightFace, basato su ArcFace + RetinaFace + 106 landmark 2D).
- **Clustering automatico** dei visi per identità (DBSCAN su distanza coseno degli embedding L2-normalizzati).
- **Annotazione personalizzata**:
  - Tag viso giallo acceso con **solo i 4 angoli** del rettangolo, *non* la linea continua.
  - Tutti i **106 face landmark** disegnati come puntini gialli.
  - Etichetta `ID nnn` sopra ogni viso.
- **Report HTML standalone** (singolo file, immagini in base64) con:
  - Sezione collassabile per ogni ID viso.
  - Per ogni viso vengono mostrati il **fotogramma originale** *e* il **frame annotato** affiancati.
  - Per i video: numero di frame e timestamp.
  - **Due modalità** selezionabili con pulsanti: **Normale** (immagini ad alta qualità) e **Forensic** (immagini ricompresse + hash SHA-256 di file sorgente e immagine annotata).
  - **Editor nomi integrato**: pulsante "Modifica nomi" che apre un modal per rinominare gli ID (es. `ID 000` → `Mario Rossi`) e scaricare un HTML aggiornato.
- **GUI Tkinter** con:
  - Preview live dei visi mano a mano che vengono rilevati
  - Galleria post-elaborazione raggruppata per cluster
  - Editor nomi che scrive direttamente nel report
  - Log colorato + due progress bar (file totali e frame del video corrente)
- Supporta immagini (`jpg, jpeg, png, bmp, tif, tiff, webp`) e video (`mp4, avi, mov, mkv, webm, m4v, mpg, mpeg`).

## File del progetto

```
face_classifier.py       Worker: detection, clustering, generazione report
face_classifier_gui.py   GUI Tkinter (lancia il worker come subprocess)
requirements.txt         Dipendenze pip
README.md                Questo file
LICENSE                  MIT (vedi nota in fondo sui modelli)
```

## Installazione

```bash
python -m venv .venv
source .venv/bin/activate          # Linux/macOS
# .venv\Scripts\activate           # Windows / cmd
# .venv\Scripts\Activate.ps1       # Windows / PowerShell

pip install -r requirements.txt
```

Al primo avvio InsightFace scarica automaticamente il modello `buffalo_l` (~300 MB) in `~/.insightface/models/`.

### GPU (opzionale, fortemente consigliata per video lunghi)

Per usare la GPU NVIDIA:

```bash
pip uninstall onnxruntime
pip install onnxruntime-gpu
```

Servono CUDA Toolkit + cuDNN compatibili con la versione di `onnxruntime-gpu` installata. Verifica con:

```python
import onnxruntime as ort
print(ort.get_available_providers())
```

Devi vedere `CUDAExecutionProvider`. Se compaiono errori del tipo *"cudnn64_X.dll missing"* significa che la versione di cuDNN installata non è compatibile con la versione di onnxruntime-gpu.

Se la GPU non è disponibile, il programma rileva il problema e ricade automaticamente su CPU (più lento ma funziona).

## Uso

### Da GUI (consigliato)

```bash
python face_classifier_gui.py
```

Si apre una finestra con due tab:

- **Analisi**: seleziona sorgente e cartella output, regola i parametri, premi *Avvia analisi*. Sul pannello destro vedi le preview live dei visi rilevati. Le due progress bar mostrano file processati e frame del video corrente.
- **Galleria & Nomi** (popolata dopo l'analisi): per ogni identità trovata vedi le thumbnail dei visi e un campo "Nome". Compila i nomi e premi *Applica nomi al report*: il file `report.html` viene riscritto con i nomi assegnati.

Le impostazioni vengono salvate in `~/.face_classifier_gui.json` e ricaricate al riavvio.

### Da CLI

```bash
python face_classifier.py /percorso/alle/evidenze -o ./output_caso_001
```

Apri poi `output_caso_001/report.html` nel browser.

### Opzioni CLI

| Opzione           | Descrizione                                                   | Default          |
|-------------------|---------------------------------------------------------------|------------------|
| `source`          | Directory (o singolo file) da analizzare                      | —                |
| `-o, --output`    | Directory di output                                           | `./face_report`  |
| `--frame-step N`  | Per i video estrae 1 frame ogni N frame                       | `30`             |
| `--eps F`         | Soglia DBSCAN sulla distanza coseno                           | `0.45`           |
| `--min-samples N` | min_samples DBSCAN (1 = anche i visi singoli formano ID)      | `1`              |
| `--det-size N`    | Dimensione input del detector (px)                            | `640`            |
| `--gpu N`         | ctx_id GPU (0, 1, ...) oppure `-1` per CPU                    | `0`              |
| `--json`          | Salva anche `report.json` con i metadata                      | off              |
| `--live-dir DIR`  | Salva mini-preview annotate in DIR (per integrazione con GUI) | off              |

### Esempi pratici

Video lunghi su CPU, campiona 1 frame ogni 3 secondi a 30 fps:
```bash
python face_classifier.py ./evidenze --frame-step 90 --det-size 480
```

Soglia di clustering più stretta (più ID separati):
```bash
python face_classifier.py ./evidenze --eps 0.35
```

## Modalità Normale vs Forensic

Nel report HTML i due pulsanti in alto a destra cambiano:

- **Normale**: immagini JPEG q=88, hash nascosti per leggibilità.
- **Forensic**: immagini ricompresse JPEG q=55 + sotto ogni viso compaiono:
  - **SHA-256 del file sorgente** (chain of custody)
  - **SHA-256 dell'immagine annotata** generata
  - Percorso completo, bounding box, score di detection, frame index e timestamp per i video

## Output

```
output_dir/
├── report.html              ← report HTML standalone (le immagini sono dentro come base64)
├── report.json              ← metadata strutturati (sempre quando si usa la GUI)
└── _live_previews/          ← mini-preview annotate per la galleria
    ├── face_000000.jpg
    ├── face_000001.jpg
    └── ...
```

Il `report.html` può essere distribuito da solo (è autocontenuto). Le altre cartelle servono alla GUI per la galleria.

## Note tecniche

- Per ogni viso si genera un **crop con padding** del frame originale (non l'intero frame) per mantenere il file HTML gestibile anche con molti visi.
- ArcFace produce embedding a **512 dimensioni** L2-normalizzati; DBSCAN usa metrica coseno.
- L'ordine degli ID è per **frequenza decrescente**: l'identità che compare più spesso è `ID 000`.
- I `face_uid` nel `report.json` sono ID progressivi univoci di scoperta (indipendenti dal cluster), usati per correlare ogni record alla sua mini-preview in `_live_previews/`.

---

## ⚠️ Disclaimer

> **1. Modelli pre-addestrati**
> Questo software utilizza il modello InsightFace "buffalo_l", distribuito dagli autori di InsightFace per soli **scopi di ricerca non commerciale**. Per usi commerciali è necessario sostituirlo con modelli sotto licenza appropriata oppure re-trained su dataset con diritti acquisiti.
>
> **2. Privacy e protezione dei dati**
> Il riconoscimento facciale è un trattamento di **dati biometrici** ai sensi del GDPR (Reg. UE 2016/679, art. 9) e di normative nazionali equivalenti. L'utilizzo di questo software per analizzare immagini di persone identificabili richiede una **base giuridica idonea** (consenso esplicito, obbligo legale, indagine giudiziaria autorizzata, interesse pubblico rilevante, ecc.). È **responsabilità esclusiva dell'utente** garantire la conformità normativa, inclusi gli obblighi di informativa, registro dei trattamenti e DPIA dove richiesta.
>
> **3. AI Act (UE)**
> Con la piena applicazione del Regolamento (UE) 2024/1689 ("AI Act"), alcuni usi del riconoscimento biometrico — in particolare l'identificazione biometrica remota in tempo reale in spazi pubblici e la categorizzazione biometrica per dedurre opinioni politiche, orientamento, ecc. — sono **limitati o vietati**. L'utente deve verificare le restrizioni applicabili al proprio caso d'uso e giurisdizione.
>
> **4. Nessuna garanzia**
> Il software è fornito **"as is"**, senza alcuna garanzia di accuratezza, completezza o adeguatezza a uno scopo specifico. I risultati del riconoscimento facciale possono contenere falsi positivi e falsi negativi: **non costituiscono prova in sé** e devono sempre essere verificati da personale qualificato. Gli autori declinano ogni responsabilità per uso improprio o non conforme alle normative vigenti.

---

## Licenza

Il **codice sorgente** di questo progetto è rilasciato sotto licenza **MIT** (vedi file `LICENSE`).

Le **dipendenze** (InsightFace, ONNX Runtime, OpenCV, scikit-learn, Pillow, NumPy) sono distribuite con le proprie licenze indipendenti.

I **modelli pre-addestrati** scaricati e usati dal programma (InsightFace `buffalo_l`) hanno licenza **non commerciale / ricerca**. Questo vincolo si propaga: anche se il codice è MIT, l'uso commerciale del programma con i modelli di default non è consentito senza acquisire diritti o sostituire i modelli.

---

## Crediti

- [InsightFace](https://github.com/deepinsight/insightface) per ArcFace, RetinaFace e i modelli pre-addestrati
- [ONNX Runtime](https://onnxruntime.ai/) per l'inferenza
- [OpenCV](https://opencv.org/), [scikit-learn](https://scikit-learn.org/), [Pillow](https://python-pillow.org/), [NumPy](https://numpy.org/)
