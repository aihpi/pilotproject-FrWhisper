# Fine-Tuning Whisper für französische Sprache

> **Hinweis:** Für die Nutzung von fine-tuned Modellen zur Transkription siehe [README.md](README.md).

## Inhaltsverzeichnis

1. [Preambel](#1-preambel)
   - [1.1. Anforderungen](#11-anforderungen)
   - [1.2. Modellversionen](#12-modellversionen)
2. [Ausgangsdaten](#2-ausgangsdaten)
3. [Die V3-Pipeline](#3-die-v3-pipeline)
   - [3.1. Stufen](#31-stufen)
   - [3.2. Regeln des Datensatzes](#32-regeln-des-datensatzes)
   - [3.3. Training, Validierung und Held-out-Set](#33-training-validierung-und-held-out-set)
   - [3.4. Fine-Tuning](#34-fine-tuning)
   - [3.5. Ohne SLURM](#35-ohne-slurm)
4. [Modelle vergleichen](#4-modelle-vergleichen)
5. [Veröffentlichung](#5-veröffentlichung)
6. [Tests](#6-tests)
7. [Sonstiges](#7-sonstiges)

---

## 1. Preambel

Dieses Dokument beschreibt das Fine-Tuning eines Whisper-Modells für französische Sprache mit dem [LangAge](https://www.uni-potsdam.de/en/langage-corpora/access-to-corpus)-Korpus und [ESLO](http://eslo.huma-num.fr/)-Daten. Das resultierende Modell transkribiert Interjektionen, Wortwiederholungen und abgebrochene Wörter.

Der Fine-Tuning-Prozess kombiniert zwei französische Sprachdatensätze:
- **LangAge-Korpus**: biographische Interviews mit älteren Sprecherinnen und Sprechern
- **ESLO-Daten**: soziolinguistische Interviews (ESLO 1 und ESLO 2; Altersgruppen 26 bis 46 Jahre und ab 65 Jahren)

Die `.sbatch`-Skripte sind für den HPI-Cluster geschrieben und setzen SLURM voraus. Jede Zeile mit der Markierung `# ADJUST:` (Account, QOS, Partition, GPU-Typ, Ressourcen) muss für einen anderen SLURM-Cluster angepasst werden.

### 1.1. Anforderungen

Um sicherzustellen, dass über verschiedene Betriebssysteme und Maschinen hinweg die gleichen Anforderungen erfüllt sind, wird das Anlegen einer *virtual environment* empfohlen. Diese lässt sich mit UV einrichten.

```bash
$ which uv || echo "UV not found" # überprüft die UV Installation
```

Sollte UV nicht installiert sein, lässt es sich wie folgt installieren:

```bash
$ curl -LsSf https://astral.sh/uv/install.sh | sh
```

Anschließend kann die virtuelle Umgebung erstellt und aktiviert werden:

```bash
$ uv venv .venv # erstellt eine virtual environment mit dem Namen ".venv"
$ source .venv/bin/activate # aktiviert die virtual environment
```

Dann werden die benötigten Pakete installiert. UV sorgt dafür, dass die exakten Versionen installiert werden:

```bash
(.venv)$ uv sync --active  # installiert exakte Versionen
```

### 1.2. Modellversionen

| Version | Stand | Unterschied |
|---|---|---|
| V1 | November 2025 | Erstes Modell. Das 16-kHz-Audio der Stereo-Aufnahmen (ESLO und 52 LangAge-Aufnahmen) war verlangsamt. |
| V2 | Juni 2026 | ESLO-Audio korrigiert. Das LangAge-Audio der Stereo-Aufnahmen blieb fehlerhaft. |
| V3 | Dezember 2026 | Alle Aufnahmen neu aus den Originalen resampelt. Segmente nach dem Ende gekürzter Audiodateien, Segmente mit überlappender Sprache und drei fehlerhafte Aufnahmen entfernt. Vier korrigierte TextGrids. Held-out-Set aus ganzen Aufnahmen. |

Dieses Dokument beschreibt V3. Die Skripte von V1 und V2 liegen in [scripts/archive/](scripts/archive/).

---

## 2. Ausgangsdaten

Downloade oder hinterlege die LangAge- und die ESLO-Daten (Audio und Transkripte) in den folgenden beiden Ordnern:

```bash
(.venv)$ mkdir -p data/LangAge
(.venv)$ mkdir -p data/ESLO
```

**TRS zu TextGrid.** Falls die TextGrid-Dateien nicht vorhanden sind oder aktualisiert werden müssen, konvertiere die TRS-Dateien zu TextGrids:

```bash
(.venv)$ python scripts/trs2tg.py data/LangAge
```

**ESLO-TextGrids im LangAge-Format.** ESLO-TextGrid-Dateien müssen für die einheitliche Verarbeitung in das LangAge-Format konvertiert werden. Das Skript überschreibt die originalen ESLO-TextGrids.

```bash
(.venv)$ python scripts/transformTextgrids2LangAgeFormat.py --input data/ESLO
```

**Was die Pipeline außerdem erwartet.** Die V3-Pipeline baut auf drei Ordnern früherer Versionen auf. Sie müssen vorhanden sein:

| Ordner | Inhalt | Entstanden mit |
|---|---|---|
| `data/ESLOLangAgeCombined16kHz` | Referenzordner: je Aufnahme ein TextGrid und eine WAV-Datei (Links auf LangAge und ESLO). Die Pipeline übernimmt daraus die Liste der Aufnahmen und die TextGrids, nicht das Audio. | V1 |
| `data/ESLO16kHz_v2` | Korrigiertes ESLO-Audio, 16 kHz mono | `scripts/archive/v2_build_dataset.sbatch` |
| `data/ESLOLangAgeDataSet_v2` | Datensatz von V2. Sein Test-Split legt fest, welche Segmente zur Validierung gehören. | `scripts/archive/v2_build_dataset.sbatch` |

Korrigierte TextGrids einzelner Aufnahmen liegen in einem eigenen Ordner (bei V3: `data/LangAge_TextGrids_2026-12-03` mit a011a, a065a, c026a und c037a). Sie ersetzen die TextGrids des Referenzordners.

---

## 3. Die V3-Pipeline

### 3.1. Stufen

Jede Stufe ist ein SLURM-Job. Die Jobs werden im Projektordner abgeschickt, in dieser Reihenfolge; jeder Job braucht das Ergebnis des vorigen.

| Stufe | Job | Skript | Eingabe | Ausgabe |
|---|---|---|---|---|
| 1 | `scripts/v3_resample.sbatch` | `resample_from_source.py` | `data/LangAge` | `data/LangAge16kHz_v3` |
| 2 | `scripts/v3_build_dataset.sbatch` | `build_combined_dir.py`, `Textgrids2DatasetBatch.py` | Referenzordner, `data/ESLO16kHz_v2`, `data/LangAge16kHz_v3`, korrigierte TextGrids | `data/ESLOLangAgeCombined16kHz_v3`, `data/ESLOLangAgeDataSet_v3` |
| 3 | `scripts/v3_logmel.sbatch` | `Dataset2LogMelSpecBatch.py` | `data/ESLOLangAgeDataSet_v3` | `data/ESLOLangAgeLogMelSpec_v3` |
| 4 | `scripts/v3_splits.sbatch` | `make_splits.py` | beide Datensätze, `scripts/v3_holdout_recordings.txt`, `data/ESLOLangAgeDataSet_v2` | `data/ESLOLangAgeLogMelSpec_v3_split`, `data/ESLOLangAgeDataSet_v3_holdout`, `data/ESLOLangAgeDataSet_v3_validation` |
| 5 | `scripts/v3_train.sbatch` | `finetune_whisper_from_LogMEL.py` | `data/ESLOLangAgeLogMelSpec_v3_split` | `FrisperWhisper/largeV3-v3` |
| 6 | `scripts/v3_compare.sbatch` | `compare_models_quick.py` | `data/ESLOLangAgeDataSet_v3_holdout`, Modelle | `results/v3_comparison_holdout.csv` |

```bash
$ sbatch scripts/v3_resample.sbatch
$ sbatch scripts/v3_build_dataset.sbatch
$ sbatch scripts/v3_logmel.sbatch
$ sbatch scripts/v3_splits.sbatch
$ sbatch scripts/v3_train.sbatch
$ sbatch scripts/v3_compare.sbatch
```

Alle Pfade sind Standardwerte von Umgebungsvariablen und lassen sich beim Abschicken überschreiben, zum Beispiel:

```bash
$ sbatch --export=ALL,INPUT_DATASET=data/MeinDatensatz,OUTPUT_DATASET=data/MeinLogMel scripts/v3_logmel.sbatch
```

Die Variablen stehen jeweils im unteren Teil des Skripts (`SOURCE`, `DEST`, `REFERENCE`, `ESLO_WAV`, `LANGAGE_WAV`, `TEXTGRIDS`, `COMBINED`, `DATASET`, `INPUT_DATASET`, `OUTPUT_DATASET`, `RAW`, `LOGMEL`, `HOLDOUT`, `DATASET_PATH`, `OUTPUT_DIR`, `GRAD_ACCUM`, `MAX_STEPS`, `EVAL_STEPS`, `EARLY_STOPPING_PATIENCE`, `V3`, `MODELS`, `N`, `OUT`, `MAX_REPEATS`).

### 3.2. Regeln des Datensatzes

**Audio.** Stufe 1 resampelt jede Aufnahme aus dem Original auf 16 kHz mono; Dauer und Tonhöhe bleiben erhalten. Das ESLO-Audio stammt aus `data/ESLO16kHz_v2`.

**Segmente.** `Textgrids2DatasetBatch.py` schneidet je TextGrid-Intervall ein Segment und entfernt:

- alle Segmente der Interviewerin oder des Interviewers (Tier `spk1`)
- leere Segmente und Segmente unter 100 ms
- Segmente mit `(buzz)` (anonymisierte Stelle), mit Annotationen in Klammern (zum Beispiel `(rir)`, `(pau)`) und mit `XXX` (unverständliches Wort)
- Segmente, die nach dem Ende der Audiodatei enden (gekürzte Aufnahmen)
- Segmente mit überlappender Sprache: jedes Segment, das sich zeitlich mit einem Segment einer anderen Person derselben Aufnahme überschneidet. Beide Segmente entfallen, auch wenn die andere Person die Interviewerin oder der Interviewer ist. Eine gemeinsame Grenze ist keine Überschneidung.
- sechs Aufnahmen vollständig:

| Aufnahme | Grund |
|---|---|
| `b018a` | Ton nur in den ersten drei Minuten, danach Stille |
| `c019a` | dieselbe Audiodatei wie `c018a` |
| `ESLO1_ENT_65plus_131` | Transkript passt nicht zum Audio |
| `d048a`, `e025a`, `h015a` | schwer verständlich; nicht in Training und Validierung. Das Paper wertet sie zusammen mit dem Held-out-Set aus. |

Der Job schreibt je Aufnahme die Zahl der entfernten Segmente in sein Log (`DROPPED_OVERLAP`, `DROPPED_AFTER_END`).

### 3.3. Training, Validierung und Held-out-Set

`make_splits.py` teilt den Datensatz in drei Mengen:

- **Held-out-Set**: alle Segmente der acht Aufnahmen in `scripts/v3_holdout_recordings.txt`. Das Modell sieht diese Aufnahmen nie. Die Liste ist fest; ihre Herkunft steht im Kopf der Datei.
- **Validierung**: die Segmente, die im Test-Split des V2-Datensatzes waren (dort zufällig je Segment gezogen, 20 %), ohne die Held-out-Aufnahmen. Auf dieser Menge wird während des Trainings der Loss berechnet.
- **Training**: alle übrigen Segmente.

Training und Validierung teilen sich Aufnahmen und Personen. Unabhängig auf der Ebene der Aufnahmen ist nur das Held-out-Set. Bei V3: 68.819 Segmente für das Training, 17.217 für die Validierung, 4.042 im Held-out-Set (mit den drei schwer verständlichen Aufnahmen: 5.012 in 11 Aufnahmen).

In den gespeicherten Datensätzen heißt der Split der Validierung `test`, weil das Training und der Vergleich ihn unter diesem Namen lesen.

`make_splits.py` findet ein Test-Segment von V2 über Aufnahme, Sprecher-Tier und Intervallnummer wieder. In Aufnahmen mit korrigiertem TextGrid kann dieselbe Nummer eine andere Äußerung bezeichnen; das Segment bleibt ein Validierungssegment. Das Skript gibt aus, wie viele Validierungssegmente einen anderen Text haben als in V2. Bei V3 sind es 76 von 17.217: 56 andere Äußerungen in `c026a` und `c037a`, 20 korrigierte Transkripte in `a011a`.

### 3.4. Fine-Tuning

`scripts/v3_train.sbatch` enthält alle Werte:

| Einstellung | Wert |
|---|---|
| Ausgangsmodell | `openai/whisper-large-v3` |
| GPUs | 2 H100, Batch-Größe 1 je GPU, Gradient Accumulation 32 (64 Segmente je Schritt) |
| Lernrate | 1.5e-5, linearer Verlauf, 1.000 Warm-up-Schritte |
| Weight Decay | 0.05 |
| Gradient Clipping | 0.5 |
| Schritte | höchstens 10.000; Evaluation und Checkpoint alle 500 Schritte |
| Early Stopping | auf dem Validierungs-Loss, Geduld 12 Evaluationen |
| Checkpoints | alle bleiben erhalten; der beste nach Validierungs-Loss steht als `best_model_checkpoint` in `trainer_state.json` des letzten Checkpoints |
| Präzision | bf16 |

Mit einer anderen GPU-Zahl müssen `--gres`, `--num_gpus` und `GRAD_ACCUM` zusammen geändert werden. Auf 4 H100 ist der Job im Dezember 2026 zweimal bei Schritt 0 abgebrochen (`NCCL Error 1` in `DataParallel`); auf 2 H100 läuft er.

Der Job kann jederzeit erneut in die Warteschlange gestellt werden: Liegen Checkpoints im Ausgabeordner, setzt er beim letzten fort.

**Ergebnis von V3.** Der Lauf endete bei Schritt 8.000. Der Validierungs-Loss war bei Schritt 2.000 am niedrigsten (0,266) und stieg danach, während der Trainings-Loss weiter fiel. Das veröffentlichte Modell ist deshalb `FrisperWhisper/largeV3-v3/checkpoint-2000`.

### 3.5. Ohne SLURM

Dieselben Schritte lassen sich direkt aufrufen. Die Beispiele zeigen die Aufrufe der Jobs; Prozess- und Batch-Zahlen hängen von der Maschine ab.

```bash
(.venv)$ python scripts/resample_from_source.py -i data/LangAge -o data/LangAge16kHz_v3 -p 16

(.venv)$ python scripts/build_combined_dir.py \
    --reference data/ESLOLangAgeCombined16kHz \
    --eslo-wav-dir data/ESLO16kHz_v2 \
    --langage-wav-dir data/LangAge16kHz_v3 \
    --textgrid-dir data/LangAge_TextGrids_2026-12-03 \
    -o data/ESLOLangAgeCombined16kHz_v3

(.venv)$ python scripts/Textgrids2DatasetBatch.py \
    -f data/ESLOLangAgeCombined16kHz_v3 \
    -o data/ESLOLangAgeDataSet_v3 \
    -n 120 --batch_size 500 --audio_batch_processes 8

(.venv)$ python scripts/Dataset2LogMelSpecBatch.py \
    -i data/ESLOLangAgeDataSet_v3 \
    -o data/ESLOLangAgeLogMelSpec_v3 \
    --model_size large-v3 --num_cpus 100 --batch_size 400 \
    --writer_batch_size 100 --max_memory_per_worker 4.0 --shuffle_seed 42

(.venv)$ python scripts/make_splits.py -i data/ESLOLangAgeLogMelSpec_v3 \
    --holdout-file scripts/v3_holdout_recordings.txt \
    --out-split data/ESLOLangAgeLogMelSpec_v3_split

(.venv)$ python scripts/make_splits.py -i data/ESLOLangAgeDataSet_v3 \
    --holdout-file scripts/v3_holdout_recordings.txt \
    --out-holdout data/ESLOLangAgeDataSet_v3_holdout \
    --out-validation data/ESLOLangAgeDataSet_v3_validation

(.venv)$ python scripts/finetune_whisper_from_LogMEL.py \
    --dataset_path data/ESLOLangAgeLogMelSpec_v3_split \
    --output_dir FrisperWhisper/largeV3-v3 \
    --model_size large-v3 --num_gpus 2 \
    --per_device_train_batch_size 1 --gradient_accumulation_steps 32 \
    --learning_rate 1.5e-5 --warmup_steps 1000 --max_steps 10000 \
    --save_steps 500 --eval_steps 500 --weight_decay 0.05 --max_grad_norm 0.5 \
    --metric_for_best_model loss --early_stopping_patience 12 \
    --save_total_limit 0 --bf16
```

`--resume_from_checkpoint True` setzt beim letzten Checkpoint des Ausgabeordners fort; ein Ordnername wie `checkpoint-1000` setzt bei diesem fort.

---

## 4. Modelle vergleichen

### 4.1. WER auf dem Held-out-Set

`scripts/v3_compare.sbatch` transkribiert einen Datensatz mit mehreren Modellen (Standard: Whisper Large V3, FrWhisper V1, V2 und V3) und schreibt zwei Dateien: die WER je Modell (gesamt, ESLO, LangAge) und die Transkripte je Segment (`..._segments.csv`), damit sich die WER nach anderen Regeln neu berechnen lässt.

```bash
$ sbatch scripts/v3_compare.sbatch
$ sbatch --export=ALL,DATASET=data/ESLOLangAgeDataSet_v3_validation,N=1000,OUT=results/v3_comparison_validation.csv scripts/v3_compare.sbatch
```

Die WER folgt den Regeln des Papers (`scripts/wer_rules.py`), damit Modelle mit verschiedenen Schreibkonventionen fair verglichen werden:

- Annotationen in Klammern im Goldstandard zählen nicht.
- `XXX` und abgebrochene Wörter (`fê()`) im Goldstandard sind frei: Was das Modell dafür schreibt, ist kein Fehler.
- Apostroph und Bindestrich sind Wortgrenzen; Zahlen in Ziffern werden ausgeschrieben; Kleinschreibung; keine Satzzeichen.
- Angegeben wird die gepoolte WER: alle Wortfehler geteilt durch alle Wörter des Goldstandards.

Mit `MAX_REPEATS` (Standard 8) schreibt kein Modell dieselbe Tokenfolge öfter als achtmal hintereinander. Ohne diese Grenze wiederholt FrWhisper in wenigen Segmenten ein oder zwei Wörter bis zur Längengrenze der Ausgabe. `MAX_REPEATS=0` schaltet die Grenze ab.

Die WER, die das Training selbst ausgibt, verwendet eine einfachere Normalisierung und keine Grenze für Wiederholungen. Sie ist mit diesen Werten nicht vergleichbar.

### 4.2. Vergleichstabelle je Segment

`run_whisper_comparison.py` vergleicht Whisper Large V3 mit einem fine-tuned Modell auf einem Ordner mit TextGrid- und Audio-Dateien und schreibt eine CSV-Datei mit Metadaten und Metriken je Segment:

```bash
(.venv)$ python scripts/run_whisper_comparison.py \
    --input data/ESLOLangAgeCombined16kHz_v3 \
    --output results/comparison_v3 \
    --fine_tuned_model FrisperWhisper/largeV3-v3/checkpoint-2000 \
    --dataset data/ESLOLangAgeDataSet_v3 \
    --cpus 32 \
    --gpus 2 \
    --batch_size 16 \
    --transcription_batch_processes 8 \
    --steps all
```

Als SLURM-Job: `sbatch scripts/run_whisper_comparison.sbatch` (die Pfade sind Umgebungsvariablen im Skript).

**Parameter**

- `--input`: Eingabeverzeichnis mit TextGrid- und Audio-Dateien (erforderlich)
- `--output`: Ausgabeverzeichnis für Ergebnisse (erforderlich)
- `--fine_tuned_model`: Pfad zum fine-tuned Whisper-Modell einschließlich Checkpoint-Ordner (erforderlich)
- `--dataset`: Pfad zum Hugging Face Dataset (optional). Fügt `train` und `test` Spalten zur CSV hinzu
- `--cpus`: Anzahl CPU-Kerne (Standard: 8)
- `--gpus`: Anzahl GPUs (Standard: 2). Multi-GPU wird unterstützt
- `--batch_size`: Batch-Größe für Transkription (Standard: 32)
- `--transcription_batch_processes`: Anzahl paralleler Batch-Prozesse (Standard: 4)
- `--steps`: Pipeline-Schritte (`all`, `metadata`, `transcription`, `metrics`; Standard: `all`)
- `--file_limit`: Dateien-Limit für Tests (optional)
- `--resume_from_transcriptions`: Fortsetzen von existierenden Transkriptionen (optional)

**Output-Dateien**

- **`whisper_comparison_results.csv`**: Hauptdatei mit allen Ergebnissen
- **`whisper_comparison_results_sample.csv`**: Erste 100 Zeilen zur schnellen Inspektion
- **`whisper_comparison_results_intermediate/`**: Zwischendateien (JSON)

**CSV-Spalten**

- Metadaten: `filename`, `speaker_id`, `interview_number`, `startTime`, `endTime`, `interval`, `gender`, `dialect`, `segment_duration`, `train`, `test`
- Transkripte: `transcript_original` (aus dem TextGrid), `transcript_fine_tuned`
- Metriken: `WER_*`, `CER_*`, `BLEU_*`. Diese Werte verwenden die einfache Normalisierung des Skripts, nicht die Regeln aus 4.1.
- Marker-Spalten: binäre Indikatoren für Interjektionen (`ah`, `euh`, etc.) und spezielle Muster (`(buzz)`, `XXX`, etc.)

---

## 5. Veröffentlichung

**Modell.** `scripts/upload_model.py` lädt einen Checkpoint und die Model Card auf den Hugging Face Hub und setzt einen Tag. Es überträgt nur die Dateien, die zur Inferenz nötig sind. Ohne `--yes` zeigt es nur, was es hochladen würde.

```bash
(.venv)$ python scripts/upload_model.py \
    --checkpoint FrisperWhisper/largeV3-v3/checkpoint-2000 \
    --card publication/model_card_v3.md --tag v3
```

**Datensatz.** `scripts/make_publication_subset.sbatch` schreibt die Teilmenge für die Veröffentlichung nach `publication/FrWhisper-subset`: alle ESLO-Aufnahmen des Datensatzes und 56 LangAge-Aufnahmen, Transkripte und Audio als Parquet-Dateien. Die Splits sind die des Modells: `train`, `validation` und `test` (die Held-out-Aufnahmen, soweit sie zur Teilmenge gehören). Der Ordner darf keine Parquet-Dateien eines früheren Laufs enthalten. Eine vorhandene Dataset Card (`README.md`) wird nicht überschrieben; ihre Zeilenzahlen müssen von Hand angepasst werden.

`scripts/upload_dataset.py` ersetzt den Inhalt des Datensatzes auf dem Hub durch diesen Ordner. Sichtbarkeit und Zugangsbeschränkung eines vorhandenen Datensatzes bleiben unverändert, solange weder `--private`, `--public` noch `--gated` angegeben ist. Ohne `--yes` zeigt es nur, was es hochladen würde.

```bash
$ sbatch scripts/make_publication_subset.sbatch
(.venv)$ python scripts/upload_dataset.py --folder publication/FrWhisper-subset          # Probelauf
(.venv)$ python scripts/upload_dataset.py --folder publication/FrWhisper-subset --yes    # Upload
```

Beide Upload-Skripte brauchen ein Token mit Schreibrecht für die Organisation (`HF_TOKEN` oder `huggingface-cli login`).

---

## 6. Tests

```bash
$ uv run --with pytest pytest tests -o addopts=""
```

Die Tests prüfen das Resampling, die Segmentregeln (Ende der Audiodatei, überlappende Sprache), den Link-Ordner, die Aufteilung, die WER-Regeln und die Dateilisten der Upload-Skripte. Sie brauchen keine Daten und keine GPU.

---

## 7. Sonstiges

**Daten-Anomalien erkennen.** Das folgende Skript sucht in TextGrid-Dateien nach Intervallen mit 0 ms Länge und nach überlappenden Zeitstempeln und schreibt zwei CSV-Dateien:

```bash
(.venv)$ python scripts/extract_empty_intervals_and_overlaps.py -f input_folder -o output_folder
```

**Archiv.** [scripts/archive/](scripts/archive/) enthält die Skripte von V1 und V2. Sie werden nicht mehr gepflegt.
