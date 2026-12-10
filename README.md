<div style="background-color: #ffffff; color: #000000; padding: 10px;">
<img src="img/logo_aisc_bmftr.jpg">
</div>

# FrWhisper: Transkription mit Fine-Tuned Whisper-Modellen

## Inhaltsverzeichnis

1. [Einführung](#1-einführung)
2. [Installation und Setup](#2-installation-und-setup)
3. [Transkription](#3-transkription)
4. [Zusätzliche Informationen](#zusätzliche-informationen)

**📋 Für Whisper Fine-Tuning:** Siehe [README_fine-tuning.md](README_fine-tuning.md) für die komplette Anleitung zum Fine-Tuning, zum Modellvergleich und zur Veröffentlichung.

---

## 1. Einführung

Dieses Projekt ermöglicht die Transkription französischer Audioaufnahmen mit fine-tuned Whisper-Modellen. Die Hauptfunktionalitäten umfassen:

- **Transkription einzelner Dateien oder Verzeichnisse** mit lokalen oder Hugging Face Hub-Modellen
- **Systematischer Modellvergleich** zwischen Whisper Large V3 und fine-tuned Modellen
- **CSV-Export** mit Zeitstempel-Informationen und Metadaten
- **SLURM-Skripte** für die gesamte Pipeline (siehe [README_fine-tuning.md](README_fine-tuning.md))

Die `.sbatch`-Skripte sind für den HPI-Cluster geschrieben und setzen SLURM voraus. Jede Zeile mit der Markierung `# ADJUST:` muss für einen anderen SLURM-Cluster angepasst werden.

### Verfügbare Modelle und Datensätze

**Hugging Face Modell:**
- **FrWhisper**: https://huggingface.co/aihpi/FrWhisper
  - Fine-tuned Whisper Large V3 für französische Konversationssprache
  - Optimiert für Interjektionen, Zögern und natürliche Sprachmuster
  - Dieses Repository beschreibt Version 3 (V3, Dezember 2026). Auf dem Hub ist V3 der Stand von `main` und trägt den Tag `v3`; V1 und V2 liegen unter den Tags `v1` und `v2`.
  - V3 auf dem Held-out-Set (5.012 Segmente aus 11 Aufnahmen, die das Modell nie gesehen hat): WER 14,75 % gegenüber 26,82 % bei Whisper Large V3 (alle Wortfehler geteilt durch alle Wörter des Goldstandards; beide Modelle mit höchstens acht Wiederholungen derselben Tokenfolge dekodiert)

**Hugging Face Datensatz (Zugang auf Anfrage, manuelle Freigabe):**
- **FrWhisper Dataset**: https://huggingface.co/datasets/aihpi/FrWhisper-dataset
  - Teilmenge der Daten von V3 aus den Korpora LangAge und ESLO: alle ESLO-Aufnahmen und 56 LangAge-Aufnahmen
  - Splits des Modells: `train` (56.609 Segmente), `validation` (14.267) und `test` (3.553 Segmente aus sechs Held-out-Aufnahmen)
  - Französische Konversationssprache mit erhaltenen Interjektionen
  - Die Daten von V3 (gesamter Datensatz): 68.819 Segmente für das Training, 17.217 für die Validierung, 5.012 im Held-out-Set. Segmente mit überlappender Sprache sind nicht enthalten.

---

## 2. Installation und Setup

### 2.1 UV Virtual Environment

Überprüfung und Installation von UV:

```bash
$ which uv || echo "UV not found"
$ curl -LsSf https://astral.sh/uv/install.sh | sh  # Falls UV nicht installiert
```

Erstellen und Aktivieren der virtuellen Umgebung:

```bash
$ uv venv .venv
$ source .venv/bin/activate
(.venv)$ uv sync --active
```

### 2.2 Datenstruktur

```
pilotproject-FrWhisper/
├── data/                           # Hauptdatenverzeichnis (nicht im Repository)
│   ├── LangAge/                    # Originale LangAge-Daten
│   ├── ESLO/                       # Originale ESLO-Daten
│   └── ESLOLangAgeDataSet_v3/      # Hugging Face Dataset von V3
├── FrisperWhisper/                 # Fine-tuned Modelle (nicht im Repository)
│   └── largeV3-v3/                 # Checkpoints von V3
├── results/                        # Ergebnisse
├── scripts/                        # Python- und SLURM-Skripte
│   └── archive/                    # Skripte von V1 und V2
└── tests/                          # Tests der Pipeline
```

---

## 3. Transkription

### 3.1 Einzelne Audio-Transkription

Das Skript `transcribe_with_finetuned.py` transkribiert Audio-Dateien mit CSV-Output:

**Lokales Fine-Tuned Modell:**

```bash
(.venv)$ python scripts/transcribe_with_finetuned.py \
    -i data/LangAge16kHz_v3/a001a.wav \
    -m FrisperWhisper/largeV3-v3/checkpoint-2000 \
    -o transcription_result.csv \
    --language french
```

**Hugging Face Hub Modell:**

```bash
(.venv)$ python scripts/transcribe_with_finetuned.py \
    -i data/LangAge16kHz_v3/a001a.wav \
    -m aihpi/FrWhisper \
    -o transcription_result.csv \
    --use_pipeline \
    --device cuda
```

**Hinweis zu Wiederholungen:** FrWhisper wiederholt in wenigen Segmenten ein oder zwei Wörter bis zur Längengrenze der Ausgabe. Die oben genannten WER-Werte wurden deshalb mit einer Grenze von acht Wiederholungen dekodiert (`limit_repeats` in `scripts/wer_rules.py`, verwendet von `scripts/compare_models_quick.py`). `transcribe_with_finetuned.py` wendet diese Grenze nicht an.

### 3.2 Verzeichnis-Transkription

**Ganzes Verzeichnis verarbeiten:**

```bash
(.venv)$ python scripts/transcribe_with_finetuned.py \
    -i data/ESLO \
    -m FrisperWhisper/largeV3-v3/checkpoint-2000 \
    -o eslo_transcriptions.csv \
    --language french
```

**Mit automatischer Segmentierung (für lange Audios):**

```bash
(.venv)$ python scripts/transcribe_with_finetuned.py \
    -i data/ESLO \
    -m openai/whisper-large-v3 \
    -o eslo_transcriptions.csv \
    --use_pipeline \
    --device cuda
```

### 3.3 Parameter und Optionen

| Parameter | Beschreibung | Beispiel |
|-----------|-------------|----------|
| `-i, --input` | Audio-Datei oder Verzeichnis | `data/audio.wav` |
| `-m, --model` | Lokaler Pfad oder Hugging Face Model-ID | `aihpi/FrWhisper` |
| `-o, --output` | Ausgabe-CSV-Datei | `results.csv` |
| `--language` | Sprache (Standard: `french`) | `--language french` |
| `--device` | Gerät (`cpu`, `cuda`, `auto`) | `--device cuda` |
| `--use_pipeline` | Hugging Face Pipeline für lange Audios | `--use_pipeline` |

### 3.4 CSV-Format

**Einzelne Datei:**
```csv
ID,Start,Stop,Transcription
1,00:00.000,00:12.500,"Bonjour, comment allez-vous?"
2,00:12.500,00:25.320,"Je vais très bien, merci."
```

**Verzeichnis (mehrere Dateien):**
```csv
ID,Filename,Start,Stop,Transcription
1,audio1.wav,00:00.000,00:12.500,"Bonjour, comment allez-vous?"
2,audio1.wav,00:12.500,00:25.320,"Je vais très bien, merci."
3,audio2.wav,00:00.000,00:08.100,"C'est magnifique."
```

### 3.5 Unterstützte Formate

**Audio-Formate:** `.wav`, `.mp3`, `.flac`, `.m4a`, `.ogg`, `.opus`

---

## Zusätzliche Informationen

### Fine-Tuning

Für die komplette Anleitung zum Fine-Tuning von Whisper-Modellen siehe: **[README_fine-tuning.md](README_fine-tuning.md)**

### Support

Bei Problemen oder Fragen zur Transkription:
1. Prüfen Sie die Log-Dateien in den Output-Verzeichnissen
2. Überprüfen Sie CUDA-Verfügbarkeit für GPU-Verarbeitung
3. Stellen Sie sicher, dass alle Pfade korrekt sind

## Autor:innen
[Annette Gerstenberg](https://github.com/gerstanne)

[Hanno Müller](https://github.com/hanno-mueller-HPI)
