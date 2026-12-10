# Archiv

Skripte früherer Modellversionen. Die aktuelle Pipeline (FrWhisper V3) verwendet sie nicht. Sie bleiben als Nachweis erhalten, wie V1 und V2 entstanden sind, und werden nicht mehr gepflegt: Partitionsnamen, Pfade und Importe entsprechen dem Stand ihrer letzten Verwendung.

| Datei | Version | Zweck |
|---|---|---|
| `resample44k16k.py`, `resample44k16k.sbatch` | V1 | Resampling auf 16 kHz. Fehlerhaft für Stereo-Aufnahmen (verlangsamtes Audio); ersetzt durch `resample_from_source.py`. |
| `create_dataset.sbatch`, `run_dataset_preprocess_batch.sbatch`, `train_whisper.sbatch` | V1 | Datensatz, Log-Mel-Merkmale und Training. |
| `populate_csv_with_empty_intervals.py`, `update_comparison.py`, `modules/metrics_calculation_all.py` | V1 | Nachbearbeitung der Vergleichstabellen. |
| `test_intervals.csv` | V1 | Beispieldatei für die Option `--csv_file` von `Textgrids2DatasetBatch.py`. |
| `extract_verification_clips.py` | V2 | Hörproben zum Nachweis des Resampling-Fehlers. |
| `v2_build_dataset.sbatch`, `v2_logmel.sbatch`, `v2_train.sbatch`, `v2_train_2.1.sbatch`, `v2_train_2.2.sbatch`, `v2_compare.sbatch` | V2 | Pipeline von FrWhisper V2. |

Die V3-Pipeline liest weiterhin zwei Ergebnisse von `v2_build_dataset.sbatch`: `data/ESLO16kHz_v2` (ESLO-Audio) und `data/ESLOLangAgeDataSet_v2` (sein Test-Split legt die Validierungssegmente fest).

`v2_build_dataset.sbatch` erzeugt den V2-Datensatz nicht mehr unverändert: `Textgrids2DatasetBatch.py` lässt seit V3 überlappende Segmente weg. Der letzte Stand ohne diese Regel ist Commit `e1ba057`.
