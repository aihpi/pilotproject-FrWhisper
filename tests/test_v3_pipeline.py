"""Checks for the V3 pipeline: resampling, segment filter, link folder, splits.

Run: .venv/bin/python -m pytest tests/test_v3_pipeline.py -o addopts=""
"""
import os
import sys

import numpy as np
import pytest
import soundfile as sf

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))

import build_combined_dir  # noqa: E402
import make_split_variants as msv  # noqa: E402
import resample_from_source  # noqa: E402
import upload_model  # noqa: E402
import Textgrids2DatasetBatch as builder  # noqa: E402
from Textgrids2DatasetBatch import TextGrid, segment_within_audio  # noqa: E402

TONE_HZ = 440.0
SECONDS = 2.0


def write_tone(path, rate, channels, seconds=SECONDS):
    t = np.arange(int(rate * seconds)) / rate
    tone = 0.5 * np.sin(2 * np.pi * TONE_HZ * t)
    sf.write(path, np.stack([tone] * channels, axis=1) if channels > 1 else tone, rate)


def peak_hz(audio, rate):
    return np.argmax(np.abs(np.fft.rfft(audio))) * rate / len(audio)


@pytest.mark.parametrize("rate,channels", [(44100, 2), (48000, 2), (44100, 1), (48000, 1)])
def test_resample_keeps_duration_and_pitch(tmp_path, rate, channels):
    """The V1 defect: a stereo copy kept every source frame, so it played 2.76x slower."""
    src, dest = tmp_path / "src", tmp_path / "dest"
    src.mkdir()
    dest.mkdir()
    write_tone(src / "x.wav", rate, channels)

    name, src_sr, status = resample_from_source.process_one(str(src / "x.wav"), str(dest), 16000)

    assert (status, src_sr) == ("ok", rate)
    audio, out_rate = sf.read(dest / "x.wav")
    assert out_rate == 16000 and audio.ndim == 1
    assert len(audio) / out_rate == pytest.approx(SECONDS, abs=0.01)
    assert peak_hz(audio, out_rate) == pytest.approx(TONE_HZ, abs=2)


def test_segment_within_audio():
    assert segment_within_audio(736.9, 737.0)
    assert segment_within_audio(737.02, 737.0)      # rounding at the end of a TextGrid
    assert not segment_within_audio(737.5, 737.0)   # ends after the real audio
    assert not segment_within_audio(2509.0, 737.0)


TEXTGRID = '''xmin = 0
xmax = 10
item [1]:
    name = "spk2"
    intervals [1]:
        xmin = 0
        xmax = 1
        text = "un"
    intervals [2]:
        xmin = 1.5
        xmax = 2.5
        text = "coupe"
    intervals [3]:
        xmin = 5
        xmax = 6
        text = "apres"
'''


def test_builder_drops_segments_after_real_end(tmp_path, capsys):
    """A truncated recording: the TextGrid covers 10 s, the audio only 2 s."""
    write_tone(tmp_path / "a061a.wav", 16000, 1, seconds=2.0)
    grid = tmp_path / "a061a.TextGrid"
    grid.write_text(TEXTGRID, encoding="utf-8")

    entries = TextGrid.load_textgrid(str(grid)).to_dataset_entries_lightweight()

    assert [e["sentence"] for e in entries] == ["un"]
    assert "DROPPED_AFTER_END a061a.wav: 2 intervals with text" in capsys.readouterr().out


OVERLAP_TIER = '''item [2]:
    name = "spk1"
    intervals [1]:
        xmin = 0
        xmax = 0.9
        text = ""
    intervals [2]:
        xmin = 0.9
        xmax = 1.2
        text = "oui"
    intervals [3]:
        xmin = 2.5
        xmax = 3
        text = "voila"
'''


def test_builder_drops_overlapping_speech(tmp_path, capsys):
    """V3.2: both sides of an overlap leave; an empty interval and a shared boundary are no overlap."""
    write_tone(tmp_path / "a061a.wav", 16000, 1, seconds=10.0)
    grid = tmp_path / "a061a.TextGrid"
    grid.write_text(TEXTGRID + OVERLAP_TIER, encoding="utf-8")

    entries = TextGrid.load_textgrid(str(grid)).to_dataset_entries_lightweight()

    # "un" (0 to 1) and "oui" (0.9 to 1.2) overlap; "coupe" ends at 2.5, where "voila" starts
    assert [e["sentence"] for e in entries if e["sentence"]] == ["coupe", "apres", "voila"]
    assert "DROPPED_OVERLAP a061a.wav: 2 intervals" in capsys.readouterr().out


def test_segment_of_long_recording_is_cut_without_ffmpeg(tmp_path, monkeypatch):
    """Recordings over 1800 s went to ffmpeg; a node without ffmpeg gave empty audio."""
    rate, start = 16000, 1900.0
    audio = np.zeros(int(rate * 1910), dtype=np.float32)
    t = np.arange(rate * 2) / rate
    audio[int(start * rate):int((start + 2) * rate)] = 0.5 * np.sin(2 * np.pi * TONE_HZ * t)
    sf.write(tmp_path / "long.wav", audio, rate, subtype="PCM_16")
    monkeypatch.setenv("PATH", "")   # no ffmpeg binary

    segment = builder.load_audio_segment_robust(str(tmp_path / "long.wav"), start, start + 2, rate)

    assert len(segment) == 2 * rate
    assert peak_hz(segment, rate) == pytest.approx(TONE_HZ, abs=2)


def test_build_stops_on_segment_without_audio(tmp_path):
    write_tone(tmp_path / "x.wav", 16000, 1, seconds=2.0)
    entry = {"client_id": "spk2", "path": "x.TextGrid", "audio_path": str(tmp_path / "x.wav"),
             "sentence": "un", "up_votes": 0, "down_votes": 0, "age": "", "gender": "",
             "accent": "", "locale": "", "segment": "1", "sampling_rate": 16000}
    good = dict(entry, start_time=0.0, end_time=1.0)
    after_end = dict(entry, start_time=5.0, end_time=6.0)

    assert len(builder.create_dataset_from_entries([good], "train", audio_processes=1)) == 1
    with pytest.raises(RuntimeError, match="no audio"):
        builder.create_dataset_from_entries([good, after_end], "train", audio_processes=1)


def test_combined_dir_repoints_langage_wav(tmp_path, monkeypatch):
    for folder in ("LangAge16kHz", "LangAge16kHz_v3", "ESLO16kHz_v2", "ref"):
        (tmp_path / folder).mkdir()
    (tmp_path / "LangAge16kHz" / "a061a.wav").write_text("old")
    (tmp_path / "LangAge16kHz_v3" / "a061a.wav").write_text("new")
    (tmp_path / "LangAge16kHz" / "a061a.TextGrid").write_text("grid")
    (tmp_path / "ESLO16kHz_v2" / "ESLO1.wav").write_text("eslo")
    os.symlink("../LangAge16kHz/a061a.wav", tmp_path / "ref" / "a061a.wav")
    os.symlink("../LangAge16kHz/a061a.TextGrid", tmp_path / "ref" / "a061a.TextGrid")
    os.symlink("../ESLO16kHz_v2/ESLO1.wav", tmp_path / "ref" / "ESLO1.wav")
    monkeypatch.setattr(sys, "argv", [
        "build_combined_dir.py", "--reference", str(tmp_path / "ref"),
        "--eslo-wav-dir", str(tmp_path / "ESLO16kHz_v2"),
        "--langage-wav-dir", str(tmp_path / "LangAge16kHz_v3"),
        "-o", str(tmp_path / "out")])

    build_combined_dir.main()

    assert (tmp_path / "out" / "a061a.wav").read_text() == "new"
    assert (tmp_path / "out" / "a061a.TextGrid").read_text() == "grid"
    assert (tmp_path / "out" / "ESLO1.wav").read_text() == "eslo"


def test_combined_dir_takes_corrected_textgrids(tmp_path, monkeypatch):
    for folder in ("LangAge16kHz", "ESLO16kHz_v2", "TextGrids_new", "ref"):
        (tmp_path / folder).mkdir()
    for name in ("a011a", "a012a"):
        (tmp_path / "LangAge16kHz" / f"{name}.TextGrid").write_text("old")
        os.symlink(f"../LangAge16kHz/{name}.TextGrid", tmp_path / "ref" / f"{name}.TextGrid")
    (tmp_path / "TextGrids_new" / "a011a.TextGrid").write_text("new")
    argv = ["build_combined_dir.py", "--reference", str(tmp_path / "ref"),
            "--eslo-wav-dir", str(tmp_path / "ESLO16kHz_v2"),
            "--textgrid-dir", str(tmp_path / "TextGrids_new"), "-o", str(tmp_path / "out")]
    monkeypatch.setattr(sys, "argv", argv)

    build_combined_dir.main()

    assert (tmp_path / "out" / "a011a.TextGrid").read_text() == "new"
    assert (tmp_path / "out" / "a012a.TextGrid").read_text() == "old"

    (tmp_path / "TextGrids_new" / "a999a.TextGrid").write_text("typo")
    with pytest.raises(SystemExit, match="a999a"):
        build_combined_dir.main()


def test_combined_dir_fails_on_broken_link(tmp_path, monkeypatch):
    for folder in ("ESLO16kHz_v2", "LangAge16kHz_v3", "ref"):
        (tmp_path / folder).mkdir()
    os.symlink("../LangAge16kHz/a061a.wav", tmp_path / "ref" / "a061a.wav")   # no v3 copy
    monkeypatch.setattr(sys, "argv", [
        "build_combined_dir.py", "--reference", str(tmp_path / "ref"),
        "--eslo-wav-dir", str(tmp_path / "ESLO16kHz_v2"),
        "--langage-wav-dir", str(tmp_path / "LangAge16kHz_v3"),
        "-o", str(tmp_path / "out")])

    with pytest.raises(SystemExit, match="1 broken symlinks"):
        build_combined_dir.main()


def test_builder_rejects_stereo_16k(tmp_path):
    write_tone(tmp_path / "x.wav", 16000, 2)
    grid = tmp_path / "x.TextGrid"
    grid.write_text(TEXTGRID, encoding="utf-8")

    with pytest.raises(ValueError, match="expected mono"):
        TextGrid.load_textgrid(str(grid)).to_dataset_entries_lightweight()


def test_speaker_group_keeps_langage_waves_together():
    assert msv.speaker_group("a016a") == msv.speaker_group("c016a")
    assert msv.speaker_group("a016a") != msv.speaker_group("a017a")
    assert msv.speaker_group("ESLO2_ENT_26-46_1081") != msv.speaker_group("ESLO2_ENT_26-46_1082")
    assert msv.recording_of("data/x_v2/a061a.TextGrid") == "a061a"


def test_assign_variants():
    keys = [("a001a", "spk2", "1"), ("a001a", "spk2", "2"), ("b016a", "spk2", "1"),
            ("c016a", "spk2", "1"), ("ESLO1", "spk2", "1"), ("ESLO1", "spk2", "2")]
    v2_test = {("a001a", "spk2", "2"), ("ESLO1", "spk2", "1"), ("b016a", "spk2", "1")}
    idx = msv.assign(keys, v2_test, holdout={"b016a", "c016a"}, val={"ESLO1"})

    recs = {name: {keys[i][0] for i in rows} for name, rows in idx.items()}
    assert idx["holdout"] == [2, 3]
    assert idx["a_test"] == [1, 4] and idx["a_train"] == [0, 5]   # V2 membership kept
    assert recs["b_train"] == {"a001a"} and recs["b_test"] == {"ESLO1"}
    assert not recs["b_train"] & recs["b_test"]                   # recording-disjoint
    for name in ("a_train", "a_test", "b_train", "b_test"):
        assert not recs[name] & recs["holdout"]
    assert sorted(idx["a_train"] + idx["a_test"]) == sorted(idx["b_train"] + idx["b_test"])


def test_draw_lists_is_disjoint_by_speaker_and_skips_truncated():
    counts = {f"{wave}{n:03d}a": 100 for wave in "abc" for n in range(1, 41)}
    counts.update({f"ESLO2_ENT_{n}": 300 for n in range(40)})
    exclude = ["a001a", "ESLO2_ENT_0"]

    holdout, val = msv.draw_lists(counts, exclude, holdout_frac=0.05, val_frac=0.2, seed=42)

    assert (holdout, val) == msv.draw_lists(counts, exclude, 0.05, 0.2, 42)   # reproducible
    assert holdout and val
    msv.check_lists(set(counts), set(holdout), set(val))
    groups = lambda recs: {msv.speaker_group(r) for r in recs}  # noqa: E731
    train = set(counts) - set(holdout) - set(val)
    assert not groups(holdout) & groups(val)
    assert not groups(holdout) & groups(train) and not groups(val) & groups(train)
    assert not {msv.speaker_group(r) for r in exclude} & (groups(holdout) | groups(val))
    for corpus in ("ESLO", "LangAge"):
        total = sum(n for r, n in counts.items() if msv.corpus_of(r) == corpus)
        held = sum(counts[r] for r in holdout if msv.corpus_of(r) == corpus)
        assert 0.05 <= held / total <= 0.08


def test_check_lists_rejects_split_speaker_and_unknown_recording():
    recordings = {"a016a", "b016a", "a017a", "ESLO1"}
    msv.check_lists(recordings, {"a016a", "b016a"}, {"ESLO1"})
    with pytest.raises(AssertionError, match="speaker split"):
        msv.check_lists(recordings, {"a016a"}, {"ESLO1"})
    with pytest.raises(AssertionError, match="not in the dataset"):
        msv.check_lists(recordings, {"a099a"}, set())


def test_upload_lists_model_files_only(tmp_path):
    for name in ("config.json", "model-00001-of-00002.safetensors", "tokenizer.json",
                 "optimizer.pt", "scheduler.pt", "trainer_state.json", "training_args.bin"):
        (tmp_path / name).write_text("x")
    assert upload_model.files_to_upload(str(tmp_path)) == [
        "config.json", "model-00001-of-00002.safetensors", "tokenizer.json"]
