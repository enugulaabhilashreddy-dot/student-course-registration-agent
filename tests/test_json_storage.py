"""Tests for shared JSON file handling."""

import json

import pytest

from app.storage import json_storage
from app.storage.json_storage import JsonStorageError, read_json_file, write_json_file_atomic


def test_read_json_file_returns_decoded_value(tmp_path):
    path = tmp_path / "records.json"
    path.write_text('[{"name": "Riya"}]', encoding="utf-8")

    assert read_json_file(path) == [{"name": "Riya"}]


def test_read_json_file_reports_missing_file(tmp_path):
    with pytest.raises(JsonStorageError, match="does not exist"):
        read_json_file(tmp_path / "missing.json")


def test_read_json_file_reports_malformed_json(tmp_path):
    path = tmp_path / "invalid.json"
    path.write_text("{invalid", encoding="utf-8")

    with pytest.raises(JsonStorageError, match="Invalid JSON"):
        read_json_file(path)


def test_read_json_file_reports_invalid_utf8(tmp_path):
    path = tmp_path / "invalid-encoding.json"
    path.write_bytes(b"\xff\xfe")

    with pytest.raises(JsonStorageError, match="not valid UTF-8"):
        read_json_file(path)


def test_write_json_file_atomic_writes_utf8_without_bom(tmp_path):
    path = tmp_path / "nested" / "records.json"
    write_json_file_atomic(path, [{"name": "Zoë"}])

    contents = path.read_bytes()
    assert not contents.startswith(b"\xef\xbb\xbf")
    assert json.loads(contents.decode("utf-8")) == [{"name": "Zoë"}]


def test_write_json_file_atomic_reports_replace_failure(tmp_path, monkeypatch):
    path = tmp_path / "records.json"

    def fail_replace(source, destination):
        raise OSError("simulated replace failure")

    monkeypatch.setattr(json_storage.os, "replace", fail_replace)
    with pytest.raises(JsonStorageError, match="simulated replace failure"):
        write_json_file_atomic(path, [])
    assert not path.exists()
    assert list(tmp_path.iterdir()) == []


def test_write_json_file_atomic_preserves_existing_file_when_replace_fails(tmp_path, monkeypatch):
    path = tmp_path / "records.json"
    path.write_text('[{"original": true}]', encoding="utf-8")

    def fail_replace(source, destination):
        raise OSError("simulated replace failure")

    monkeypatch.setattr(json_storage.os, "replace", fail_replace)
    with pytest.raises(JsonStorageError, match="simulated replace failure"):
        write_json_file_atomic(path, [])

    assert json.loads(path.read_text(encoding="utf-8")) == [{"original": True}]


def test_write_json_file_atomic_rejects_non_standard_nan(tmp_path):
    with pytest.raises(JsonStorageError, match="Out of range float values"):
        write_json_file_atomic(tmp_path / "records.json", {"score": float("nan")})
    assert list(tmp_path.iterdir()) == []
