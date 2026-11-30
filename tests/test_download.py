import hashlib

import pytest

from src.common.download import DownloadError, download

DATA = b"reef fish biomass " * 1000


@pytest.fixture()
def source(tmp_path):
    p = tmp_path / "source.bin"
    p.write_bytes(DATA)
    return p.as_uri()


def test_download_checks_size_and_checksums(tmp_path, source):
    out = download(source, tmp_path / "a" / "x.bin", expected_size=len(DATA),
                   checksum="sha256:" + hashlib.sha256(DATA).hexdigest())
    assert out.read_bytes() == DATA
    assert not list(out.parent.glob("*.part"))
    out2 = download(source, tmp_path / "y.bin", checksum=hashlib.md5(DATA).hexdigest())
    assert out2.read_bytes() == DATA


def test_checksum_mismatch_leaves_no_file(tmp_path, source):
    dest = tmp_path / "x.bin"
    with pytest.raises(DownloadError, match="checksum mismatch"):
        download(source, dest, checksum="sha256:" + "0" * 64)
    assert not dest.exists() and not list(tmp_path.glob("x.bin.part"))


def test_size_mismatch_and_cap(tmp_path, source):
    with pytest.raises(DownloadError, match="expected"):
        download(source, tmp_path / "a.bin", expected_size=len(DATA) + 1)
    with pytest.raises(DownloadError, match="limit|more than"):
        download(source, tmp_path / "b.bin", max_size=100)
    assert not (tmp_path / "a.bin").exists() and not (tmp_path / "b.bin").exists()
    assert not list(tmp_path.glob("*.part"))


def test_existing_file_kept_and_log_hook(tmp_path, source, monkeypatch):
    log = tmp_path / "prov.tsv"
    monkeypatch.setenv("DOWNLOAD_LOG", str(log))
    dest = tmp_path / "x.bin"
    download(source, dest)
    assert len(log.read_text().splitlines()) == 1
    download(source, dest)  # existing file is skipped, no second line
    assert len(log.read_text().splitlines()) == 1


def test_no_log_by_default(tmp_path, source, monkeypatch):
    monkeypatch.delenv("DOWNLOAD_LOG", raising=False)
    download(source, tmp_path / "x.bin")
    assert not list(tmp_path.glob("*.tsv"))


def test_bad_checksum_spec(tmp_path, source):
    with pytest.raises(ValueError):
        download(source, tmp_path / "x.bin", checksum="sha1:abc")
