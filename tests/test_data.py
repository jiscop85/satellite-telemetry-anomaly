import pytest

from satanomaly.data import MD5, download


def test_corrupted_file_is_rejected(tmp_path):
    for name in MD5:
        (tmp_path / name).write_text("corrupted")
    with pytest.raises(RuntimeError, match="checksum"):
        download(tmp_path)
