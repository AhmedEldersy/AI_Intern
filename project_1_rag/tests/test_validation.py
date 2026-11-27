import pytest

from project_1_rag.app.core.errors import UploadRejected
from project_1_rag.app.ingestion.validation import detect_file_type, sanitize_filename, validate_payload


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("../../etc/passwd", "passwd"),
        ("..\\..\\windows\\system32\\cmd.txt", "cmd.txt"),
        ("report final.pdf", "report final.pdf"),
        ("", "document"),
        (None, "document"),
        ("   ...  ", "document"),
        ("bad<name>|.txt", "bad_name__.txt"),
        ("ملف عربي.txt", "ملف عربي.txt"),
    ],
)
def test_sanitize_filename(raw, expected):
    assert sanitize_filename(raw) == expected


def test_sanitize_filename_limits_length():
    name = sanitize_filename("a" * 400 + ".pdf")
    assert len(name) <= 120 and name.endswith(".pdf")


def test_unsupported_extension_is_rejected():
    with pytest.raises(UploadRejected) as info:
        detect_file_type("malware.exe", b"MZ")
    assert info.value.code == "unsupported_type"


def test_fake_pdf_is_rejected():
    with pytest.raises(UploadRejected) as info:
        detect_file_type("a.pdf", b"just text")
    assert info.value.code == "invalid_pdf"


def test_binary_txt_is_rejected():
    with pytest.raises(UploadRejected) as info:
        detect_file_type("a.txt", b"abc\x00\x01\x02")
    assert info.value.code == "binary_content"


def test_utf16_txt_is_accepted():
    assert detect_file_type("a.txt", "hello".encode("utf-16")) == "txt"


def test_empty_and_whitespace_payloads_are_rejected():
    for payload in (b"", b"  \n\t "):
        with pytest.raises(UploadRejected) as info:
            validate_payload("a.txt", payload, 1000)
        assert info.value.code == "empty_file"


def test_oversized_payload_is_rejected():
    with pytest.raises(UploadRejected) as info:
        validate_payload("a.txt", b"x" * (2 * 1024 * 1024), 1024 * 1024)
    assert info.value.code == "file_too_large"
