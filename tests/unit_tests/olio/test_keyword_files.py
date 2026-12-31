import pytest

from resqpy.olio import keyword_files


@pytest.mark.parametrize('line, marker, expected', [
    ('DEPTH!x\r\n', '!', ('DEPTH', 'x')),
    ('!1', '!', ('', '1')),
    ('DEPTH!\n', '!', ('DEPTH', '')),
    ('DEPTH !a!b', '!', ('DEPTH ', 'a!b')),
    ('DEPTH--x', '--', ('DEPTH', 'x')),
    ('DEPTH\n', '!', ('DEPTH', '')),
])
def test_split_trailing_comment(line, marker, expected):
    assert keyword_files.split_trailing_comment(line, marker) == expected
    assert keyword_files.strip_trailing_comment(line, marker) == expected[0]
