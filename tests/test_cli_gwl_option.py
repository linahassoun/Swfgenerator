"""--gwl option: parsing and normalisation."""
import pytest

from swfgenerator.cli import _parse_gwls, build_parser
from swfgenerator.config import ConfigError


def test_accepts_short_and_long_forms():
    assert _parse_gwls(["2.0"]) == ["gwl2.0"]
    assert _parse_gwls(["gwl2.0"]) == ["gwl2.0"]


def test_comma_separated_and_repeated():
    assert _parse_gwls(["gwl1.5,2.0", "gwl3.0"]) == ["gwl1.5", "gwl2.0", "gwl3.0"]


def test_duplicates_removed_order_kept():
    assert _parse_gwls(["gwl2.0", "2.0", "gwl1.5"]) == ["gwl2.0", "gwl1.5"]


def test_empty_means_no_override():
    assert _parse_gwls(None) == []
    assert _parse_gwls([]) == []


@pytest.mark.parametrize("bad", ["abc", "gwl", "gwl2.x", "2..0"])
def test_invalid_value_is_rejected(bad):
    with pytest.raises(ConfigError):
        _parse_gwls([bad])


def test_stage_parsers_accept_gwl():
    args = build_parser().parse_args(
        ["full", "--config", "x.yaml", "--gwl", "2.0", "--gwl", "gwl3.0"])
    assert args.gwl == ["2.0", "gwl3.0"]
