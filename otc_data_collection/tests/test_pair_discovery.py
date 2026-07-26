"""Tests for OTC pair discovery."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from otc_data_collection.pair_discovery import StaticOTCPairList, ClientBackedOTCPairSource, DEFAULT_OTC_PAIRS


def test_static_list_returns_default_pairs():
    source = StaticOTCPairList()
    assert source.list_otc_pairs() == DEFAULT_OTC_PAIRS


def test_static_list_accepts_custom_pairs():
    source = StaticOTCPairList(["ABCXYZ-OTC"])
    assert source.list_otc_pairs() == ["ABCXYZ-OTC"]


def test_client_backed_falls_back_when_method_missing():
    class NoMethod:
        pass
    source = ClientBackedOTCPairSource(NoMethod())
    assert source.list_otc_pairs() == DEFAULT_OTC_PAIRS


def test_client_backed_falls_back_on_exception():
    class Broken:
        def get_all_open_time(self):
            raise RuntimeError("boom")
    source = ClientBackedOTCPairSource(Broken())
    assert source.list_otc_pairs() == DEFAULT_OTC_PAIRS


def test_client_backed_parses_working_response():
    class Working:
        def get_all_open_time(self):
            return {"turbo": {"EURUSD-OTC": {}, "EURUSD": {}}, "binary": {"GBPJPY-OTC": {}}}
    source = ClientBackedOTCPairSource(Working())
    assert source.list_otc_pairs() == ["EURUSD-OTC", "GBPJPY-OTC"]


def test_client_backed_falls_back_when_parsed_result_is_empty():
    class NoOTCPairs:
        def get_all_open_time(self):
            return {"turbo": {"EURUSD": {}}}  # no "-OTC" suffixed pairs at all
    source = ClientBackedOTCPairSource(NoOTCPairs())
    assert source.list_otc_pairs() == DEFAULT_OTC_PAIRS


def test_custom_method_name_is_used():
    class CustomMethodClient:
        def my_custom_lister(self):
            return {"turbo": {"EURCAD-OTC": {}}}
    source = ClientBackedOTCPairSource(CustomMethodClient(), method_name="my_custom_lister")
    assert source.list_otc_pairs() == ["EURCAD-OTC"]