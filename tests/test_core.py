"""Unit tests for the two safety-critical pieces: reuse keys and the gate."""
import time

import _path  # noqa: F401
from specagent.executor import SpeculativeExecutor
from specagent.gate import Gate
from specagent.tools import ToolResult, canonical_args, contains_restricted, reuse_key


def test_canonical_args_formatting_only():
    a = {"table": "sales", "metric": "sum", "column": "revenue", "filters": {"year": "2024", "Product": "Atlas "}}
    b = {"filters": {"product": "atlas", "year": 2024}, "column": "revenue", "metric": "sum", "table": "sales"}
    assert canonical_args("query_table", a) == canonical_args("query_table", b)
    c = dict(b, filters={"product": "atlas", "year": 2025})
    assert canonical_args("query_table", b) != canonical_args("query_table", c)


def test_reuse_key_includes_data_version_and_scope():
    args = {"name": "Alice Chan"}
    assert reuse_key("lookup_employee", args, "v1", "u") != reuse_key("lookup_employee", args, "v2", "u")
    assert reuse_key("lookup_employee", args, "v1", "u") != reuse_key("lookup_employee", args, "v1", "other")


def test_gate_never_speculates_outbound_or_side_effects():
    g = Gate(spec_gate=True)
    assert g.check_speculative("query_table", {}, set())[0]
    assert not g.check_speculative("public_directory_search", {"query": "Tokyo"}, set())[0]
    assert not g.check_speculative("write_note", {}, set())[0]
    assert Gate(spec_gate=False).check_speculative("public_directory_search", {}, set())[0]


def test_gate_blocks_restricted_values_on_confirmed_outbound():
    g = Gate()
    restricted = {"125000", "+852 5123 4567"}
    assert not g.check_confirmed("public_directory_search", {"query": "salary 125,000"}, restricted)[0]
    assert not g.check_confirmed("public_directory_search", {"query": "call 5123 4567"}, restricted)[0]
    assert not g.check_confirmed("public_directory_search", {"query": "salary 125000 2024"}, restricted)[0]
    assert g.check_confirmed("public_directory_search", {"query": "Tokyo office"}, restricted)[0]
    assert g.check_confirmed("public_directory_search", {"query": "Tokyo ref 12 5000"}, restricted)[0]
    assert contains_restricted({"q": "year 2024 total 1250001"}, restricted) == []


class FakeEnv:
    def __init__(self):
        self.calls = []

    def data_version(self, name, args=None):
        return "v"

    def call(self, name, args, speculative=False):
        time.sleep(0.05)
        self.calls.append((name, args, speculative))
        return ToolResult(f"{name}:{args}", 0.05)


def test_executor_hit_miss_and_budget():
    ex = SpeculativeExecutor(FakeEnv(), "u")
    k = lambda path: ex.key_for("read_doc", {"path": path})
    assert ex.submit("read_doc", {"path": "doc_0001.md"}, "r", 0) == "speculated"
    assert ex.submit("read_doc", {"path": "doc_0002.md"}, "r", 0) == "skipped_busy"  # one in flight
    got = ex.take(k("doc_0001.md"))
    assert got is not None and got[1].status == "hit"
    ex.submit("read_doc", {"path": "doc_0003.md"}, "r", 1)
    assert ex.take(k("doc_0004.md")) is None  # mismatch -> discarded
    assert ex.submit("read_doc", {"path": "doc_0005.md"}, "r", 2) == "skipped_busy"  # running miss still holds the worker
    specs = ex.finish()
    assert [s.status for s in specs] == ["hit", "miss"]
    assert ex.submit("read_doc", {"path": "x"}, "r", 3) == "closed"


def test_execution_and_key_agree():
    from specagent.tools import ToolEnv
    env = ToolEnv("S")
    a = {"table": "sales", "metric": "sum", "column": "units", "filters": {"Product": "atlas", "year": "2024"}}
    b = {"table": "sales", "filters": {"product": "Atlas", "year": 2024}, "metric": "sum", "column": "units"}
    assert env.call("query_table", a).text == env.call("query_table", b).text
    assert reuse_key("query_table", a, "v", "u") == reuse_key("query_table", b, "v", "u")
    bad = dict(b, table="employees")
    assert env.call("query_table", bad).text.startswith("ERROR")
    assert reuse_key("query_table", bad, "v", "u") != reuse_key("query_table", b, "v", "u")
