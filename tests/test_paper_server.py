from datetime import date
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import importlib.machinery
import importlib.util
import json
import re
import subprocess
import threading
from urllib.parse import parse_qs, urlparse
import xml.etree.ElementTree as ElementTree

import pytest

from tests.checkouts import ROOT

SERVER = ROOT / "host" / "paper_server.py"
RECORDED = ROOT / "tests" / "fixtures" / "arxiv"
ATOM = "http://www.w3.org/2005/Atom"
WINDOW_1 = date(2025, 10, 1)


def load_paper_server():
    loader = importlib.machinery.SourceFileLoader("paper_server", str(SERVER))
    module = importlib.util.module_from_spec(importlib.util.spec_from_loader(loader.name, loader))
    loader.exec_module(module)
    return module


paper = load_paper_server()


class RecordedArxiv:
    """arXiv as recorded on 2026-10-20: one search, and every paper's versions and latest entries by id."""

    def __init__(self):
        self.urls, self.versioned, self.latest = [], {}, {}
        for path in RECORDED.glob("*.xml"):
            for entry in ElementTree.parse(path).getroot().findall(f"{{{ATOM}}}entry"):
                identifier = re.search(r"abs/(.+)v(\d+)$", entry.findtext(f"{{{ATOM}}}id"))
                if path.name.startswith("versions-"):
                    self.versioned[(identifier[1], int(identifier[2]))] = entry
                elif path.name.startswith("latest-"):
                    self.latest[identifier[1]] = entry

    def __call__(self, url):
        self.urls.append(url)
        parameters = parse_qs(urlparse(url).query)
        if "search_query" in parameters:
            name = ("search-perpetual-futures.xml" if '"perpetual futures"' in parameters["search_query"][0]
                    else "search-empty.xml")
            entries = ElementTree.parse(RECORDED / name).getroot().findall(f"{{{ATOM}}}entry")
            entries = entries[:int(parameters["max_results"][0])]
        else:
            entries = []
            for requested in parameters["id_list"][0].split(","):
                versioned = re.fullmatch(r"(.+)v(\d+)", requested)
                if versioned and (versioned[1], int(versioned[2])) in self.versioned:
                    entries.append(self.versioned[(versioned[1], int(versioned[2]))])
                elif requested in self.latest:
                    entries.append(self.latest[requested])
        feed = ElementTree.Element(f"{{{ATOM}}}feed")
        feed.extend(entries)
        return ElementTree.tostring(feed, encoding="utf-8", xml_declaration=True)

    def abstract(self, paper_id, version):
        return " ".join(self.versioned[(paper_id, version)].findtext(f"{{{ATOM}}}summary").split())


class Clock:
    def __init__(self):
        self.now, self.slept = 100.0, []

    def monotonic(self):
        return self.now

    def sleep(self, seconds):
        self.slept.append(round(seconds, 3))
        self.now += seconds


def arxiv(recorded=None, clock=None):
    clock = clock or Clock()
    return paper.Arxiv("https://export.arxiv.org/api/query", recorded or RecordedArxiv(), clock.sleep, clock.monotonic)


def served(entries):
    return [(entry.id, entry.version, entry.submitted.date().isoformat()) for entry in entries]


def test_the_protocol_example_serves_version_6_of_2212_06888_for_window_1s_holdout():
    recorded = RecordedArxiv()
    papers = paper.search(arxiv(recorded), paper.Settings(WINDOW_1), {"ids": ["2212.06888"]})
    assert served(papers) == [("2212.06888", 6, "2024-08-21")]
    assert recorded.latest["2212.06888"].findtext(f"{{{ATOM}}}updated") == "2026-09-17T17:23:23Z"
    assert papers[0].abstract == recorded.abstract("2212.06888", 6)
    assert [parse_qs(urlparse(url).query)["id_list"][0] for url in recorded.urls] == [
        "2212.06888", ",".join(f"2212.06888v{version}" for version in range(1, 8))]


def test_search_results_are_refetched_by_version_never_passed_through_and_papers_without_an_earlier_version_dropped():
    recorded = RecordedArxiv()
    papers = paper.search(arxiv(recorded), paper.Settings(date(2023, 3, 1)),
                          {"query": 'abs:"perpetual futures"', "max_results": 10})
    assert served(papers) == [("2212.06888", 2, "2023-01-31"), ("1512.01730", 1, "2015-11-30"),
                              ("2208.06472", 1, "2022-08-09")]
    assert papers[0].abstract == recorded.abstract("2212.06888", 2) != recorded.abstract("2212.06888", 7)
    search = parse_qs(urlparse(recorded.urls[0]).query)
    assert search["search_query"] == ['(abs:"perpetual futures") AND submittedDate:[190001010000 TO 202302282359]']
    versions = parse_qs(urlparse(recorded.urls[1]).query)["id_list"][0].split(",")
    assert len(versions) == len(set(versions)) == 20 and "2212.06888v7" in versions


@pytest.mark.parametrize("arguments", [{"ids": ["2510.12345"]}, {"ids": ["9912.99999"]},
                                       {"query": 'abs:"no such phrase"'}])
def test_papers_whose_every_version_follows_the_holdout_start_are_omitted(arguments):
    assert paper.search(arxiv(), paper.Settings(WINDOW_1), arguments) == []


def test_every_served_paper_is_logged_with_id_version_and_date_and_only_those(tmp_path):
    log = tmp_path / "papers.jsonl"
    server = paper.PaperServer(paper.Settings(WINDOW_1), log, arxiv())
    result = server.call({"query": 'abs:"perpetual futures"', "max_results": 3})
    assert result["isError"] is False
    papers = json.loads(result["content"][0]["text"])["papers"]
    assert [(entry["id"], entry["version"], entry["submitted"]) for entry in papers] == [
        ("2212.06888", 6, "2024-08-21"), ("2310.11771", 2, "2024-09-04"), ("2501.09404", 1, "2025-01-16")]
    assert set(papers[0]) == {"id", "version", "submitted", "title", "authors", "abstract"}
    assert server.call({"ids": ["2510.12345", "2212.06888v7"]})["isError"] is False
    assert [json.loads(line) for line in log.read_text().splitlines()] == [
        {"id": "2212.06888", "version": 6, "submitted": "2024-08-21"},
        {"id": "2310.11771", "version": 2, "submitted": "2024-09-04"},
        {"id": "2501.09404", "version": 1, "submitted": "2025-01-16"},
        {"id": "2212.06888", "version": 6, "submitted": "2024-08-21"}]


def test_arxiv_is_asked_at_most_once_every_three_seconds():
    clock = Clock()
    client = arxiv(clock=clock)
    paper.search(client, paper.Settings(WINDOW_1), {"ids": ["2212.06888"]})
    clock.now += 1.25
    paper.search(client, paper.Settings(WINDOW_1), {"ids": ["2212.06888"]})
    assert clock.slept == [3.0, 1.75, 3.0]


@pytest.mark.parametrize("arguments, message", [
    ({}, "exactly one of query and ids"),
    ({"query": "momentum", "ids": ["2212.06888"]}, "exactly one of query and ids"),
    ({"query": " "}, "non-empty string"),
    ({"query": "x" * 501}, "at most 500"),
    ({"ids": ["../../etc/passwd"]}, "arXiv ids"),
    ({"ids": [f"2212.{index:05d}" for index in range(21)]}, "1 to 20"),
    ({"query": "momentum", "max_results": 50}, "from 1 to 20"),
    ({"query": "momentum", "max_results": True}, "from 1 to 20"),
    ({"query": "momentum", "path": "/etc/passwd"}, "pass query or ids"),
])
def test_invalid_arguments_come_back_as_tool_errors_without_asking_arxiv(tmp_path, arguments, message):
    recorded = RecordedArxiv()
    result = paper.PaperServer(paper.Settings(WINDOW_1), tmp_path / "papers.jsonl", arxiv(recorded)).call(arguments)
    assert result["isError"] is True and message in result["content"][0]["text"] and recorded.urls == []


def test_an_arxiv_failure_is_a_tool_error_and_logs_nothing(tmp_path):
    def unreachable(url):
        raise OSError("timed out")

    result = paper.PaperServer(paper.Settings(WINDOW_1), tmp_path / "papers.jsonl", arxiv(unreachable)).call(
        {"ids": ["2212.06888"]})
    assert result == {"content": [{"type": "text", "text": "arXiv request failed: timed out"}], "isError": True}
    assert not (tmp_path / "papers.jsonl").exists()


class Recorder(BaseHTTPRequestHandler):
    def log_message(self, *arguments):
        pass

    def do_GET(self):
        self.server.seen.append((self.path, dict(self.headers.items())))
        body = self.server.recorded(f"https://export.arxiv.org{self.path}")
        self.send_response(200)
        self.send_header("Content-Type", "application/atom+xml")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


@pytest.fixture
def local_arxiv():
    server = ThreadingHTTPServer(("127.0.0.1", 0), Recorder)
    server.seen, server.recorded = [], RecordedArxiv()
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield server
    server.shutdown()


def test_requests_to_arxiv_carry_no_personal_identifier(local_arxiv):
    paper.fetch(f"http://127.0.0.1:{local_arxiv.server_address[1]}/api/query?id_list=2212.06888&max_results=1")
    path, headers = local_arxiv.seen[0]
    assert set(headers) == {"Accept-Encoding", "Host", "User-Agent", "Connection"}
    assert headers["User-Agent"] == "schwarma-paper-server/1"
    assert set(parse_qs(urlparse(path).query)) == {"id_list", "max_results"}


def test_the_server_speaks_mcp_over_stdio_and_logs_what_it_served(tmp_path, local_arxiv):
    config = tmp_path / "paper.toml"
    config.write_text(f'holdout_start = 2025-10-01\narxiv_api = "http://127.0.0.1:{local_arxiv.server_address[1]}'
                      '/api/query"\n')
    messages = [
        {"jsonrpc": "2.0", "id": 1, "method": "initialize",
         "params": {"protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "test"}}},
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
        {"jsonrpc": "2.0", "id": 3, "method": "tools/call",
         "params": {"name": "search_papers", "arguments": {"ids": ["2212.06888v7"]}}},
        {"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {"name": "read_file", "arguments": {}}},
        {"jsonrpc": "2.0", "id": 5, "method": "resources/list"},
        {"jsonrpc": "2.0", "id": 6, "method": "ping"},
    ]
    completed = subprocess.run(["/usr/bin/python3", "-I", str(SERVER), "--log", str(tmp_path / "papers.jsonl"),
                                "--config", str(config)], input="".join(json.dumps(m) + "\n" for m in messages) + "{",
                               capture_output=True, text=True, timeout=60, check=True)
    responses = {response.get("id"): response for response in map(json.loads, completed.stdout.splitlines())}
    assert responses[1]["result"]["protocolVersion"] == "2025-06-18"
    assert responses[1]["result"]["capabilities"] == {"tools": {}}
    tool, = responses[2]["result"]["tools"]
    assert tool["name"] == "search_papers" and tool["annotations"]["readOnlyHint"] is True
    assert set(tool["inputSchema"]["properties"]) == {"query", "ids", "max_results"}
    papers = json.loads(responses[3]["result"]["content"][0]["text"])["papers"]
    assert [(entry["id"], entry["version"], entry["submitted"]) for entry in papers] == [("2212.06888", 6, "2024-08-21")]
    assert responses[4]["error"]["code"] == -32602 and responses[5]["error"]["code"] == -32601
    assert responses[6]["result"] == {} and responses[None]["error"]["code"] == -32700
    assert (tmp_path / "papers.jsonl").read_text() == '{"id": "2212.06888", "version": 6, "submitted": "2024-08-21"}\n'
    assert all(headers["User-Agent"] == "schwarma-paper-server/1" for _, headers in local_arxiv.seen)


@pytest.mark.parametrize("text", ["holdout_start = 2025-10-01T00:00:00Z\n", 'holdout_start = "2025-10-01"\n', ""])
def test_the_holdout_start_must_be_a_toml_date(tmp_path, text):
    (tmp_path / "paper.toml").write_text(text)
    with pytest.raises(ValueError, match="holdout_start"):
        paper.Settings.load(tmp_path / "paper.toml")


def test_a_windows_paper_cutoff_written_from_its_definition_holds_its_holdout_start_and_the_public_arxiv_api(tmp_path):
    from swarms.trading.approvals import install_paper_cutoff
    from tests.test_window_manifest import definition_data
    from swarms.trading.window_manifest import WindowDefinition

    definition = WindowDefinition.model_validate(definition_data() | {"window_id": "window-1"})
    installed = install_paper_cutoff(definition, tmp_path / "windows")
    assert installed == tmp_path / "windows" / "window-1" / "paper.toml"
    settings = paper.Settings.load(installed)
    assert settings == paper.Settings(definition.holdout_start.date(), "https://export.arxiv.org/api/query")
    assert settings.cutoff == definition.holdout_start


def test_a_windows_paper_cutoff_is_readable_by_every_user_under_the_installers_umask(tmp_path):
    """install-host.sh runs approvals under umask 027, which a directory's mkdir mode doesn't escape: the runner and
    the paper server read the cutoff as their own users."""
    import os
    from swarms.trading.approvals import install_paper_cutoff
    from tests.test_window_manifest import definition_data
    from swarms.trading.window_manifest import WindowDefinition

    definition = WindowDefinition.model_validate(definition_data() | {"window_id": "window-1"})
    previous = os.umask(0o027)
    try:
        installed = install_paper_cutoff(definition, tmp_path / "windows")
    finally:
        os.umask(previous)
    assert installed.parent.stat().st_mode & 0o777 == 0o755
    assert installed.stat().st_mode & 0o777 == 0o644


def test_the_server_takes_its_window_cutoff_from_the_wrapper_and_has_no_cutoff_of_its_own(tmp_path):
    with pytest.raises(SystemExit):
        paper.main(["--log", str(tmp_path / "papers.jsonl")])
    assert not hasattr(paper, "CONFIG")
