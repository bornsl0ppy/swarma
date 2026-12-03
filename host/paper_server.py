#!/usr/bin/python3 -I
"""An MCP server over stdio whose one tool finds arXiv papers as they stood before the sealed holdout.

For every paper it serves the newest version submitted before the holdout start in the window's paper cutoff, which
schwarma-ask passes as --config, re-fetched by its versioned id, because arXiv search returns the latest version.
Papers with no earlier version are omitted, and every paper served is logged with its id, version and submission date
to the call's paper log. Requests carry no personal identifier. Standard library only; installed as
/usr/local/lib/schwarma/paper_server.py (root 0755).
"""
import argparse
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta, timezone
import json
from pathlib import Path
import re
import sys
import time as clock
import tomllib
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ElementTree

ARXIV_API = "https://export.arxiv.org/api/query"
USER_AGENT = "schwarma-paper-server/1"
REQUEST_SPACING_SECONDS = 3.0
REQUEST_TIMEOUT_SECONDS = 30
MAX_RESULTS = 20
MAX_QUERY_LENGTH = 500
PROTOCOL_VERSION = "2025-06-18"
ATOM = {"atom": "http://www.w3.org/2005/Atom"}
PAPER_ID = re.compile(r"^(?P<id>\d{4}\.\d{4,5}|[a-z][a-z.-]*/\d{7})(?:v\d+)?$")
ENTRY_ID = re.compile(r"/abs/(?P<id>.+)v(?P<version>\d+)$")
TOOL = {
    "name": "search_papers",
    "description": (
        "Find arXiv papers. Pass either query, in arXiv search syntax such as 'abs:\"funding rate\" AND cat:q-fin.*', "
        "or ids, a list of arXiv ids. Each paper comes as the newest version submitted before the research cutoff, "
        "with its id, version, submission date, title, authors and abstract; papers with no such version are left "
        "out. Cite papers by id and version."),
    "inputSchema": {
        "type": "object",
        "properties": {
            "query": {"type": "string", "minLength": 1, "maxLength": MAX_QUERY_LENGTH},
            "ids": {"type": "array", "items": {"type": "string"}, "minItems": 1, "maxItems": MAX_RESULTS},
            "max_results": {"type": "integer", "minimum": 1, "maximum": MAX_RESULTS, "default": 10},
        },
        "additionalProperties": False,
    },
    "annotations": {"title": "arXiv papers before the cutoff", "readOnlyHint": True, "openWorldHint": True},
}


class InvalidArguments(ValueError):
    pass


@dataclass(frozen=True)
class Settings:
    holdout_start: date
    arxiv_api: str = ARXIV_API

    @property
    def cutoff(self):
        return datetime.combine(self.holdout_start, time.min, tzinfo=timezone.utc)

    @classmethod
    def load(cls, path):
        data = tomllib.loads(Path(path).read_text())
        holdout_start = data.get("holdout_start")
        if not isinstance(holdout_start, date) or isinstance(holdout_start, datetime):
            raise ValueError(f"{path} needs holdout_start as a TOML date")
        return cls(holdout_start, data.get("arxiv_api", ARXIV_API))


@dataclass(frozen=True)
class Entry:
    id: str
    version: int
    submitted: datetime
    title: str
    authors: tuple
    abstract: str

    def record(self):
        return {"id": self.id, "version": self.version, "submitted": self.submitted.date().isoformat(),
                "title": self.title, "authors": list(self.authors), "abstract": self.abstract}


def fetch(url):
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=REQUEST_TIMEOUT_SECONDS) as response:
        return response.read()


class Arxiv:
    """The arXiv API, at most one request every three seconds as its terms ask."""

    def __init__(self, api=ARXIV_API, fetch=fetch, sleep=clock.sleep, monotonic=clock.monotonic):
        self.api, self.fetch, self.sleep, self.monotonic = api, fetch, sleep, monotonic
        self.last_request = None

    def query(self, **parameters):
        if self.last_request is not None:
            wait = REQUEST_SPACING_SECONDS - (self.monotonic() - self.last_request)
            if wait > 0:
                self.sleep(wait)
        try:
            body = self.fetch(f"{self.api}?{urllib.parse.urlencode(parameters)}")
        finally:
            self.last_request = self.monotonic()
        return parse_feed(body)


def parse_feed(body):
    entries = []
    for element in ElementTree.fromstring(body).findall("atom:entry", ATOM):
        identifier = ENTRY_ID.search(element.findtext("atom:id", "", ATOM))
        if identifier is None:
            continue
        updated = element.findtext("atom:updated", "", ATOM)
        entries.append(Entry(identifier["id"], int(identifier["version"]),
                             datetime.fromisoformat(updated.replace("Z", "+00:00")),
                             _clean(element.findtext("atom:title", "", ATOM)),
                             tuple(_clean(author.findtext("atom:name", "", ATOM))
                                   for author in element.findall("atom:author", ATOM)),
                             _clean(element.findtext("atom:summary", "", ATOM))))
    return entries


def _clean(text):
    return " ".join(text.split())


def search(arxiv, settings, arguments):
    """The newest version before the cutoff of every paper the query or ids find, in arXiv's order."""
    query, ids, max_results = _validated(arguments)
    if query is not None:
        last_minute = (settings.cutoff - timedelta(minutes=1)).strftime("%Y%m%d%H%M")
        found = arxiv.query(search_query=f"({query}) AND submittedDate:[190001010000 TO {last_minute}]", start=0,
                            max_results=max_results)[:max_results]
    else:
        found = arxiv.query(id_list=",".join(ids), max_results=len(ids))
    newest = {}
    for entry in found:
        newest.setdefault(entry.id, entry.version)
    if not newest:
        return []
    versioned = [f"{paper}v{version}" for paper, last in newest.items() for version in range(1, last + 1)]
    earlier = {}
    for entry in arxiv.query(id_list=",".join(versioned), max_results=len(versioned)):
        if entry.id in newest and entry.submitted < settings.cutoff:
            if entry.id not in earlier or entry.version > earlier[entry.id].version:
                earlier[entry.id] = entry
    return [earlier[paper] for paper in newest if paper in earlier]


def _validated(arguments):
    if not isinstance(arguments, dict) or set(arguments) - {"query", "ids", "max_results"}:
        raise InvalidArguments("pass query or ids, and optionally max_results")
    query, ids, max_results = arguments.get("query"), arguments.get("ids"), arguments.get("max_results", 10)
    if (query is None) == (ids is None):
        raise InvalidArguments("pass exactly one of query and ids")
    if query is not None and not (isinstance(query, str) and 0 < len(query.strip()) <= MAX_QUERY_LENGTH):
        raise InvalidArguments(f"query must be a non-empty string of at most {MAX_QUERY_LENGTH} characters")
    if ids is not None:
        if not (isinstance(ids, list) and 0 < len(ids) <= MAX_RESULTS):
            raise InvalidArguments(f"ids must be a list of 1 to {MAX_RESULTS} arXiv ids")
        matches = [PAPER_ID.match(paper) if isinstance(paper, str) else None for paper in ids]
        if None in matches:
            raise InvalidArguments("ids must be arXiv ids such as 2212.06888 or q-fin/0601001")
        ids = list(dict.fromkeys(match["id"] for match in matches))
    if not (isinstance(max_results, int) and not isinstance(max_results, bool) and 0 < max_results <= MAX_RESULTS):
        raise InvalidArguments(f"max_results must be an integer from 1 to {MAX_RESULTS}")
    return (query.strip() if query is not None else None), ids, max_results


class PaperServer:
    def __init__(self, settings, log, arxiv):
        self.settings, self.log, self.arxiv = settings, Path(log), arxiv

    def handle(self, message):
        """The JSON-RPC response to one message, or None for a notification."""
        if not isinstance(message, dict):
            return _error(None, -32600, "Invalid request")
        method, identifier = message.get("method"), message.get("id")
        if identifier is None:
            return None
        if method == "initialize":
            requested = (message.get("params") or {}).get("protocolVersion")
            return _result(identifier, {"protocolVersion": requested if isinstance(requested, str)
                                        else PROTOCOL_VERSION, "capabilities": {"tools": {}},
                                        "serverInfo": {"name": "paper", "version": "1"}})
        if method == "ping":
            return _result(identifier, {})
        if method == "tools/list":
            return _result(identifier, {"tools": [TOOL]})
        if method == "tools/call":
            params = message.get("params") or {}
            if params.get("name") != TOOL["name"]:
                return _error(identifier, -32602, f"Unknown tool: {params.get('name')}")
            return _result(identifier, self.call(params.get("arguments") or {}))
        return _error(identifier, -32601, f"Method not found: {method}")

    def call(self, arguments):
        try:
            papers = search(self.arxiv, self.settings, arguments)
        except InvalidArguments as error:
            return _tool_error(str(error))
        except (OSError, ValueError, ElementTree.ParseError) as error:
            return _tool_error(f"arXiv request failed: {error}")
        with self.log.open("a") as log:
            for paper in papers:
                log.write(json.dumps({"id": paper.id, "version": paper.version,
                                      "submitted": paper.submitted.date().isoformat()}) + "\n")
        text = json.dumps({"papers": [paper.record() for paper in papers]}, ensure_ascii=False)
        return {"content": [{"type": "text", "text": text}], "isError": False}

    def serve(self, reader, writer):
        for line in reader:
            if not line.strip():
                continue
            try:
                message = json.loads(line)
            except ValueError:
                response = _error(None, -32700, "Parse error")
            else:
                response = self.handle(message)
            if response is not None:
                writer.write(json.dumps(response) + "\n")
                writer.flush()


def _result(identifier, result):
    return {"jsonrpc": "2.0", "id": identifier, "result": result}


def _error(identifier, code, message):
    return {"jsonrpc": "2.0", "id": identifier, "error": {"code": code, "message": message}}


def _tool_error(message):
    return {"content": [{"type": "text", "text": message}], "isError": True}


def main(argv=None):
    parser = argparse.ArgumentParser(description="arXiv papers as of the sealed holdout start, over MCP stdio")
    parser.add_argument("--log", required=True, help="the call's paper log")
    parser.add_argument("--config", required=True, help="the window's paper cutoff, "
                                                         "/etc/schwarma/windows/<window>/paper.toml")
    arguments = parser.parse_args(argv)
    settings = Settings.load(arguments.config)
    PaperServer(settings, arguments.log, Arxiv(settings.arxiv_api)).serve(sys.stdin, sys.stdout)


if __name__ == "__main__":
    main()
