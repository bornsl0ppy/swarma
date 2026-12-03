from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
FIRST_PRODUCER = "tests/fixtures/protocol_simulation_producer.zip"
FOLLOW_UP_PRODUCER = "tests/fixtures/protocol_simulation_producer_v3.zip"
REVALIDATION_PRODUCER = "tests/fixtures/protocol_simulation_producer_v4.zip"
CAP_AND_OVERLAP_PRODUCER = "tests/fixtures/protocol_simulation_producer_v5.zip"
SHAPES_PRODUCER = "tests/fixtures/protocol_simulation_producer_v6.zip"
FINAL_V7_PRODUCER = "tests/fixtures/protocol_simulation_producer_v7.zip"
_DRIVER = """
import importlib.util
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

archive, calls = json.loads(sys.stdin.read())
with TemporaryDirectory() as directory:
    with ZipFile(archive) as producer:
        producer.extractall(directory)
        names = set(producer.namelist())
    for name in ('protocol_settings', 'statistics', 'gates', 'campaign_verdict', 'neighbourhood', 'protocol_simulator'):
        if name + '.py' in names:
            spec = importlib.util.spec_from_file_location('swarms.trading.' + name, Path(directory) / (name + '.py'))
            module = importlib.util.module_from_spec(spec)
            sys.modules[spec.name] = module
            spec.loader.exec_module(module)
    results = []
    for function, arguments, settings in calls:
        keywords = {}
        if settings is not None:
            keywords['settings'] = sys.modules['swarms.trading.protocol_settings'].ProtocolSettings.model_validate(settings)
        results.append(getattr(sys.modules['swarms.trading.protocol_simulator'], function)(*arguments, **keywords))
print(json.dumps(results, sort_keys=True, allow_nan=False))
"""


def run_archived_producer(archive, calls):
    completed = subprocess.run([sys.executable, "-c", _DRIVER], input=json.dumps([archive, calls]),
                               cwd=ROOT, capture_output=True, text=True, check=True)
    return json.loads(completed.stdout)


@dataclass(frozen=True)
class ArchivedWindow:
    """A recorded simulation's window definition, in the format before code versions: its canonical hash, its
    settings as recorded, which its archived producer reads, and the source hashes it froze."""
    sha256: str
    settings: dict
    code_hashes: dict


def archived_window(path):
    from swarms.trading.window_manifest import canonical_bytes

    record = json.loads(Path(path).read_text())
    return ArchivedWindow(sha256(canonical_bytes(record)).hexdigest(), record["settings"], record["code_hashes"])
