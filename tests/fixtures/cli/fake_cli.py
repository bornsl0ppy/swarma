"""A stand-in for either CLI. It reads its script from <executable>.json, records how it was run, logs papers as the
paper server would, and replays a captured event stream."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time


def paper_log(argv):
    for index, argument in enumerate(argv):
        if argument.startswith("mcp_servers.paper.args="):
            arguments = json.loads(argument.split("=", 1)[1])
            return arguments[arguments.index("--log") + 1]
        if argument == "--mcp-config":
            arguments = json.loads(argv[index + 1])["mcpServers"]["paper"]["args"]
            return arguments[arguments.index("--log") + 1]
    return None


script = json.loads(Path(sys.argv[0] + ".json").read_text())
prompt = sys.stdin.buffer.read()
Path(script["record"]).write_text(json.dumps({
    "argv": sys.argv, "environment": dict(os.environ), "stdin": prompt.decode(), "cwd": os.getcwd(),
    "cwd_entries": os.listdir("."), "pid": os.getpid()}))
log = paper_log(sys.argv)
if log is not None:
    with open(log, "a") as handle:
        handle.writelines(line + "\n" for line in script.get("paper_log", []))
if script.get("orphan"):
    orphan = subprocess.Popen(["sleep", "300"])
    Path(script["orphan"]).write_text(str(orphan.pid))
time.sleep(script.get("sleep", 0))
if script.get("flood"):
    sys.stdout.write("x" * script["flood"])
if "events" in script:
    sys.stdout.write(Path(script["events"]).read_text())
sys.stdout.write(script.get("stdout", ""))
sys.stderr.write(script.get("stderr", ""))
sys.exit(script.get("exit_code", 0))
