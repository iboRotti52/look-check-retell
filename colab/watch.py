"""Notebook cell: start colab/run_all.sh, print its progress and download every archive as soon as it appears.
The cell keeps running with the job, so Colab does not treat the runtime as idle. Re-running it does not restart the job."""
import base64, subprocess, time
from pathlib import Path

from google.colab import output


def download(path, chunk=3 << 20):
    """files.download() waits for an idle kernel, which this cell never is; eval_js is answered while a cell runs."""
    data = path.read_bytes()
    output.eval_js("window.parts = []; 1")
    for s in range(0, len(data), chunk):
        output.eval_js(f"window.parts.push(Uint8Array.from(atob('{base64.b64encode(data[s:s + chunk]).decode()}'), c => c.charCodeAt(0))); 1")
    size = output.eval_js("(() => { const b = new Blob(window.parts); const a = document.createElement('a'); a.href = URL.createObjectURL(b);"
                          f" a.download = '{path.name}'; document.body.appendChild(a); a.click(); window.parts = []; return b.size; }})()")
    assert size == len(data), (size, len(data))


job, log = Path("/content/job"), Path("/content/all.log")
seen_path = Path("/content/downloaded.txt")
running = lambda: subprocess.run(["pgrep", "-f", "colab/run_"], capture_output=True).returncode == 0      # any lane
if not log.exists():
    subprocess.Popen("setsid bash colab/run_all.sh >> /content/all.log 2>&1", shell=True, cwd=job)
    time.sleep(3)
idle_since, sent, told = None, False, set()
seen, at = set(seen_path.read_text().split()) if seen_path.exists() else set(), 0
while True:
    alive, text = running(), log.read_text()
    print(text[at:], end="", flush=True); at = len(text)
    for f in sorted((job / "out").glob("*.tgz")):
        key = f"{f.name}:{int(f.stat().st_mtime)}"
        if key not in seen and time.time() - f.stat().st_mtime > 5:
            if sent:                                            # Chrome keeps only the first automatic download of a page and drops the next ones without a word
                if key not in told:
                    told.add(key); print("READY", f.name, f.stat().st_size, "- stop this cell, open the notebook in a NEW tab and run it there", flush=True)
                continue
            download(f); sent = True; seen.add(key); seen_path.write_text("\n".join(seen))
            print("downloaded", f.name, f.stat().st_size, "- check that it is on the Mac", flush=True)
    idle_since = None if alive else idle_since or time.time()
    if idle_since and time.time() - idle_since > 900:          # a lane may be restarted after a failure
        break
    time.sleep(15)
