"""Path setup shared by all scripts (no absolute paths).
RESDIR: output directory (default <repo>/results/full/, override with env CHAIN_RESDIR).
SCRIPTS: this directory.  DATA: <repo>/data/ (external data, see data/README.md)."""
import os, sys, pathlib
ROOT = pathlib.Path(__file__).resolve().parents[1]
for p in (ROOT / 'src', ROOT / 'src' / 'chainsideways' / 'analysis'):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
RESDIR = os.environ.get('CHAIN_RESDIR', str(ROOT / 'results' / 'full')) + os.sep
SCRIPTS = str(ROOT / 'scripts') + os.sep
DATA = str(ROOT / 'data') + os.sep
os.makedirs(RESDIR, exist_ok=True)
