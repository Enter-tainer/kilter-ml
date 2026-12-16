"""Download catalog hold-set image layers for cross boards (decoy/grasshopper/soill/touchstone)."""
import sqlite3, subprocess, json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HOST = {'decoy': 'api.decoyboardapp.com', 'grasshopper': 'api.grasshopperboardapp.com',
        'soill': 'api.soillboardapp.com', 'touchstone': 'api.touchstoneboardapp.com'}
cat = sqlite3.connect(ROOT / 'data/cross/catalog.db').cursor()
report = {}
for b, host in HOST.items():
    rows = list(cat.execute(
        'select distinct image_filename from board_product_sizes_layouts_sets where board_type=? and image_filename is not null', (b,)))
    dest = ROOT / f'data/cross/{b}_images'
    ok = 0; missing = []
    for (rel,) in rows:
        p = dest / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        if p.exists() and p.stat().st_size > 100:
            ok += 1; continue
        url = f'https://{host}/{rel}' if rel.startswith('img/') else f'https://{host}/img/{rel}'
        r = subprocess.run(['curl', '-sL', '-A', 'Mozilla/5.0', '-f', '-o', str(p), url], capture_output=True)
        if r.returncode == 0 and p.exists() and p.stat().st_size > 100:
            ok += 1
        else:
            missing.append(rel)
            if p.exists(): p.unlink()
    report[b] = dict(catalog_rows=len(rows), downloaded=ok, missing=missing)
    print(b, report[b])
(ROOT / 'scratch/cross_image_download_log.json').write_text(json.dumps(report, indent=2))
