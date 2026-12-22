"""Refresh the embedded RH19 palette from the prepared sibling checkout."""
import json
import sys
from pathlib import Path

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parents[1] / 'clash-battle-engine/tools/village-viewer'))
sys.path.insert(0, str(here.parent / 'tools'))
from max_levels import max_level
from village_editor import catalogue

data, files = catalogue()
palette = {}
for key, spec in data['modes']['home'].items():
    table, path = files[key]
    gid = 94000000 if table == 'hero_flags' else json.loads(path.read_bytes())['identity']['global_id']
    level = 19 if key == 'Town Hall' else max_level(path)
    palette[key] = dict(w=spec['w'], h=spec['h'], group=spec['group'], level=level, gid=gid)
assert len({v['gid'] for v in palette.values()}) == len(palette)
page = here / 'index.html'
start, rest = page.read_text().split('<script id="catalogue" type="application/json">')
_, end = rest.split('</script>', 1)
page.write_text(start + '<script id="catalogue" type="application/json">' +
                json.dumps(palette, separators=(',', ':')) + '</script>' + end)
