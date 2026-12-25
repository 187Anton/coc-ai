"""Resolve a TH19 ID locally, then by exact match to a public screenshot."""
import base64
import html
import json
import re
import subprocess
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

ROOT = Path(__file__).resolve().parents[1]
ENGINE = ROOT.parent / "clash-battle-engine/examples/villages"
PRIVATE = ROOT / "drafts/resolved"
INDEX = ROOT / "drafts/open-layout-index.json"
GAME = "link.clashofclans.com"
GALLERY = "clashofclans-layouts.com"
PLAN = re.compile(r"/plans/th_19/(defence|farm|troll|war)_([0-9]{1,5})\.html")
TOKEN = re.compile(r"TH19:(?:HV|WB):[A-Za-z0-9_-]{32}")


def fetch(path, limit, host="clash-bases.com"):
    if host not in ("clash-bases.com", GALLERY) or not path.startswith("/"):
        raise ValueError("Quelle nicht unterstützt.")
    try:
        proc = subprocess.run(
            ["curl", "-q", "--fail", "--silent", "--max-time", "12", "--max-filesize",
             str(limit), "--proto", "=https", "--write-out", "%{http_code}", "https://" + host + path],
            capture_output=True, timeout=15, check=True,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise ValueError("Abruf fehlgeschlagen. Link, Netzwerk und curl prüfen.") from exc
    if proc.stdout[-3:] != b"200" or len(proc.stdout) > limit + 3:
        raise ValueError("Die Seite oder das Bild ist nicht direkt verfügbar.")
    return proc.stdout[:-3]


def identifier(url):
    parsed = urlsplit(url.strip())
    args = parse_qs(parsed.query, keep_blank_values=True, max_num_fields=16)
    ids = args.get("id", [])
    if (parsed.scheme != "https" or parsed.netloc.lower() != GAME or
            not re.fullmatch(r"/?(?:[a-zA-Z]{2}(?:[-_][a-zA-Z]{2})?/?)?", parsed.path)
            or args.get("action") != ["OpenLayout"] or len(ids) != 1):
        raise ValueError("Bitte einen vollständigen Supercell-OpenLayout-Link einfügen.")
    if not TOKEN.fullmatch(ids[0]):
        raise ValueError("Nur vollständige RH19-Links für Heimatdorf oder Kriegsbasis werden unterstützt.")
    return ids[0]


def describe(path):
    match = PLAN.fullmatch(path)
    if not match:
        raise ValueError("Einzelne RH19-Basisseite erwartet.")
    page = html.unescape(fetch(path, 2_000_000, GALLERY).decode("utf-8", "replace"))
    links = set(re.findall(r"""href\s*=\s*["'](https://link\.clashofclans\.com/[^"']*OpenLayout[^"']*)["']""", page))
    kind, number = match.groups()
    picture = f"/pics/th19_plans/{kind}/original/th19_{kind}_{number}.jpg"
    if len(links) != 1 or picture not in page:
        raise ValueError("Kein eindeutig zugeordnetes Originalbild mit Spiellink.")
    return identifier(links.pop()), picture


def resolved(token):
    for folder in (PRIVATE, ENGINE):
        if not folder.is_dir():
            continue
        for file in folder.glob("*.json" if folder == PRIVATE else "th19-*.json"):
            try:
                if file.is_symlink() or file.stat().st_size > 4_000_000:
                    continue
                doc = json.loads(file.read_bytes())
                if (doc["resolution"]["status"] == "resolved"
                        and doc["input"]["normalized_identifier"] == token
                        and doc["village"]["town_hall_level"] == 19
                        and doc["village"]["village_type"] == "home"
                        and doc["village"]["layout"]["objects"]):
                    return {"village": doc["village"]}
            except (OSError, TypeError, KeyError, ValueError):
                continue
    return None


def catalog():
    try:
        index = json.loads(INDEX.read_bytes())
    except (OSError, ValueError):
        return {}
    if not isinstance(index, dict):
        return {}
    return {key: path for key, path in index.items()
            if TOKEN.fullmatch(key) and isinstance(path, str) and PLAN.fullmatch(path)}


def lookup(url):
    parsed = urlsplit(url.strip())
    path = None
    if parsed.scheme == "https" and parsed.netloc.lower() == GALLERY:
        path = re.sub(r"^/[a-z]{2}(?=/plans/)", "", parsed.path)
        token, picture = describe(path)
    else:
        token = identifier(url)
    record = resolved(token)
    if record:
        return {"layoutId": token, "record": record}
    if not path:
        path = catalog().get(token)
        if not path:
            return {"layoutId": token, "missing": True}
        # Never pass the submitted ID to a search engine. Verify the current page
        # before fetching its picture. A gallery may reuse a page for another ID.
        actual, picture = describe(path)
        if actual != token:
            raise ValueError("Katalogeintrag veraltet. Kein Bild übernommen.")
    data = fetch(picture, 8_000_000, GALLERY)
    if not data.startswith(b"\xff\xd8\xff"):
        raise ValueError("Das Originalbild lässt sich nicht lesen.")
    return {"layoutId": token, "source": "https://" + GALLERY + path,
            "id": Path(path).stem, "images": ["data:image/jpeg;base64," + base64.b64encode(data).decode()]}
