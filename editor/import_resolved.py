"""Install offline RH19 resolver records for OpenLayout lookup. Never import captures as coordinates."""
import argparse
import json
from pathlib import Path

if __package__:
    from . import open_layout as layouts
else:
    import open_layout as layouts


def palette():
    raw = Path(__file__).with_name("index.html").read_text(encoding="utf-8")
    raw = raw.split('<script id="catalogue" type="application/json">')[1].split('</script>')[0]
    return {entry["gid"]: entry for entry in json.loads(raw).values()}


def validate(doc, objects):
    try:
        token = doc["input"]["normalized_identifier"]
        village = doc["village"]
        placements = village["layout"]["objects"]
        if (doc["resolution"]["status"] != "resolved" or not layouts.TOKEN.fullmatch(token)
                or village["village_type"] != "home" or village["town_hall_level"] != 19
                or not isinstance(placements, list) or not 1 <= len(placements) <= 44*44):
            raise ValueError("Keine aufgelöste RH19-Heimatbasis")
        used, halls = set(), 0
        for item in placements:
            spec = objects[item["data"]["global_id"]]
            x, y = item["x"], item["y"]
            level = item.get("level")
            if type(x) is not int or type(y) is not int or (
                    level is not None and (type(level) is not int or not 1 <= level <= spec["level"])):
                raise ValueError("Ungültige Koordinaten oder Stufe")
            if spec["group"] == "hall":
                halls += 1
                if level not in (None, 19):
                    raise ValueError("Falsche Rathausstufe")
            for u in range(x, x+spec["w"]):
                for v in range(y, y+spec["h"]):
                    if not (3 <= u < 47 and 3 <= v < 47) or (u, v) in used:
                        raise ValueError("Überlappung oder Position außerhalb des Spielfelds")
                    used.add((u, v))
        if halls != 1:
            raise ValueError("Genau ein Rathaus erwartet")
        return token, len(placements)
    except (TypeError, KeyError, AttributeError) as exc:
        raise ValueError("Unbekanntes Format oder unbekannte Objekt-ID") from exc


def install(doc, objects):
    token, count = validate(doc, objects)
    previous = layouts.resolved(token)
    if previous:
        if previous["village"] != doc["village"]:
            raise ValueError("Abweichende Daten zur selben ID. Vorhandene Datei bleibt erhalten")
        return "bekannt", count
    # Keep only data needed by the editor. No source account or session metadata.
    record = dict(input=dict(normalized_identifier=token, action="OpenLayout"),
                  resolution=dict(status="resolved"), village=doc["village"])
    data = json.dumps(record, allow_nan=False, separators=(",", ":")).encode()
    if len(data) > 4_000_000:
        raise ValueError("Datensatz zu groß")
    layouts.PRIVATE.mkdir(exist_ok=True, parents=True)
    file = layouts.PRIVATE / (token.encode().hex() + ".json")
    with file.open("xb") as stream:
        stream.write(data)
    return "hinzugefügt", count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sources", type=Path, nargs="+")
    args = parser.parse_args()
    table = palette()
    failed = total = 0
    for source in args.sources:
        for path in sorted(source.glob("*.json")) if source.is_dir() else [source]:
            try:
                if path.stat().st_size > 100_000_000:
                    raise ValueError("Datei zu groß")
                doc = json.loads(path.read_bytes())
            except (ValueError, OSError) as exc:
                print(path.name, exc)
                failed += 1
                continue
            for n, entry in enumerate(doc if isinstance(doc, list) else [doc], 1):
                total += 1
                try:
                    status, count = install(entry, table)
                    print(path.name, n, status, count, "Objekte", "" if count == 500 else "– Bestand prüfen")
                except (ValueError, OSError) as exc:
                    print(path.name, n, exc)
                    failed += 1
    print(f"{total} Einträge geprüft. {failed} Fehler.")
    return int(bool(failed or not total))


if __name__ == "__main__":
    raise SystemExit(main())
