"""Build the local TH19 link index from public page metadata, without downloading pictures."""
import gzip
import io
import json
import re
import time

from open_layout import GALLERY, INDEX, PLAN, describe, fetch


def main():
    raw = fetch("/sitemaps/bases_en.xml.gz", 4_000_000, GALLERY)
    with gzip.GzipFile(fileobj=io.BytesIO(raw)) as stream:
        site = stream.read(16_000_000).decode()
    paths = sorted(set(path for path in re.findall(
        rf"<loc>https://{re.escape(GALLERY)}(/plans/th_19/[^<]+)</loc>", site)
        if PLAN.fullmatch(path)))
    if not 1 <= len(paths) <= 500:
        raise SystemExit("Unerwartete Größe der Seitenliste. Bisheriger Index bleibt erhalten.")
    entries = {}
    failed = 0
    for path in paths:
        time.sleep(0.65)
        try:
            token, _ = describe(path)
            entries.setdefault(token, path)
        except ValueError as exc:
            failed += 1
            print(path, exc, flush=True)
            if failed >= 5:
                raise SystemExit("Zu viele Fehler. Bisheriger Index bleibt erhalten.")
    if not entries:
        raise SystemExit("Keine passenden Links gefunden.")
    INDEX.parent.mkdir(parents=True, exist_ok=True)
    tmp = INDEX.with_suffix(".tmp")
    tmp.write_text(json.dumps(entries, indent=2, sort_keys=True) + "\n")
    tmp.replace(INDEX)
    print(f"{len(entries)} unterschiedliche Links aus {len(paths)} RH19-Seiten. {failed} Fehler.")


if __name__ == "__main__":
    main()
