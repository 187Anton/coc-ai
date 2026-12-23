"""Kompakte Offline-Auswertung nach jeder Runde, ohne weitere Abhängigkeiten."""
from html import escape


def chart(series, key, title):
    right = max(1, max(n for rows in series.values() for n, _ in rows))
    top = 100 if key != "reward" else 2.5
    lines = [f'<h2>{title}</h2><svg viewBox="0 0 760 240" role="img" aria-label="{title}">']
    for i in range(5):
        y = 206 - i * 46
        lines.append(f'<path d="M56 {y}H732" stroke="#d8dee8"/><text x="4" y="{y+4}">{top*i/4:g}</text>')
    for i in range(min(right, 6)+1):
        n = round(i*right/min(right, 6))
        lines.append(f'<text x="{56+676*n/right}" y="229" text-anchor="middle">{n}</text>')
    for color, rows in series.items():
        points = [(56+676*n/right, 206-184*value[key]/top) for n, value in rows]
        coords = " ".join(f"{x:.2f},{y:.2f}" for x,y in points)
        lines.append(f'<polyline points="{coords}" stroke="{color}" stroke-width="2.5" fill="none"/>')
        for (x,y), (n,value) in zip(points,rows):
            lines.append(f'<circle cx="{x}" cy="{y}" r="3" fill="{color}"><title>Runde {n} · {value[key]:.2f}</title></circle>')
    return "".join(lines) + "</svg>"


def dashboard(folder, baseline, history, best):
    rows = [dict(round=0, **baseline), *history]
    colors = {"training": "#1559bd", "validation": "#b44110"}
    series = {color: [(r["round"], r[k]["total"]) for r in rows if k in r] for k,color in colors.items()}
    text = ['''<!doctype html><html lang="de"><meta charset="utf-8"><title>COC-AI · multi2</title>
    <style>body{font:16px system-ui;color:#17283d;max-width:820px;margin:40px auto;padding:0 20px}
    svg,table{width:100%}svg{font-size:13px;fill:#445069}th,td{text-align:right;border-bottom:1px solid #ddd;padding:7px}
    th:first-child,td:first-child{text-align:left}h2{margin-top:34px;font-size:19px}</style>
    <h1>COC-AI · multi2</h1>''',
    f"<p>Beste Validierung in Runde <b>{best['round']}</b> mit {best['score']:.4f} Belohnung.</p>",
    '<b style="color:#1559bd">Training vor dem Update</b> · <b style="color:#b44110">Validierung nach dem Update</b>',
    '<p>Runde 0 zeigt das Startnetz. Die waagerechte Achse zählt Trainingsrunden.</p>']
    for key, title in (("reward", "Mittlere Belohnung"), ("damage", "Mittlere Zerstörung in %"),
                       ("triple_pct", "Angriffe mit drei Sternen in %")):
        text.append(chart(series, key, title))
    for k,title in (("validation","Validierung"), ("training","Training")):
        row = next(r for r in reversed(rows) if k in r)
        for group,label in (("bases","Basis"), ("turns","Lage")):
            text.append(f"<h2>{title} · Runde {row['round']}</h2><table><tr><th>{label}</th><th>Start Ø</th>"
                        "<th>Jetzt Ø</th><th>3 Sterne</th><th>Quote</th></tr>")
            for name,g in row[k][group].items():
                start = baseline[k][group][str(name)]
                text.append(f"<tr><td>{escape(str(name))}</td><td>{start['damage']:.1f}%</td>"
                            f"<td>{g['damage']:.1f}%</td><td>{g['triples']}/{g['n']}</td><td>{g['triple_pct']:.1f}%</td></tr>")
            text.append("</table>")
    tmp = folder / "report.html.tmp"
    tmp.write_text("".join(text)+"</html>", encoding="utf-8")
    tmp.replace(folder / "report.html")
