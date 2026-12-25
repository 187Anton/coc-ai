# Architekturentscheidung: simulationsgestützter Angriffslehrer

Stand 24.12.2026, COC-AI `abba9a6`, lokale Engine `328d1d6`.
Status: Architektur freigegeben; erster Vergleich implementiert. Native Messung im Codespace ausstehend.

## Befunde und Datenbasis

Quellen: `training/replay_search.py`, `training/attack_search.py`,
`training/lookahead.py`, `attack/engine_live.py`, `attack/game_state.py`,
`attack/tactical.py`, `training/strength_probe.py`, `training/teacher_*`,
`training/lalo_env.py`, `training/engine_probe.py`, native Worker-/Python-API
sowie die übermittelten Konsolenprotokolle der Codespace-Läufe. Die vollständigen
nativen Ergebnisverzeichnisse liegen nicht in der lokalen Mac-Arbeitskopie.
Keine neue native Messung oder Evaluation einer Testbasis durchgeführt.

### Replay-Suche

| Mutation | Base08 | Base11 | Base15 | Gesamt |
|---|---:|---:|---:|---:|
| finish_two_targets | 40 | 34 | 30 | 104 |
| finish_defense_cleanup | 13 | 14 | 12 | 39 |
| finish_pair | 5 | 10 | 6 | 21 |
| finish_freeze_pair | 18 | 17 | 14 | 49 |
| finish_position | 19 | 21 | 27 | 67 |
| finish_timing | 1 | 0 | 7 | 8 |
| residual_target | 48 | 48 | 48 | 144 |
| Allgemeine position/timing | 0 | 0 | 0 | 0 |
| Gesamt | 144 | 144 | 144 | 432 |

`proposals` liefert zuerst sämtliche Schlussphasen- und danach die
Restgebäude-Vorschläge, erst dann allgemeine Mutation. Die pro Elternteil
und Zielmodus getrennten Generatoren und der Wechsel der Elite verhindern,
dass das Budget zuverlässig bis in den allgemeinen Bereich gelangt. Die
Quote von zwei Dritteln `finish` und einem Drittel ohne `finish` ist keine
Quote für unterschiedliche Aktionsphasen. Acht `finish_timing`-Varianten
sind speziell auf Restgebäude gerichtete Timingänderungen, keine allgemeine
Timing-Suche. `retime` kann nur innerhalb benachbarter Wartezeiten ändern,
nicht über andere Befehle hinweg. Die vorhandene `balanced`-Option schützt
ursprüngliche Elternlinien, aber nicht die Mutationstypen.

`replay05`: 360 weitere Versuche, 240 Combat-Spells und 120 residual_target.
Von 240 Combat-Varianten ändern 180 tatsächlich eine Zauberposition, 60
bleiben unverändert. Drei erlaubte Varianten schlagen ihren jeweiligen
Elternangriff (167 schlechter, zehn gleich), 113 unterschiedliche geänderte
Befehlsfolgen innerhalb der jeweiligen Basis. Haste allein: 60 Änderungen,
alle schlechter, nur 14 unterschiedliche Befehlsfolgen. Freeze allein:
auf Base08/Base11 kein geometrisch besserer Kandidat erzeugt, kein Beweis
optimaler nativer Platzierung. Beste neue Base15-Variante (86 %, Versuch
114, Seed -258) stammt aus residual_target, nicht Combat Spells. Die
geometrischen Scores berücksichtigen aktuelle, nicht künftige Ziele/Schüsse,
keine Wirkung laufender Zauber oder tatsächlich eingesparte Lebenspunkte.

| Basis | Ursprung replay04 | Rekord replay04 | Mittel replay04 | Rekord replay05 | Mittel replay05 |
|---|---:|---:|---:|---:|---:|
| Base08 | 90 | 93 | 82.46 | 93 | 82.72 |
| Base11 | 77 | 80 | 69.91 | 80 | 69.68 |
| Base15 | 79 | 81 | 75.30 | 86 | 75.80 |

Keine Triples in diesen sechs Basis-/Lauf-Kombinationen. Die mittleren Werte
sind aufgrund der fortgesetzten Suche kein kontrollierter Methodenvergleich.
5 von 8 bisher untersuchten Trainingslayouts mit mindestens einem gefundenen
Triple; 114 verifizierte Varianten sind keine 114 unabhängigen Strategien.

### Eröffnungssuche

search05: je Basis 240 Kurzläufe, 12 ausgewählte Präfixe, 36 neue volle
Angriffe. Nur 30/26/30 unterschiedliche neue Befehlsfolgen (Base08/11/15),
22 von 108 redundant nach dem vorhandenen `moves`-Schlüssel. Anzahl
unterschiedlicher Kurzlauf-Präfixe ohne Rohdaten unbekannt. Die besten neuen
Zweisterner erzielen 78/79/77 %, kein Triple. Die zwei besten itzu-/selinho-
Templates, 24 geometrischen Linien, fünf Timingprofile, je sechs Linien
und drei Einstiegskandidaten begrenzen den Raum. Duke- und Queen-Ort sind
gekoppelt; pro Linie ist ein Erdbebenziel aus der Heuristik festgelegt.
Einstiegsvarianten können zu identischen Aktionen führen. Frühes Ranking
nach Rathaus-HP, Luftbedrohung und Helden-HP ist keine validierte Prognose
der späteren Hauptarmee. Vollständige Ergebnisse müssen die Auswahl bestimmen.

### Weitere Integritätsgrenzen

`LaloEnv.step` zählt bestimmte native Hero-Rejections absichtlich nicht
wegen früherer Fehlalarme. Daher bedeutet `rejected=0` nicht, dass alle
nativen Befehlsquittungen bestätigt wurden. Für künftige Rollouts Quittungen
und sichtbare/privilegierte Actor-Evidenz getrennt erfassen. Der bisherige
Legacy-Netzadapter verwendet exakte aggregierte HP, geschätzte Tesla-Reveals
und aus der Szene abgeleitete Werte; er ist kein garantierter Screen-Only-
Adapter. Der neue Teacher-Export ist davon getrennt und verwendet eine
öffentliche, gefilterte Engine-Projektion. Der generische öffentliche
`GameState` enthält jedoch noch Level und numerische Verteidigungsprofile
aus der jeweiligen Szene; der Teacher-Exporter verwirft diese ausdrücklich.
`PublicView` nutzt für die Taktik seine öffentliche Layout-Hypothese. Eine
einheitliche, streng erlaubnislistenbasierte Schnittstelle ist erforderlich,
bevor ein neues Modell auf den generischen Zustand zugreift. Auch die
gefilterte Engine-Projektion ist kein Bildschirm.

## Engine-Fähigkeiten und Entscheidung

- `ReplaySession.live_step`: echte native Alternative bis zu absoluten Ticks;
  16 ms pro Tick. Actor-Visuals liefern Team, Winkel, Ziel, Flags; HP und
  Positionen aus Actor-Frame. `actorExits`, Projektil-/Beam-, Spell- und
  Defense-Frames (frozen/spent/angle/tier) sind im Worker vorhanden. Der
  COC-AI-Adapter integriert davon nicht alles. Ereignisse und Damage-Attribution
  müssen hinsichtlich Semantik/fehlender Daten validiert werden.
- `ReplayPool.run` / `run_many`: vollständige kompilierte Replays mit wenigen
  oder keinen Frames; parallele unabhängige Worker. Einen schnellen Pfad für
  statische Kandidaten erst durch Ergebnis-/Timing-/Gültigkeitsvergleich
  mit `LaloEnv` freigeben. `run_many` allein ist kein State-Fork.
- Keine öffentliche native Clone-/Restore-Funktion gefunden. `clash_reset`
  zerstört und erzeugt den nativen Kontext neu. Ein Frame ist kein Snapshot.
  Verzweigen über exakte Befehlspräfixe; zwei Worker teilen keine Session.
- Alter Codespace-Probe (Base07/10): gleiche Präfixe, Wiederholungen und Reset
  stimmen in den beobachteten Frames überein; 5–40 s vereinfachte Zukunft
  ca. 12–92 ms, gesamte Probe ca. 36–116 ms, Zukunft ca. 368–601x Echtzeit;
  zwei Worker ca. 1.09–1.14x Speedup. Kein repräsentativer Lalo-Benchmark.
  Native Laufzeit auf dem lokalen ARM-Mac nicht verfügbar. Volle Kämpfe,
  30/60/90-s-Präfixe und 1/2/4 Worker im Codespace neu messen, inklusive
  Host-Walltime, Worker-CPU, Speicher und optionaler Frame-Kosten.

**Entscheidung:** hierarchische Suche mit expliziten Operatorbudgets und
kleinem diversitätserhaltendem Beam/Elite-Archiv, vollständigen nativen
Rollouts als Referenz. In v1 kein neuer großer Suchbaum, kein MCTS, kein
neues neuronales World Model, keine native Speicher-/Pointerkopie. Ab einer
späteren Stufe gezielte kurze Rolling-Horizon-Varianten und native
Gegenfaktual-Rollouts, nur bei belegter Aussortierungsqualität verkürzen.
Eine gelernte Bewertungsfunktion erst mit ausreichend diverser
Rollout-Erfahrung einsetzen. Bestehende Regeln sind Startkandidaten und
Fallback, keine harte Suchraumgrenze. Warden bleibt bei der initialen
Ballon-Hauptwelle, nicht bei den Eröffnungshelden.

### Trennung der Bausteine

1. Privater Simulatoradapter: kanonischer Aktionsplan/Präfix, legaler
   Compiler, native Auswertung, Telemetrie, exakte Cache-Schlüssel
   (Engine/Runtime-/Setup-/Seed-/Aktions-/Capture-Version). Kein angeblicher
   Zustandssnapshot. Nicht unterschiedliche native Zustände anhand ähnlicher
   Beobachtung zusammenführen. `run_many` für statische Kandidaten nach
   Paritätsnachweis, Live für adaptive Fortsetzungen.
2. Strategische Portfoliokandidaten: Heldenziel/-reihenfolge und Funnel,
   Eintrittsrichtung und Gruppenaufteilung, Hauptwellen-/Reserveplan und
   Zauber-/Ability-Zeitfenster. Eröffnungsziele Rathaus, Luftabwehr,
   zusammenhängende Gefahrenzone, Weg/Funnel und allgemeiner Wert.
   Engine misst resultierende reale Zielwechsel, Flugwege, Gruppen,
   Überleben, zerstörte Ziele, Zeit und finale Sterne. Neue Ziele werden
   vorgeschlagen, nicht analytisch als native Mechanik nachgebaut.
3. Offline-Suchlehrer: unterschiedliche erfolgreiche Familien bewahren,
   mehrfache koordiniert veränderte Befehle testen; lokale Verbesserung und
   vollständige Auswertung. Aktuelle beste Replays bleiben Referenz.
4. Gegenfaktual-Analyse: tatsächlicher Präfix, mindestens eine unveränderte
   Referenz und zeitlich passende Alternativen. 5–20s-Horizont für
   Zustandsvergleich; komplettes Ergebnis bzw. gemeinsame Folgeregel für
   Entscheidungsgüte. Offene feste Suffixe und adaptive Suffixe getrennt
   melden. Controller-Memory aus tatsächlich ausgeführten Befehlen, nicht
   aus einem unveränderten Controller eines anderen Angriffs ableiten.
5. Privilegierte Labels -> öffentliche Beobachtungs-/Aktions-/Wert-Paare ->
   Schüler-Policy. Mehrere plausible versteckte Layoutvarianten pro
   öffentlich gleichem Zustand; Unsicherheit und unterschiedliche Labels
   erhalten. Warteaktionen separat gewichten. Später iterative Korrekturen
   auf Zuständen des Schülers. Keine privaten Features in der Schüler-Policy.
6. Windows: tatsächliche Video-/Bildprovider, Tracking, sichtbare
   Gebäude-/Helden-/Zauber-/Kartenmerkmale samt Unsicherheit, öffentliches
   Modell, Input-Adapter. Kein Zugriff auf interne native Zustände im echten
   Spiel. Bildschirmfehler und abweichende realweltliche Dynamik separat
   evaluieren. Layout-Editor als statische Wahrnehmungsbasis, nicht als
   bereits fertiger Live-Bildprovider.

## Erster kontrollierter Implementierungsschritt (nach Freigabe)

Separaten `training/phase_search.py` hinzufügen. Alte Replay-Suche als
Kontrollarm nicht verändern. Vier Original-Eltern aus `replay04/<base>/parents.json`
pro Base08/11/15 festschreiben (identische Engine-/Setup-/Army-/Aktionshashes,
identische Originalscores). Alte Auswahl bei Bedarf mit den historischen
Parametern erneut reproduzieren; nicht aus dem inzwischen weiteroptimierten
`replay05`-Archiv starten. Je Basis/Arm 144 neue vollständige native
Auswertungen, plus gleich behandelte Root-Replays/Verifikationen und
separat ausgewiesene Zusatzkosten.

| Phase | Anzahl pro Basis | Operatoren |
|---|---:|---|
| Eröffnung/Funnel | 48 | unabhängige Duke-/Queen-Orte, Fähigkeit/Erdbeben-Timing, alternative Erdbebenziele, koordinierte Eröffnung/Einstieg |
| Hauptarmee | 48 | räumliche Truppengruppen/Reserve, Warden bei erster Welle, Frost/Eile/weitere Zauber und Ability-Timing, koordinierte Änderungen |
| Abschluss | 48 | Restverteidigungen, Cleanup-Zuteilung, Timing und lokale Positionsoptimierung |

Je Phase zunächst 12 neue Versuche pro ursprünglicher Elternlinie;
rundenweise vordefinierte Operatorgruppen, nicht einen sequenziellen
Generator erschöpfen. Ein Teil der Kandidaten verändert mehrere Befehle;
Operatoren dürfen nicht still in eine andere Phase ausweichen. Wenn keine
Variante möglich, Defizit und Gründe melden, nicht Duplikate auffüllen.
Zeitpunkte über einen kanonischen Plan mit legalen Aktionsdauern absichern;
änderbare Zeitfenster und ggf. Befehlsreihenfolge; unveränderte Zeiten
beibehalten oder jede notwendige Requantisierung explizit dokumentieren.
Keine ungültigen Karten durch stilles Überspringen als gültig werten.

Pro Arm: gezogene/abgelehnte/duplizierte Vorschläge, native Auswertungen,
exakte unterschiedliche Befehlsfolgen, gültige Varianten, Familien/Roots,
Mutationstyp und Phase des frühesten geänderten Befehls, Ein-/Mehrfachmutationen,
Sterne/Schaden/Triple-Quote, best-so-far pro Budget und Walltime, Gewinn gegen
Eltern, Replays der besten Varianten einschließlich Abfrage der nativen
Quittungen. Report pro Basis und über die drei Basen. Primär: Anzahl Basen
mit Triple, bester Score pro Basis (Sterne vor Schaden). Sekundär: Qualität
pro Versuch und pro Rechenzeit, Vielfalt. Durchschnitt der adaptiven
Versuche ist nicht gleich der Erfolgswahrscheinlichkeit einer studentischen
Policy. Falls Zeitlimit eines Arms vor 144 Versuchen erreicht wird,
gleichen Zeit-/Kosten-Cutoff zusätzlich berichten. Kein Mehrbudget für
verdeckte Rollouts; Generator-/Cachezeit, Short- und Full-Rollouts sowie
Validierungen separat zählen.

Erfolgsgate: Phase- und Operatorquoten tatsächlich erreicht, keine
künstlichen Duplikate als Fortschritt, gültige reproduzierbare Resultate,
und bei gleichem Budget bessere Bestwerte/Triple-Familien auf möglichst
mehreren der drei Basen. Kein Anspruch auf statistische Generalisierung
bei n=3; bei Gleichstand Verbesserungen der Suchabdeckung allein sind
noch kein Nachweis stärkerer Angriffe. Erst danach die native
Rollout-Optimierung vertiefen, weitere Trainingsbasen Base04–16 nutzen,
unabhängige Validierung Base17–19 und final Base20/21 unangetastet halten.


## Umsetzung: Vier Arme und nächste Prioritäten

P0: kontrollierter Vergleich mit identischen vier Eltern pro Basis.
P1 (direkt danach, parallel zur Performanceentscheidung): strategisches
Portfolio mit dauerhaftem Explorations- und Exploitationsbudget. Neue
Eröffnungsziele, unabhängige Heldenpositionen, alternative Eintrittsrichtungen
und Gruppenaufteilungen müssen aus frischen Controller-Rollouts kommen und
nicht nur aus Nachkommen der vier Replay-Eltern. Ein diversitätsbewahrendes
Archiv soll unterschiedliche Konzepte behalten. Erst nach realen Ergebnissen
Explorationsanteil abstimmen; keine neuen Trainings-/Testbasen für diesen
Vergleich. P2: kausale Fehleranalyse und gezielte Engine-Telemetrie; P3:
vergleichendes Lernen und öffentliche Policy. Die neue Suche ist noch kein
strategischer Generator und kein trainiertes Modell.

| Arm | Auswahl | Operatoren |
|---|---|---|
| legacy | alte balanced/finish-Logik (2/3 finish) | unveränderte Generatoren |
| unbudgeted_single | gleichmäßig je ursprünglicher Linie | 1 Edit, Phase aus zufällig gezogener Aktion |
| phased_single | 48 pro Phase, 12 pro Linie/Phase | dieselben Einzeloperatoren |
| phased_coordinated | gleiche Quoten | alternierend 1 oder 2 Edits derselben Operatorgruppe/Phase |

Der Unterschied legacy -> unbudgeted_single umfasst auch Elternwahl und
neue Operatoren. unbudgeted_single -> phased_single testet die verpflichtende
Phasenverteilung; phased_single -> phased_coordinated das Angebot von
Mehrfachänderungen. Adaptive Eltern verändern sich dadurch bewusst; kein
isolierter Effekt einzelner Mutationen und kein statistischer Beweis mit
nur drei Basen. Alle Arme verwenden den kanonischen Aktionsplan, daher ist
legacy ein gemeinsamer, deduplizierter Kontrollarm, nicht bitgenaue
Wiederholung des historischen replay04. Historische Werte stehen oben.
Der Operatorplan rotiert Position, Timing, Ziel. Koordinierte Aktionen
ändern zwei Befehle gleicher Phase; keine freie Umsortierung oder neu
erzeugten Öffnungssequenzen in v1. Phasenzuordnung: vor der ersten
Hound-/Ballon-Aktion Eröffnung; letzte bis zu vier Ballongruppen und
Cleanup-Truppen Abschluss; übrige Befehle Hauptarmee. Warden gehört zur
Hauptarmee; Warden/erste Ballongruppe darf räumlich und zeitlich nicht
stärker auseinanderdriften als die tolerierte ursprüngliche Kopplung.
Die Legacy-Generatoren behalten für den Kontrollarm ihre alten Regeln.

Dedup: pro Basis/Arm ein Set von (Tick, Karte, wirksames Feld); ignorierte
Ability-Felder und Wait-Segmentierung werden normalisiert, identische
Schlusswartephase wird vom Evaluator erzeugt. Gleiche feste Setup-Daten
(inkl. Dokument und Karten) für alle Kandidaten; kein globaler Cache über
unterschiedliche Ausgangszustände. Originaleltern werden roh exakt geprüft,
dann normalisiert; bei abweichenden Sternen/Schaden bricht der Versuch ab.
Unterschiede der Endticks durch Warteabtastung werden dokumentiert.
Vorab identische eingereichte Befehle werden ohne native Auswertung
übersprungen. Erst während des Kampfes abgeschnittene Suffixe lassen sich
vorab nicht allgemein als äquivalent erkennen.

Alle Simulationen inkl. schlechter und ungültiger in trials.jsonl je Arm:
Eltern-/Root-ID, Setup-Hash (setup.json pro Basis), gesamte vorgeschlagene
Befehlsfolge, tatsächlich ausgeführte Aktionen, unverändertes Befehlspräfix,
geänderte Suffixe und Edit-Diff, Eltern-/Kindscore, Delta, native
Ablehnungen (auch die bisherigen Hero-Fehlalarme), Phase, Operator,
Simulationszeit und best-so-far. Ungültige Angriffe haben kein gültiges
Finalscore-Delta; ihr beobachteter Teilscore ist separat gespeichert.
Prefix ist reproduzierbar, kein serialisierter nativer Snapshot.
Nur im privilegierten Lehrer verwenden; keine privaten Setup-Features
direkt an Schüler weitergeben. Bei Budgetdefizit keine andere Phase
auffüllen. Summary enthält Vergleich bei gleichem Zeit-Cutoff pro Basis.
Nur erfolgreiche vollständige Replays bestimmen die Elite.

Benchmark zuerst: 12 repräsentative Originalangriffe aus replay04,
beide Pfade mit gleicher Workerzahl. LaloEnv prüft Originalresultat;
Batch kompiliert dieselben nativen Befehle ohne Live-Rollout und testet
sowohl bekannten Endtick als auch natürliches Zeitlimit. Erster Modus
ist lediglich Parität bei vorgegebenem Ende, zweiter die relevantere
Prüfung für die Suche. Sterne/Prozent/Tick getrennt ausweisen.
Batch hat keine äquivalente dynamische Kartenmaske und
keine LaloEnv-_nothing_left-Abbruchlogik. Selbst gleiche Scores ersetzen
diese Prüfungen nicht; deshalb bleibt LaloEnv vorerst Referenz.

```bash
.venv/bin/python training/replay_benchmark.py --run results/training/strength/replay04 \
  --workers 1 2 --repeat 2 --out results/training/strength/replay_benchmark01.json

.venv/bin/python training/phase_search.py --run results/training/strength/replay04 \
  --bases Base08 Base11 Base15 --seed 403 --per-phase 48 \
  --out results/training/strength/phase01
```

Vier Arme x drei Basen x 144 = 1.728 Varianten maximal, plus 24
Root-Replays (roh/kanonisch) und 12 Best-Verifikationen. Native Zeiten
erst im Codespace messbar. Optional Smoke-Test mit --per-phase 4 und
separatem Ausgabeverzeichnis; nicht als finalen Vergleich auswerten.

### Ergebnis phase01 und nächster Prüfschritt

Auf den drei Entwicklungsbasen erzeugte phase01 1.725 gültige Varianten
(429 statt 432 im koordinierten Arm), 11 Triple-Varianten auf Base08 aus
einer einzigen ursprünglichen Familie (Seed 401). Beste Ergebnisse:
Legacy 90/80/81, unbudgeted_single 94/86/82, phased_single 93/81/84,
phased_coordinated 100/84/86. Ein Einzel-Seed-Vergleich, kein Nachweis
einer höheren allgemeinen Triple-Rate. Erste Triple-Linie: 401 (78 %)
-> -8 (Overgrowth verschoben, 82 %) -> -40 (Earthquake und Queen
gemeinsam verschoben, 100 %). Die einzelnen Effekte und Wechselwirkungen
sind noch unbekannt. Batch-Benchmark mit zwei Workern: 12 bekannte
Befehlsfolgen in 9,49 s Live vs. 4,98 s Batch inklusive Kompilierung bei
natürlichem Zeitlimit (1,91x); bekannte Endticks 4,14 s (2,29x) sind
kein realistisches Budget für neue Kandidaten. Abweichende Endticks
bei natürlichen Limits, gleiche Sterne und Zerstörung in den sichtbaren
Vergleichen. Noch keine allgemeine Gleichheit dynamischer Masken.

Neue Diagnose-CLIs (nur private Trainingsbasen Base08/11/15):

```bash
.venv/bin/python training/phase_ablation.py \
  --run results/training/strength/phase01 \
  --base Base08 --arm phased_coordinated --seed -40 \
  --out results/training/strength/ablation01

.venv/bin/python training/candidate_benchmark.py \
  --run results/training/strength/replay04 \
  --exclude results/training/strength/phase01 \
  --workers 2 --per-group 2 \
  --out results/training/strength/candidate_benchmark01
```

Ablation rekonstruiert den vollständigen Stammbaum; für unabhängige
Positionsänderungen an unterschiedlichen Befehlen werden alle Subsets
simuliert (hier 8). Fixe übrige Befehle und Setup, bekannte Original-,
Zwischen- und Gesamtresultate inklusive finalem Tick werden geprüft.
Bei überlappenden Edits, abweichender Reihenfolge oder abgeschnittenen
Befehlen keine irreführende Attribution: Abbruch. Alle Paarkontraste
bei fixierten anderen Edits und auch negative Varianten speichern.
Diese Auswertung beschreibt den konkreten deterministischen Angriff,
nicht allgemeinen Nutzen einer Karte.

Der Kandidatenbenchmark erzeugt bis zu 36 frische Kandidaten pro Basis
(3 Phasen x 3 Operatoren x 2 Edit-Anzahlen x 2 Wiederholungen).
Effektive Sequenzen aus phase01 werden ausgeschlossen. Zusätzlich vier
Kontrollen pro Basis: unerlaubtes Feld, Fähigkeit vor Heldenplatzierung,
Kartenüberziehung, späte Fähigkeit (letztere nicht zwingend ungültig).
Batch erhält die vorgeschlagenen Befehle zum natürlichen Zeitlimit,
bevor das Live-Referenzergebnis bekannt ist. Compilerfehler, native
Statusfehler, abgeschnittene Suffixe und scheinbar erfolgreiche Ergebnisse
ungültiger Live-Kandidaten getrennt zählen. Der Batch-Status allein
belegt keine dynamische Befehlslegalität. Bei expliziten Statusfehlern
werden Einzelreplays zur Zuordnung wiederholt, deren Zeit enthält die
Zusatzkosten; Transportfehler sind keine Trainingslabels. Die bisherige
Live-Verifikation bleibt zwingend. Anschließend über den Batch-Einsatz
bei statischen Kandidaten entscheiden und P1-Exploration erweitern,
nicht einfach das bisherige lokale Suchbudget beliebig erhöhen.

### Ablation01 / Candidate Benchmark01: Entscheidung für P1

Alle acht Kombinationen reproduzierbar:

| Änderungen | Sterne/Schaden |
|---|---|
| keine | 2/78 |
| Overgrowth | 2/82 |
| Earthquake | 2/75 |
| Overgrowth + Earthquake | 2/85 |
| Queen | 2/96 |
| Queen + Overgrowth | 3/100 |
| Queen + Earthquake | 2/96 |
| alle drei | 3/100 |

Queen ist hier die entscheidende Einzeländerung; Overgrowth macht in
Kombination den Triple möglich. Earthquake allein schadet, verbessert
mit Queen+Overgrowth jedoch die Zeit um 249 Ticks (3,984 s).
Kein kausaler Nachweis für andere Basen. Batch: 108/108 frische gültige
Kandidaten mit Score-Gleichheit, 6/12 ungültige Kontrollen bereits
vom Compiler zurückgewiesen, 6/12 scheinbar erfolgreich im Batch
obwohl Live ungültig. Frische Batch-Kandidaten daher ausschließlich zur
Vorauswahl verwenden; statische Platzierungsmaske zusätzlich anwenden.
Keine alleinige Batch-Zulassung und kein Endtick als Rankingmerkmal.

### Strategisches Portfolio v1

```bash
.venv/bin/python training/strategic_search.py \
  --run results/training/strength/phase01 \
  --bases Base08 Base11 Base15 \
  --per-concept 8 --fresh-parents 4 \
  --batch-per-phase 4 --verify-per-group 2 \
  --workers 2 --seed 601 \
  --out results/training/strength/strategic01
```

Je Basis sechs Vorschlagsziele (Rathaus, Luftabwehr, Luftkehrer,
zusammenhängende Luftgefahrenzone, Funnel, Flugkorridor) mit acht
unterschiedlichen Geometrien. Queen-Position, Queen-Zielrichtung,
Duke-Position und Erdbeben voneinander lösen. Geometrie ist eine
Vorschlagsheuristik, keine simulierte native Zielwahl. Verschiedene
Einstiegsrichtungen, Burstgrößen, Zeitfenster und Reinvestitionsregeln;
konzentrierte Hauptwelle und tatsächliche erste Ballongruppen vor
Warden-Einsatz. Paarweise Kontrolle: gleiche Controllerparameter und
gleicher expliziter Einstieg, konventionelle gekoppelte Linie vs.
unabhängige Geometrie inklusive Queen-Ziel; nicht identisch mit
historischer search05. 96 volle adaptive Live-Angriffe je Basis.

Zweiter Teil: beste bisherige Variante je ursprünglichem phase01-Root
und bis zu vier neue unterschiedliche grobe Familien/Strategiekonzepte
(darunter nach Möglichkeit mindestens zwei unabhängige Konzepte).
Fester erster Pass mit je vier Position-/Timing-/Ziel-Änderungen pro
Phase und Familie; bis zu 96 Batch-Kandidaten pro Basis, max. 48 davon
voll live verifiziert. Originaleltern bleiben erhalten. Deduplizierung
statischer Befehlsfolgen vor Batch-Auswertung, dynamische Controller-
Rollouts erst nach Ausführung auf tatsächliche Doppelungen auswertbar.
Batch-Vorauswahl nur nach Sternen/Schaden, niemals allein als gültig
zählen; bei übereinstimmenden gültigen Live-Ergebnissen in Archiv
aufnehmen. Bei Score-Abweichung Abbruch mit Diagnoseprotokoll.
Unterschiedliche erfolgreiche grobe Familien nochmals als Replay
verifizieren. Grobe Familien (5-Feld-Sektoren) sind keine garantierten
unabhängigen Strategien. Kein neuronales Training und keine
Test-/Validierungsbasen. Neue geometrische Konzepte sind zunächst
explorativ und sollen durch native Resultate verbessert werden;
vollständige Flugweg-/Targetwechsel-Telemetrie bleibt ein eigener
anschließender Entwicklungsschritt.

### strategic01: Ergebnis und gemessene Routensuche

288 vollständige Explorationsangriffe (144 gekoppelt, 144
unabhängig). Paarweise Sterne-vor-Prozent: 86 gekoppelte Siege,
55 unabhängige Siege, 3 gleich. Mittlere Zerstörung 64,29 % vs.
62,40 %. Kein Triple aus der Exploration. Beste gekoppelte Resultate
76/83/83, unabhängige 76/80/65. Dennoch 6 erneut bestätigte Triple-
Varianten auf Base08 im Refinement, 3 grobe Familien (keine drei
unabhängigen Ursprungsstrategien nachgewiesen). Base11 bleibt 86 %,
Base15 verbessert sich von 86 auf 88 %. Alle 144 ausgewählten
Batch-Kandidaten live gültig und Score-paritätisch; kein allgemeiner
Beweis dynamischer Legalität. Die rein geometrische Exploration war
kein Gewinn an Angriffsstärke. Keine weitere breite Suchbudgeterhöhung
ohne bessere Vorschlagsinformation.

```bash
.venv/bin/python training/route_refine.py \
  --run results/training/strength/strategic01 \
  --bases Base11 Base15 \
  --parents 3 --per-category 6 --verify 2 --workers 2 \
  --out results/training/strength/route01
```

Routentelemetrie aus unveränderten, exakt replay-geprüften Eltern:
native Actor-IDs, Positionen, HP, Ziel-ID an allen Befehlsgrenzen und
ca. alle 0,5–1,0 s darüber hinaus; Zusammenhangskomponenten von Ballons
(Radius 4), beobachtete Zielwechsel, Splits/Merges gemeinsamer IDs,
Deckung Warden (geometrische Radius-9-Näherung), positive HP-Abnahmen
unter weiter sichtbaren Ballons sowie separat verschwundene IDs
(nicht als sicher getötet ausgeben). Tatsächlich zerstörte Gebäude
über beobachtete Zustandswechsel; keine Zuordnung von Trefferursachen
ohne native Belege. Komprimierte Frames und Telemetrie pro Elternangriff.

Erste Verwendung dieser Daten: Vorschläge für Frost/Eile/Overgrowth,
Warden-Fähigkeitszeitpunkt über benachbarte Zauberslots (explizites
Tauschen zweier Befehle), Reserve/Cleanup, Queen/Duke/Earthquake sowie
koordinierte Paaränderungen über Phasengrenzen. Orientierung und
statische Luft-DPS als Vorschlagsgewicht, nicht native Schadensprognose.
Einblick in die Zukunft des unveränderten Elternreplays ist nur für
den privaten Lehrer zulässig; keine Behauptung, dass dieselbe Zukunft
nach Änderung eintritt. Beide Arme prüfen gleich viele unterschiedliche
Vorschläge je Elternteil/Kategorie (kleinste verfügbare Zahl), gleiche
lokale Positionsgrenze ±6, gleiche Warden-Tauschslots; keine künstliche
Auffüllung. Control variiert lokale Positionen ohne Flugwegdaten,
guided nutzt native Elternbeobachtungen. Batch für Vorauswahl,
ausschließlich live gültige und Score-paritätische Varianten im
Archiv. Verifikation der besten bis zu zwei pro Kategorie/Eltern/Arm;
tatsächliche Quoten, Verbesserungen, beste Sterne/Schaden dokumentiert.
Kein Training und keine Validierungs-/Testbasen.

Arme dürfen denselben effektiven Kandidaten enthalten (beide erhalten
dieselbe Bewertung); bei identischem Setup wird er jedoch nur einmal
pro Batch bzw. Live-Verifikation simuliert. Wiederverwendung ist an
den betreffenden Zeilen explizit dokumentiert. Die Batch-Mittelwerte
sind unverifizierte Screening-Ergebnisse, keine bestätigten Treffer.

### route02: Resultat und iterative Elite-Suche

Base11: guided/control je 84 Kandidaten, je 30 live geprüft.
Mittelwerte der verifizierten Top-Kandidaten 78,70/80,10 %, beide
besten 86 % (2 Sterne). Base15: je 90 Kandidaten, je 30 live
geprüft, 82,27/83,60 %; guided 93 %, control 89 %, Ausgang 88 %.
Insgesamt 348 Arm-Kandidaten, 313 unterschiedliche Batch-Kandidaten,
108 unterschiedliche Live-Verifikationen, keine Triples. Batch- und
Live-Zeit zusammen ca. 233 s. Beide Arme 5 Verbesserungen gegenüber
dem jeweiligen Elternangriff. Kein nachgewiesener allgemeiner Vorteil
der Flugwegheuristik; der 93-%-Angriff ist ein tatsächlicher neuer Elite.

Nächster Schritt: nicht noch einmal einen großen unabhängigen
Variantenlauf, sondern ein iterativer Beam über bestätigte vollständige
Angriffe. Eltern: bestätigte route02-Eltern und Live-Kandidaten; bester
noch nicht expandierter Kandidat zuerst, zweiter möglichst aus anderer
grober Eröffnungs-/Einstiegsfamilie. Keine schlechtere Variante ersetzt
den bisherigen Bestwert. Neu bestätigte Varianten sind mögliche Eltern
der nächsten Runde, einschließlich Plateaus. Stopp bei Triple oder
Rundenbudget. Gemeinsames Verzeichnis und Setup-Prüfung; historische
phase/replay/strategic/route-Befehlsfolgen aus gleichem Setup dedupliziert.

Fünf Vorschlagsquellen je Parent: vereinen kompatibler, bereits
bestätigter nicht schlechterer gleichzeitiger Slot-Edits (keine
Konflikte, gleiche Zeitstruktur und Kartenfolge); Restgebäude;
Retiming an benachbarten Wartezeiten; koordinierte Verschiebung/
Aufteilung der ersten Ballonwelle mit Warden-Guard; lokale Vorschläge
mit und ohne native Flugwegdaten. Gleichmäßiger Wechsel der verfügbaren
Quellen, freie Anteile auf verbleibende Quellen umgelegt; feste
Gesamtobergrenze je Parent. Screening durch vollständige native Batch-
Simulation, danach bis zu acht Live-Prüfungen (globale Top-Kandidaten
plus unterschiedliche Operatoren). Neue Elite nur bei Live-Gültigkeit
und übereinstimmenden Sternen/Schaden. Speichert alle Kandidaten,
reproduzierbare Präfixe, Parent-ID, Änderungen, bestätigte bzw.
nicht bestätigte Resultate und Eltern-Telemetrie. Heuristische
Exploitation, kein fairer Wirksamkeitsvergleich der Operatoren und
keine Aussage über die Leistung auf unbekannten Basen.

```bash
.venv/bin/python training/elite_refine.py \
  --run results/training/strength/route02 \
  --bases Base15 Base11 --rounds 3 --width 2 \
  --per-category 6 --verify 8 --workers 2 \
  --out results/training/strength/elite01
```

### elite01: Batch/Live-Paritätsfehler und sicherer Rückfall

Erster Lauf brach bei einem gültigen Live-Kandidaten mit abweichenden
Sternen/Prozent gegenüber dem Batch ab. Die konkrete Ursache ist ohne
die gespeicherte Kandidatenzeile bzw. die native Wiederholung offen.
Mögliche Unterschiede sind u. a. das durch LaloEnv vorgegebene
Angriffsende und ein nicht vollständig ausgeführter Befehls-Suffix;
keine dieser Ursachen wird allein aus der Fehlermeldung abgeleitet.

Elite-Suche: Beim ersten Score-Paritätsfehler wird die originale
Kandidatenzeile sofort persistiert; vollständiger Live-Replay erneut
ausgeführt. Bei abweichendem Wiederholungsergebnis weiterhin Abbruch.
Bei identischem Replay: Native Einzelproben mit tatsächlich
ausgeführten Befehlen bei natürlichem und Live-Endtick (nur Diagnose).
Batch-Vorauswahl danach für den gesamten übrigen Run deaktiviert,
betroffene Runde vollständig live ausgewertet (auch zuvor nicht
ausgewählte bzw. im Batch abgelehnte Kandidaten). Bereits geprüfte
Live-Kandidaten nicht erneut simulieren. Alle folgenden Runden/Basen
ausschließlich live, parallel nach vorhandener Worker-Zahl.
Archivwertung ausschließlich nach gültigem Live-Ergebnis;
Batch-Abweichung wird explizit gespeichert und nie als Parität
umetikettiert. Ausgabe unterscheidet batch/fallback_live/live_only und
zählt tatsächliche Verifikationen und Score-Abweichungen.
Vorschlagsbudget unverändert; Live-Rechenaufwand kann steigen.
Option `--live-only` für einen von Anfang an reinen Live-Lauf.

### elite02: Resultat, Endkriterium und Makroplanung

Alle 360 geprüften Live-Kandidaten gültig. Base15 von 93 auf 94 %,
Base11 von 86 auf 88 %, weiterhin keine Triples. 7 Verbesserungen
gegenüber jeweiligen Eltern (nicht 7 neue globale Bestwerte).
329 s gemeldete Batch-/Live-Zeit (ohne restlichen Overhead).
Lokale Optimierung ist damit kein sinnvoller alleiniger nächster
Entwicklungsschritt.

Konkrete Batch-Paritätsabweichung: 50 von 50 Befehlen ausgeführt;
Batch 2/94/Tick 11250, Live 2/93/Tick 7852, exakt reproduzierbar.
Native Probe mit denselben Befehlen bei Tick 7852 ebenfalls 2/93.
LaloEnv meldet done, native Battle.finished ist false: die eigene
`_nothing_left`-Heuristik beendet die Bewertung zu früh. Das sagt
noch nicht, welcher verzögerte native Effekt den Prozentpunkt bewirkt
hat, und auch nicht, welche Endregel im realen Spiel gilt.

Ein opt-in `env.full_horizon=True` deaktiviert ausschließlich diese
Heuristik für das neue private Experiment; natives Kampfende und
Zeitlimit bleiben maßgeblich. Öffentliche Planung, bestehende
Trainingsergebnisse und Standard-Evaluator unverändert. Ausgewählte
historische Referenzen werden unter der neuen Definition erneut
bewertet; geplante Native-Batch-Probe dokumentiert Parität separat.
Kein alter Score wird nachträglich überschrieben. Nur die Differenz
zum neu evaluierten Referenzwert ist ein Gewinn durch Planung.

Makrosuche: bis zu vier verschiedene erfolgreiche Helden-Präfixe
aus elite02 (bester zuerst, dann verschiedene grobe Helden-Positionen).
Native Wiederholung des jeweils unveränderten Präfixes bis zum
ersten Hound. Aus dem tatsächlichen Restzustand vier Einstiegsoptionen:
historischer Einstieg, Gegenrichtung, zwei räumlich getrennte
günstige Routenvorschläge. Drei zusammenhängende Profile (dichte
Hauptwelle, gestaffelte Reserve, breitere Druckwelle); genaue
Positionen und Zeitpunkte der Unterstützung entscheidet der private
reaktive Controller anhand des während der Simulation beobachteten
Zustands. Warden in der initialen Ballonwelle, nie in der Eröffnung.
Außerdem komplette Hauptarmee-Suffixe anderer bestätigter Eltern
mit erhaltenen relativen Timings und Inventar-/Warden-Prüfung
kombinieren (bis zu drei Startzeitverschiebungen). Native Live-
Simulation jedes Kandidaten, keine heuristische Ergebnisprognose
oder Batch-Vorauswahl. Dynamische Duplikate erst nach Ausführung
erkennbar. Alle neuen Kandidaten einschließlich schlechter speichern,
die besten acht unterschiedlichen sowie alle unterschiedlichen
Triples erneut kanonisch abspielen, nur bestätigte in Elite-Archiv.
Ergebnisse ausschließlich privileged/training; keine reservierten
Basen und keine neuen Modellgewichte.

```bash
.venv/bin/python training/macro_search.py \
  --run results/training/strength/elite02 \
  --bases Base15 Base11 --prefixes 4 --entries 4 \
  --verify 8 --workers 2 \
  --out results/training/strength/macro01
```

### macro01: Ergebnis und gezielte Block-Gegenprobe

157/157 gültige Angriffe, 96 adaptive Hauptarmeen und 61 komplette
Suffix-Transfers. Kein Triple. Base15: adaptive 68,67 % im Mittel,
bestenfalls 85 % (2 Sterne); Transfers 78,00 %, bester 94 %, alte
Referenz bleibt 94 %. Base11: adaptive 58,44 %, bester 69 % (2 Sterne);
Transfers 70,76 %, bester 89 % (vorher 88 %). Alle acht neu
bewerteten Referenzen stimmen in Sternen/Schaden mit dem Batch überein
(nicht im Endtick). Das reaktive Neuplanen ist für diese Profile
deutlich schwächer; keine weiteren blind variierten Profile.

Nächster Versuch verbindet Fehleranalyse mit direkt verwendbaren
Hybridangriffen: je Basis bester Referenz-Elternangriff und stärkste
adaptive Variante mit identischem zeitlichem Helden-Präfix und möglichst
identischem tatsächlichem Hound-Einstieg. Prüfe den nativen Zustand
vor der ersten Hound-Aktion per Fingerprint; bei abweichendem Zustand
abbrechen. Einstieg-Abstand wird explizit dokumentiert. Sample
Zerstörung, lebende Ballons, kumulative ausgespielte Squads,
Warden/HP/Abdeckung, Zauber, Restverteidigungen bei relativ gleichen
Zeiten. Native Frames gespeichert.

Fünf festgelegte Zeitfenster (0–12, 12–26, 26–45, 45–72,
ab 72 s nach Hound). Je Fenster gemeinsames Karten-Vorkommen
(Ordinalzahl pro Kartentyp) zwischen Referenz und adaptivem Angriff
kombinieren: nur Positionen, nur Reihenfolge innerhalb vorhandener
Befehlsslots, oder beides. Originales Karteninventar, vorhandene
Zeitslots und sämtliche Aktionen außerhalb des Fensters bleiben gleich.
Keine zusätzlichen Einsatzzeiten, keine beliebige Neuverteilung von
Truppenzahlen; diese bleiben ausdrücklich weitere Entwicklungsachsen.
Warden-Guard und statische Masken, vollständiger Live-Replay.
Transfer in beide Richtungen: Reparatur der schwachen Fortsetzung
und mögliche Verbesserung der starken Referenz. Score-Delta zum
jeweiligen Empfänger, nur tatsächlich verschiedene Befehlsfolgen aus
diesem Experiment und macro01. Bestenwert von macro01 bleibt erhalten.
Keine kausale Zuweisung eines konkreten Gebäudeschadens nur aus
Telemetrie; gemessene Transferwirkung gilt für diese Paarung, nicht
für alle Basen. Maximal 30 Kandidaten je Paar plus Eltern-/Elite-Replays.

```bash
.venv/bin/python training/block_probe.py \
  --run results/training/strength/macro01 \
  --bases Base15 Base11 --pairs 1 --verify 6 --workers 2 \
  --out results/training/strength/block01
```

### block01: frühe Hauptwelle als konkreter Engpass

33 gültige Blockvarianten, keine neuen globalen Bestwerte (94/89 %).
Native Präfixzustände und tatsächliche Einstiege identisch. Base15
(94 vs. 65 %): nach 6 s 6 vs. 2 eingesetzte Squad-Karten, nach 12 s
8 vs. 2 (31 vs. 3 lebende Ballons), nach 26 s 15 vs. 8 Karten.
Blockreparatur 0–12 s +7, 12–26 s bis +11 Prozentpunkte, Rücktransfer
in den starken Angriff durchschnittlich -25 bzw. -13,33. Base11
(88 vs. 64 %): nach 12 s 13 vs. 10 Karten und 53 vs. 40 Ballons;
nach 20 s Warden-Abdeckung 40,7 vs. 12,5 %, nach 26 s 43,6 vs. 11,4 %.
Reparatur 0–12 s bis +9, Rücktransfer durchschnittlich -20. Diese
Befunde isolieren empfindliche frühe Blöcke, nicht eine eindeutige
einzelne Ursache (Truppenzahl, Platzierung und Reihenfolge interagieren).

Konkreter Controller-Test, keine neue allgemeine Mutationssuche:
2×2-Faktorial mit bisherigem Profil als exakt reproduzierter Kontrolle,
Mindestnachschub (opt-in), Kohäsion (opt-in) und beides. Zielkurve
6 Squad-Karten nach 6 s, 12 nach 12 s, 16 nach 24 s, soweit
verfügbar; Schutz/Poison/Unterstützung behalten Priorität, also
kein garantierter harter Countdown. Verkürzte Nachschubintervalle
bei Rückstand, begrenzte initiale Blockersperre. Kohäsion:
initiale laterale Verschiebung auf ±3 begrenzen und Reserve an
tatsächlich Warden-nahe Ballongruppe anschließen (bzw. Warden,
wenn keine gedeckte Gruppe). Keine Engine-Bewegung überschreiben,
kein garantierter Aura-Radius. Öffentlicher Standard unverändert.

Bis zu vier identische Makro-Kontexte je Basis, gleiche vorherige
Eröffnungsbefehle und ursprünglicher Einstiegsparameter für alle
Arme. Control muss alte Befehle und Score exakt reproduzieren.
Jeder gültige Angriff komplett live und erneut kanonisch geprüft.
Bericht gepaarte Siege/Niederlagen/Delta, Squad-Karten nach 6/12 s,
Ballons und Warden-Abdeckung nach 20/26 s; alte Elite bleibt erhalten.
Keine Testbasen. Kein Beweis über Generalisierung, keine gemeinsame
Vermischung mit alten Early-Stop-Scores.

```bash
.venv/bin/python training/wave_experiment.py \
  --run results/training/strength/macro01 \
  --bases Base15 Base11 --pairs 4 --workers 2 \
  --out results/training/strength/wave01
```

### wave01: geringe und nicht unabhängige Verbesserungen

32/32 gültig; keine Triples, beste Referenzen weiterhin 94/89 %.
Control je 64,50 % im Mittel. Mass Base15 +0,75, Base11 +2,50
Prozentpunkte; Cohesion -0,75/-0,25; Both +3,75/+1,75 (5 Siege,
3 Niederlagen nach Sternen/Schaden). Mehrere Kontexte haben gleiche
oder fast gleiche Resultate; acht Kontexte sind kein Beleg für acht
unabhängige taktische Situationen. Ausschließlich für diesen Test
berechnete Mittelwerte. Base11 Coverage nach 20 s steigt mit Cohesion
von 34,4 % auf 60,2 %, trotzdem 3 Niederlagen. Keine globale Aktivierung
der beiden Optionen. Warden-Abdeckung allein kein Optimierungsziel.

Die echten Nutzeraufzeichnungen in data/attacks/anton_video_attack.json
und base03.json verwenden schnelle erste Bündel von fünf/sieben
Squad-Karten, danach weitere gebündelte Nachschubwellen. Die
Repository-Aufzeichnungen sind vom Nutzer gemessene reale Triples;
sie sind keine verifizierten Engine-Triples. Daher als Vorlagen
getrennt von bis zu drei bestätigten Base08-Triples (strategic01).
Keine Base01/Base03- oder reservierte Testbasis geladen.

Template-Transfer: beste bestätigte Ziel-Eröffnung aus macro01
beibehalten; gesamte Hound-/Hauptarmeesequenz jedes Donors mit
relativen Zeitabständen in acht Orientierungen abbilden. Zusätzlich
lokal am bisherigen Hound-Einstieg ausrichten, wenn die Verschiebung
höchstens 8 Felder beträgt. Auf erlaubte Absetzpositionen projizieren,
Abweichung messen, Warden-Guard. Nur bereits in Ziel-Eröffnung
verwendete, kollidierende Zauber/Fähigkeiten dürfen entfallen;
andere Inventarkonflikte ablehnen; jede Auslassung und maximale
Zeitquantisierung explizit dokumentieren. Kein Ersatz fehlender
Befehle, keine neu erfundenen Aktionen. Menschliche Zeiten zunächst
wie bestehende Aktionsumgebung auf erreichbare Slots quantisiert.
Jede einzigartige Befehlsfolge vollständig live mit Full-Horizon-
Evaluator testen. Schlechtere und ungültige Fälle speichern, Top-
Kandidaten und alle einzigartigen Triples erneut prüfen. Bekannte
Full-Horizon-Kandidaten aus macro01, block01 und wave01 ausschließen.
Ergebnisse nach Donor und Herkunft gruppieren. Das ist eine
Übertragbarkeitsprobe bewährter Angriffsmuster auf Trainingsbasen,
keine Aussage über zukünftige bildbasierte Leistung.

```bash
.venv/bin/python training/template_transfer.py \
  --run results/training/strength/macro01 \
  --teachers results/training/strength/strategic01 \
  --exclude results/training/strength/block01 results/training/strength/wave01 \
  --bases Base15 Base11 --prefixes 1 --donors 3 --verify 6 --workers 2 \
  --out results/training/strength/transfer01
```

### transfer01 und Wechsel zur breiten Trainingsabdeckung

Base15: 42 vorgeschlagen, 33 gültig, bester Transfer 84 % (2 Sterne).
Base11: 47 vorgeschlagen, 39 gültig, bester Transfer 73 % (2 Sterne).
17 ungültige menschliche Transfers; 53/53 Simulator-Transfers gültig.
Kein Triple und kein neuer Bestwert (Referenzen 94/89 %). Die 71
Precheck-Ablehnungen sind separat, keine zusätzlichen Simulationen.
Die bisherigen lokalen und Makro-Mutationen sind auf diesen beiden Basen
stagnierend. Keine weitere automatische Verfeinerung dieser zwei Basen.

Vor einer neuen breiten Suche: gespeicherte, nachgespielte Ergebnisse der
13 Trainingsbasen Base04–16 inventarisieren. Nur abgeschlossene private
Trainingsläufe derselben Engine-Revision; keine reservierten Basen. Ein
`best.json` mit passendem gespeicherten `best_replay.json` ist ein
historischer Replay-Nachweis, keine neue Verifikation. Gleiche aufgezeichnete
Befehlssequenzen je Basis werden zusammengefasst, auch über Läufe hinweg;
das misst weder unabhängige Konzepte noch unterschiedliche Zufallszustände.
Full-Horizon-Bestwerte getrennt ausweisen. Verifizierte Dateien der
Quellläufe zählen, nicht erneut exportierte Teacher-Corpora. Ohne aktuelle
Manifeste keinen Suchvorschlag ausgeben. Empfehlung: zuerst unerschlossene,
dann nahe am Triple liegende Trainingsbasen (vorerst ohne Base11/15).

```bash
.venv/bin/python training/coverage_audit.py \
  --engine "$(git -C ../clash-battle-engine rev-parse HEAD)" \
  --out results/training/strength/coverage01.json
```

Die Bestandsaufnahme entscheidet, welche maximal vier Basen im nächsten
budgetierten `attack_search.py`-Durchlauf Kandidaten liefern sollen. Sie
belegt noch keine Generalisierung und kostet keine Engine-Simulationen.

### coverage01: breit statt tiefer auf den zwei Problem-Basen

6/13 Entwicklungsbasen mit gespeicherten Triple-Replays: Base04 (3),
Base05 (4), Base07 (77), Base08 (2), Base10 (28), Base12 (3).
117 unterschiedliche aufgezeichnete Sequenzen, davon 105 allein auf
Base07/10; keine 117 unabhängigen Strategien. Base06/09/13/14/16 ohne
abgeschlossenen passenden Lauf. Base11/15 jeweils 14 Läufe ohne Triple.
Drei Audit-Warnungen bleiben zu prüfen. Keine Aussagen zu Testbasen.

Nächster Lauf: vier bisher unerschlossene Basen mit bestehender
Mehrphasen-Suche, drei diverse Eröffnungsfamilien, alle verfügbaren
Einstiegssektoren für diese Familien, vier diverse Formationseliten und
24 adaptive Mutanten. Maximal 168 Vollsimulationen pro Basis (vor
Parameter-Deduplizierung), zusätzliche Best- und Triple-Replays.
`--full-horizon` deaktiviert das vorzeitige heuristische Ende auch bei
Kandidatengenerierung und Nachspielen. Der Modus steht im Manifest;
Replay-Suche übernimmt ihn vom Quelllauf. Alte Läufe bleiben als
Early-Stop markiert; deren Erweiterung nicht mit neuem Modus mischen.
Zusätzlich gültige Kandidaten getrennt ausweisen und nur gültige
Kandidaten als Eltern zulassen. Der Controller selbst bleibt unverändert.
Base16 folgt danach; keine reservierten Basen.

```bash
.venv/bin/python training/attack_search.py \
  --bases Base06 Base09 Base13 Base14 \
  --batch 12 --entry-elites 3 --formation-elites 4 --refine 24 \
  --seed 1701 --full-horizon \
  --out results/training/strength/broad01
```

### broad01: breite Suche erzeugt keine neuen Triples

663/663 gültige Angriffe, 604 unterschiedliche aufgezeichnete
Befehlsfolgen (je Basis dedupliziert), 0 Triples. Base06 2/86,
Base09 2/73, Base13 2/83, Base14 2/78 (Sterne zuerst; auf Base09/14
gab es höhere Zerstörung mit weniger Sternen). 346/663 zwei oder mehr
Sterne. Formation 79/96 gegenüber Baseline 34/96 zwei oder mehr Sterne,
aber die Formationskandidaten stammen bereits aus selektierten Eliten;
kein isolierter kausaler Formationsvergleich. Die Trainingsabdeckung ist
jetzt 12/13; nur sechs Basen haben bestätigte Triples. Noch keine neuen
positiven Beispiele. Weitere blinde Budgeterhöhung nicht begründet.

### opening_timing: direkter Engine-Test der Riesenpfeil-Zeitpunkte

Hypothese, nicht nachgewiesene Fehlerursache: Der geschätzte Facing-Trigger
mit Timeout begrenzt die Helden-Eröffnung. Nutze je Stil den besten gültigen
broad01-Elternangriff auf Base06/13. Für alle verfügbaren Eröffnungslinien
pro Elternangriff die bestehende Regel und fünf geplante Fähigkeitstermine
(0,25/0,75/1,5/2,5/4 s nach Queen-Absetzen) im nativen Kurzlauf erproben.
Zeitpunkte sind Mindest-Delays, quantisiert auf erlaubte Aktionsslots;
anderenfalls identische Controllerparameter. Keine Änderung der normalen
Regel ohne explizites `queen_fire_delay`. Hauptarmee bei geplantem Pfeil
nicht vorher beginnen; Queen kann vor dem Termin sterben. Identische
aufgezeichnete Präfixe je Linie überspringen, keine Ablaufrekonstruktion.

Bis zu vier ergebnisorientiert gewählte, unterschiedliche Linien je Stil
anhand Luftbedrohung, Rathaus-HP und Heldenzustand. Für jeden ausgewählten
Pfeil Präfix und gleichlinigen heuristischen Kontroll-Präfix mit drei
identischen Fortsetzungsoptionen (vorheriger Einstieg, adaptive Route,
alternative Routenkosten) als volle Angriffe vergleichen. Jede vollständige
Ausführung muss exakt mit dem zuvor gemessenen Präfix/Öffnungszustand
übereinstimmen. Maximal 288 kurze Probes und 50 Vollsimulationen je Basis
plus Verifikationen. Die Paarung misst Wirkung der ausgewählten Termine
auf ausgewählten Linien (kein unverzerrter Gesamteffekt); die Probe gibt
dem geplanten Arm zusätzlichen Suchaufwand. Alle Probes und Paarergebnisse
inkl. schlechterer speichern; historische Referenz nachspielen und erhalten.
Keine reservierten Basen, kein Eingriff in Warden-Ballon-Kopplung.

```bash
.venv/bin/python training/attack_search.py \
  --opening-from results/training/strength/broad01 \
  --bases Base06 Base13 --opening-timing --opening-keep 4 \
  --seed 1801 --full-horizon \
  --out results/training/strength/arrow01
```

### arrow01: kein Durchbruch, nächste Entscheidung aus gespeicherten Zuständen

576 gültige Kurzprobes, 100 gültige Vollangriffe inkl. 4 Referenzen,
48 ausgewählte Paare. Base06 geplant gegenüber Kontrolle +1,75 pp,
16/7/1 Siege/Niederlagen/Gleichstände nach Sternen zuerst; Base13 -0,83
pp, 9/14/1. Insgesamt +0,46 pp, 25/21/2, aber 32 statt 38 Angriffe
mit >=2 Sternen im geplanten Arm. Bestwerte weiter 86/83 %, keine
Triples. Unveränderte Regel bleibt Standard; geplante Zeitpunkte
bleiben optional. Keine Behauptung über kausale Effekte auf alle Basen.

Keine weitere pauschale Parameter- oder Einzelzaubersuche. Die bereits
vorhandenen ~5-s-Frames aus broad01/arrow01 erlauben eine schnelle
Fehlerlokalisierung ohne neue Simulationen. `failure_windows.py` zählt
je Basis einmal pro aufgezeichneter Befehlsfolge; getrennte Statistik
für alle und die besten 12 Fehlversuche je Basis (Sterne zuerst). Nur
passende abgeschlossene private Full-Horizon-Läufe. Der erste beobachtete
Null-Ballon-Zustand nach dem letzten positiven Sample und der letzten
Squad-Karte ist ein retrospektiver Hinweis, keine exakte Todeszeit.
Auch überlebende Luftbedrohungen, übrige Karten und Warden-Verlust
werden erfasst. Abweichende Sterne/Zerstörung bei identischen Befehlen
sind ein Fehler; abweichende terminale Ticks werden separat gezählt.

Entscheidungsgate: eine Mehrheit der Elite-Fehler ohne verbleibende
Verteidigung -> Cleanup-Intervention; mit verloren gegangenen Ballons
und Restverteidigung -> gezielte Hauptarmee-Gegenprobe ab dem gemessenen
Verlustfenster; mit lebenden Ballons am Zeitlimit -> Ablauf-/Timing-Probe.
Bei keiner Mehrheit keine automatische Verfahrenswahl. Restverteidigungen
können auch reine Bodenabwehr sein; keine kausale Schlussfolgerung.
Details pro Kandidat enthalten Seed und Quelllauf für die nächste
konkrete Replay-Intervention. Keine reservierten Basen.

```bash
.venv/bin/python training/failure_windows.py \
  --runs results/training/strength/broad01 results/training/strength/arrow01 \
  --engine "$(git -C ../clash-battle-engine rev-parse HEAD)" \
  --top 12 --out results/training/strength/failure_windows01.json
```

### failure_windows01 -> adaptive protection, matched-parent intervention

699 unterschiedliche aufgezeichnete Befehlsfolgen (202/148/196/153).
Alle 48 Elite-Fehler: Ballons weg, Verteidigungen übrig; 41/48 Warden
spätestens am beobachteten Ballonverlust nicht mehr lebend; 25/48 niedrige
beobachtete Warden-Abdeckung. Mediane: Warden-Verlustsample Tick 3995
(~63,9 s), Ballon-Verlustsample Tick 5286 (~84,6 s), dort 70 % und 17
Restverteidigungen. Nur 7/48 erreichten Zeitlimit. Unterschied der Mediane
ist nicht der Median individueller Abstände. Beobachtungen keine Ursache.

Intervention `survival_branch.py`: drei unterschiedliche möglichst starke
Eltern je Basis aus der gespeicherten Elite-Liste, bei denen Warden-Verlust
vor/bei Ballon-Verlust beobachtet wurde. Eltern unverändert nativ nachspielen
und Score, Tick und Befehle vergleichen. Sechs Arme: geplantes Tome allein,
bis zu zwei geplante Freezes allein, zusammen; je HP-Schwelle 85/60 %.
Nur nach Warden-Absetzen und vor dem beobachteten Verlust ursprünglich
geplante Karten zurückhalten. Sie werden frühestens ab ihrem ursprünglichen
Slot verfügbar, nicht zusätzlich erzeugt. Befehlspräfix vor erster
Entnahme exakt erhalten; alle übrigen Befehle/Positionen/Reihenfolge
erhalten, höchstens 16 Tick absolute Drift wegen Aktionsgitter. Bei Drift-
oder legalitätsbedingtem Scheitern Kandidat ungültig statt Überspringen.
Tome nur bei vorhandenen Ballons im geschätzten Warden-Radius und gegen
beobachtete Gefahren; Freeze aus aktueller lebender Verteidigung, Winkel,
Reichweite und Warden/nahen Ballons geometrisch gewichten. Keine Vorhersage
nativer Schadenszuordnung oder exakter Schutzdauer. Originaler Warden-
und Ballon-Deployment unverändert. Alle Varianten samt tatsächlichen
Ereignissen, Restressourcen, Score, groben Überlebenszeitpunkten speichern;
Besten und alle einzigartigen Triples erneut vollständig nachspielen.
Adaptiv erzeugte Befehle sind vor der Simulation nicht bekannt; ausgeführte
Duplikate werden markiert, nicht als unabhängige Strategien interpretiert.
Ausschließlich Full-Horizon-Trainingsbasen, öffentlicher Controller unverändert.

```bash
.venv/bin/python training/survival_branch.py \
  --audit results/training/strength/failure_windows01.json \
  --bases Base06 Base09 Base13 Base14 --parents 3 \
  --out results/training/strength/survival01
```

## Continuous learning V1

The supported entry point is now `training/continuous.py`. It orchestrates
existing generators and the re-usable LaloNet rather than adding another
tactical controller. Native full-horizon live evaluation is the authority;
the earlier ReplayPool endpoint discrepancy rules out using batch scores as
training labels.

- Each round traverses Base04–16. New concepts (independent strategic
  geometry and original macro styles), genome mutation and phase script
  mutation share one candidate pool. Same-setup historical scripts are
  offered as seeds, then rescored live. An identical known effective script
  is skipped before simulation; genomes are deduplicated by parameters and
  independent geometry (their eventual reactive commands are unknowable
  before simulation).
- Two selectors choose the same number of candidates from the same frozen
  pool: random control and regularized hashed-feature regression. At least
  one third (rounded down, minimum one) of slots share model-independent
  exploration. Cold start before 12 scored observations is marked separately.
  Shared candidates run only once, counted in both logical budgets; wall
  costs need not be identical. Report aggregates exclude cold-start batches.
  The ranker is fit from all current-setup training outcomes, including
  invalid proposals. It is not a screen policy.
- SQLite (`experience.sqlite`, WAL) stores exact setup, candidate/parent,
  outcome and reproducible actions, diagnostics, frozen batches, public
  teacher frames/labels, isolated validation and round reports. Import
  supports completed privileged training manifests of the same engine, not
  unverified batch predictions. Legacy scores remain historical (sometimes
  early terminated) and are never ranker labels. Unknown schemas are not
  silently interpreted. Older neural checkpoints used different, potentially
  privileged features and are not loaded.
- Once per round LaloNet learns from replay-confirmed best training
  sequences on rotating training bases, using the existing conservative
  public observation projection and public deployment geometry. Subsequent
  rounds also archive previous-policy rollouts. The neural policy is
  reactive, but the input is a screen-compatible engine proxy, not captured
  screenshots. Enemy and Tesla vision is deliberately disabled in V1.
  The old PPO algorithm is not yet re-enabled; this first loop uses imitation
  learning and supervised candidate ranking.
- Base17–19 are validation only (no model fitting, mutation parents, or
  teacher sampling from this group). Metrics: greedy standalone policy,
  policy candidates selected on a public hypothesis with a fixed simulation
  count and evaluated once on the true board, and a larger fixed privileged
  portfolio including independent geometry and local mutations. The last is
  a finite offline reference, not a mathematical optimum. It is cached
  across rounds. Base20–21 and all other holdouts are never opened; variants
  of each layout remain in that layout's group (V1 uses turn zero only).
- Checkpoints: each scored candidate, frozen allocation, teacher episode,
  policy weights, validation candidate and round. The time limit is checked
  between simulations/teacher replays and training steps as a group, not
  an interruption of native calls. `--resume` takes the same output path and
  settings, with a different `--minutes` if desired. Changes in engine,
  source commit, or configuration require a new run. Stop after three
  completed rounds with no best training score or validation score
  improvement. `report.json` contains completed round metrics and
  per-operator outcomes; `progress.json` shows counts on exit.
- Budget defaults: 6 candidates per selector per training base, 18 proposal
  slots, 2 public search candidates, 16 offline reference simulations per
  validation base (only first round), 3 rotating teachers, 24 gradient
  batches. One native worker in V1. Time-dependent throughput requires a
  real Codespace measurement; the fixture tests prove wiring, not strength.

Run from repository root:

```bash
.venv/bin/python training/continuous.py --minutes 120 \
  --out results/training/continuous/run01
# resume:
.venv/bin/python training/continuous.py --minutes 120 \
  --out results/training/continuous/run01 --resume
```

Local wiring tests: `python -m unittest discover -s tests -p test_continuous.py`.

### Continuous learning V2: archive-based imitation

V1 found a consistent ranking advantage across 25 completed rounds (337 vs
161 triples at 1938 logical evaluation slots per arm), but did not expand the
six training bases with confirmed triples. Standalone validation peaked at
1.67 stars / 63.33% in round 14, then regressed to zero stars / 25% in round 25.
A lower imitation loss did not reliably translate to better live performance.

V2 changes the learning stage, not the tactical candidates or ranker:
- `--from-run` copies training experiences, setup records, historical seeds and
  cached public lessons into a **new** archive, checks engine/split and actual
  setup fingerprints before fitting, and loads the source checkpoint with
  best standalone validation. No validation outcomes are imported as
  training data; the old run stays unchanged.
- Choose up to three distinct high-quality teachers **per base** rather than
  rotating three total, prefer diverse Queen/Duke/balloon deployment sectors,
  retain teachers within eight damage points and the same star tier as the
  best. Exact duplicate commands are excluded. Balance minibatches by base
  and episode and cap wait sampling at 50%; this is a training distribution
  choice, not a deployment rule. Frames are encoded only for sampled
  decisions to bound memory. Replay-confirmation and public masks remain.
- 96 gradient batches per round by default, lower learning rate (2e-4).
  Persist and report the best standalone checkpoint separately from the
  latest. The best source checkpoint remains eligible for deployment.
  Previous policy exploration is still limited to three training bases per
  round to preserve simulation budget.
- Stagnation patience is now configurable (default eight rounds).
  Validation action counts help distinguish idling, rejected commands and
  ineffective attacks. Test bases remain untouched.

Example:

```bash
.venv/bin/python training/continuous.py --minutes 120 --seed 2402 \
  --from-run results/training/continuous/run01 \
  --out results/training/continuous/run02
```

Resume with the same command plus `--resume`. Reports contain latest and
best policy separately (`best_policy.json`, `policy_best.pt`). Source and
destination must be separate; prior V1 runs are not directly resumed with V2.
The best source checkpoint is chosen on validation, not test; repeated
validation selection can overfit and is not an independent test result.

### Continuous learning V3: paired public-proxy PPO

V2 reached 7/13 training bases with verified triples (Base15 added), and
improved the best standalone validation score to 2 stars / 66.33%. The
standalone policy remained unstable across 32 rounds despite lower imitation
loss. V3 retains the search/ranker and broad imitation stage and adds a
small on-policy reinforcement-learning stage.

- Reuses the existing `improve.py` advantage estimator and PPO clipping,
  curiosity and approximate-KL guard. A small value head estimates returns
  from detached public actor features, with checkpointed critic weights.
  Actors sample masked joint card/position probabilities at temperature 0.7;
  the same probabilities are used in PPO updates. The full episode's
  simulator score changes provide rewards; invalid choices terminate and
  are penalized instead of being silently replaced using private masks.
- Eight fresh on-policy training games per round across rotating training
  bases, 32 minibatch updates by default with a small actor learning rate.
  Only newly sampled trajectories from the round's imitation checkpoint
  train PPO. All outcomes and public decision frames are stored transactionally,
  including unsuccessful episodes. Old trajectories are archived, never
  accidentally mixed into on-policy updates.
- The pure-imitation checkpoint and the post-PPO checkpoint both play the
  same three validation bases (greedy, no search). `imitation_only` versus
  `standalone` measures immediate PPO effect under equal evaluation conditions,
  **not** equal training compute. The candidate ranker comparison remains
  equal-budget. The best standalone checkpoint from either mode is preserved
  for deployment; validation results do not train the policy.
- BC and final policy checkpoints, rollout data and evaluation slots survive
  interruption. The model still receives the conservative public engine
  proxy, not captured screenshots. Test bases are not opened.
- `summary.json` includes the aggregate paired comparison and recent rounds;
  `report.json` retains full detail. `--ppo-games 0` disables the new stage.

```bash
.venv/bin/python training/continuous.py --minutes 120 --seed 2403 \
  --from-run results/training/continuous/run02 \
  --out results/training/continuous/run03
```

Append `--resume` to continue with the same parameters.

### Continuous learning V4: train a public strategic selector

V3 produced a negative immediate PPO comparison: 9 wins, 14 losses, mean
destruction 40.96% before vs 39.29% after, mean stars 0.65 vs 0.49. The ranker
still improved training candidate selection (114 vs 34 triples at 1794
evaluation slots per arm); archive coverage remained 7/13 bases.

V4 retains the existing training loop, candidate search and imitation policy,
but redirects the default PPO budget toward learning the selection of complete
attack concepts. The already-existing reactive controller executes the selected
concept using only the public projection, including explicitly observed combat
and revealed Teslas. It does not expose hidden traps or unrevealed actors.
The high-level ranker fits **only actual outcomes of public-reactive strategies**;
private offline macro scores are not training labels for this second ranker.
Training uses four such trials per base per round, half model-independent
exploration, with existing independent geometry and genome generators.
Public-reactive successes can also enter the shared teacher archive.

On each held-out validation base, a fixed public candidate pool supports:
- strategy_standalone: highest estimated outcome, no simulation search;
- strategy_search_control: random candidates, public simulation selection;
- strategy_search: learned candidates, same public simulation budget and
  same reactive execution. Candidate selection never reads actual validation
  results. Fixed deterministic candidate simulations and outcome records are
  cached across rounds, with logical evaluation budgets reported.
The prior neural-policy and oracle metrics remain separate. Learned strategic
weights are checkpointed and the best validation strategy preserved separately
from the neural policy. Existing test bases remain unopened. PPO is available
via --ppo-games but off by default; this is a measured architecture decision,
not a demonstration that PPO can never work.

The following command documents the original run04 configuration. The
current schedule pairs every objective with both styles and adds
`strategy_random_standalone` and `strategy_mixed_control`. Use a new output
directory after switching revisions. See the [current example](../README.md#running-v4-in-a-codespace).

```bash
.venv/bin/python training/continuous.py --minutes 120 --seed 2404 \
  --budget 4 --strategy-budget 4 \
  --from-run results/training/continuous/run03 \
  --out results/training/continuous/run04
```

The smaller offline budget redirects simulation time toward public strategies.
Only resume on the same revision and engine with identical settings. Read summary.json and
best_strategy.json after a completed round. V4 still uses a simulator-derived
public proxy, not captured screenshots; the strategy controller is hybrid
(learned selection, existing tactical execution), not end-to-end neural control.
