# Zustandsanalyse und vorausschauende Angriffsplanung

Stand: 24.12.2026. Entwicklung auf Branch `repo-aufraeumen`; Ausgangscommit COC-AI `093b37f`. Untersuchte Engine-Arbeitskopie: `328d1d6`. Die Codespace-Engine kann einen anderen Stand haben. Es wurde kein Netz trainiert und keine Testbasis Base20/Base21 verwendet.

## Engine: Was tatsächlich unterstützt wird

| Frage | Befund aus dem vorhandenen Quellcode |
|---|---|
| Zustand speichern, wiederherstellen, kopieren? | Der Python-Client `tools/clash-replay/clash_sim.py` bietet eine laufende `ReplaySession`, aber keine Snapshot-/Restore-/Clone-Funktion für den vollständigen nativen Zustand. Der Worker `replay_worker.c` verwaltet eine Session pro Prozess. `standalone_replay.c` hält einen nativen Kontext mit World und Resultat. `clash_reset` zerstört den Kontext und erzeugt ihn aus dem Szenario neu. |
| Verzweigung vom gleichen Ausgangszustand? | Möglich durch erneutes Laden bzw. Reset und Wiederholen derselben Befehlsfolge mit identischen Schrittabständen; danach alternative Befehle. Ob dies tatsächlich identische Beobachtungen ergibt, muss der native Benchmark bestätigen. |
| In Zukunft simulieren? | `live_step(target_tick, commands)` rechnet bis zu einem absoluten Tick; die Engine kann früher fertig sein. Tickauflösung 16 ms. Der Benchmark misst 5, 10, 20 und 40 s. |
| Einheiten und Ziele? | Optional Actor-Frames mit ID, Datentyp, x/y, HP/maxHP; Actor-Visuals liefern Team und Ziel-ID. Ein Ziel kann auch ein Verbündeter sein. Richtung und Geschwindigkeit lassen sich aus Positionsdifferenzen schätzen. Einheiten, die aus einem Frame verschwinden, sind nicht notwendigerweise gestorben. |
| Weitere Informationen? | Optionale native Projektil-, Zauber-, Verteidigungs- und Recall-Frames. Noch nicht sämtliche integriert. Interne Entscheidungen, Timer, Pfadplanungszustand und vollständiger RNG-Zustand sind nicht als serialisierter Zustand verfügbar. |
| Zufall? | `defense_profile.py` verwendet einen Seed und positionsabhängige Pseudozufallswerte für fehlende Verteidigungseinstellungen. `standalone_replay.c` enthält eine explizite Korrektur des zeitabhängigen Seed-Verhaltens. Replay-Dokumente enthalten mehrere Seed-Felder; deren vollständige Bedeutung und native Reproduzierbarkeit sind nicht nachgewiesen. |
| Parallelisierung? | `ReplayPool` least unabhängige Worker-Prozesse; keine gemeinsame mutierbare Session. Der Benchmark vergleicht 1 mit N Workern und protokolliert RSS. |
| Caching? | Exakt identische Rollouts können in der Theorie unter vollständigem Dokument-, Befehls-, Laufzeit- und Konfigurationsschlüssel wiederverwendet werden. Es gibt noch keinen persistenten Rollout-Cache; der Benchmark misst lediglich einen lokalen Lookup einschließlich Programmdigest. |
| Geschwindigkeit? | Nicht bekannt. Auf diesem Mac (Darwin arm64) meldet die vorhandene Runtime: `The resident runtime requires Linux x86-64 or WSL2.` Docker läuft hier nicht. Die Messung im Codespace steht aus. |

Wichtig: Ein beobachteter Frame ist **kein nativer Snapshot**. Auch ein JSON-Replay ist kein direkt fortsetzbarer Zustand. Das Rechnen einer Verzweigung durch Replay kostet mit zunehmender Historienlänge mehr Zeit; die unten vorbereiteten Messungen quantifizieren genau das.

## Neue Bausteine

- `attack/game_state.py`: unveränderliche Zustandsobjekte, Quellen-/Konfidenzfelder, unbekannte Werte, StateProvider-Protokoll sowie Engine-Adapter. Der öffentliche Adapter filtert u. a. Fallen, versteckte Gebäude und exakte Ziele/HP; seine Beobachtungen sind idealisierte Annäherungen an Bildschirmdaten. Gegner und nicht sicher zuordenbare Einheiten werden vorerst nicht in öffentlichen Beobachtungen geführt. Weitere Provider (Video, Bildschirm) sind noch nicht implementiert.
- `attack/tactical.py`: geometrische, eigenständige Analyse von Gruppen, Abständen, Reichweiten, Zieleinschätzung und Zaubereffekten. Schätzungen beruhen auf vereinfachten Annahmen, nicht auf einem zweiten Kampfsimulator. Keine Garantie für reale Flugwege.
- `training/engine_probe.py`: gleiche Ausgangsdokumente und Befehlspräfixe, alternative Aktion oder Warten, Trace-Digests, bestätigte Befehle, Vergleich beobachtbarer Endzustände, Reset, Parallelbenchmark und RAM. Die Ausgabe enthält auch Fehlerstatus und bereits abgeschlossene Basen.
- `training/lookahead.py`: Rolling-Horizon-Planung mit wenigen taktischen Varianten pro Entscheidung. Jede Variante erhält denselben rekonstruierten Präfix; gewählt wird nach Zerstörung, Sternen und einfachen Formationsmerkmalen. Nur ein Teil der besten Variante wird festgeschrieben. Wenn das Budget aufgebraucht ist, läuft der gewählte Controller bis Kampfende weiter. Kein MCTS, kein World Model, keine native Zustandskopie.
- `training/compare_plans.py`: Vergleich der Regelstrategien, des vorhandenen Multi2-Netzes, Hybrid und Lookahead anhand derselben Basen und Startparameter-Seeds. Planung auf einer vereinfachten Layout-Hypothese ohne versteckte Fallen/Teslas und ohne tatsächlichen unbekannten Castle-Inhalt; anschließender blinder Transfer auf das vollständige Layout. Es wird nicht auf Grundlage verborgener Auswertungsergebnisse nachgeplant. Ist eine Platzierung dort nicht möglich, werden genau die vorgesehenen Platzierungs-Ticks gewartet, damit spätere Befehle nicht verschoben werden.
- `training/trajectory.py`: komprimiertes JSONL mit Zustandsdeltas, tatsächlichen Befehlen, Zeitstempeln, Rewards, Ablehnungen, Ergebnis und Setup-Hash. Layout/Armee/Dokument liegen dedupliziert in separater komprimierter Setup-Datei. Replay-Seed-Felder und Versionsmetadaten werden gespeichert. Frames werden rekonstruiert und auf fehlenden Abschluss geprüft. Diese Datensätze enthalten private Simulationslabels und dürfen nicht als öffentliche Beobachtung an den Planer gegeben werden. Erfassung erfolgt derzeit nur im Vergleichslauf, nicht automatisch bei allen bisherigen RL-Trainings.

Die Wahl von Rolling Horizon statt eines großen Suchbaums ist vorläufig: Sie benötigt keine native Klonfunktion und lässt sich mit einem kleinen Rolloutbudget betreiben. Ein echter Leistungsvergleich bzw. eine Empfehlung für einen Live-Zeithorizont ist erst nach Messung möglich.

## Codespace: nächste Schritte

Voraussetzungen: Arbeitskopien mit den neuen Dateien, die bisherige Linux-x86-64-Engine und die vorhandene Python-Umgebung. Kein neues Training starten.

```bash
cd /workspaces/coc-ai
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python -m unittest discover -s training -p 'test_multi*.py' -v

RUN=$(date +%Y%m%d-%H%M%S)
.venv/bin/python training/engine_probe.py --workers 2 --repeat 3 \
  --prefix-seconds 5 --horizons 5 10 20 40 \
  --out "results/training/lookahead/engine-${RUN}-short.json"

# Längeren Replay-Präfix messen (kein Trainingslauf).
.venv/bin/python training/engine_probe.py --workers 2 --repeat 3 \
  --prefix-seconds 30 --horizons 5 10 20 \
  --out "results/training/lookahead/engine-${RUN}-long.json"
```

Der längere Versuch nutzt denselben einfachen Kontrollangriff, nicht einen repräsentativen vollständigen Lalo-Angriff. Falls er vor dem Verzweigungspunkt endet, steht das im Fehlerstatus. Auswerten:

- `same_prefix`, `repeated_traces_match`, `reset_matches` sollen wahr sein. Das bestätigt nur die erfassten Frames dieses Programms, nicht den gesamten internen Zustand.
- `confirmed_commands` soll wahr sein und `branch_observations_differ` zeigt, ob die alternative Aktion im gemessenen Frame sichtbar abweicht. Auch eine bloß unterschiedliche Befehlsquittung zählt dafür nicht.
- Vergleiche `prefix_ms`, `future_ms`, `open_ms`, `total_ms`, `realtime_x`, `trials_per_s` und `worker_memory`. Die Parallelrate enthält den gesamten Replay-Aufwand.
- Wenn die Tests deterministisch sind und die Kosten tragbar erscheinen, einen kleinen Vergleich starten:

```bash
.venv/bin/python training/compare_plans.py \
  --methods itzu selinho multi2 hybrid lookahead --batch 1 \
  --budget 12 --width 3 --horizon 10 --interval 6 \
  --net results/training/multi2/net_best_validation.pt \
  --out "results/training/lookahead/compare-${RUN}"
```

Falls das Netz fehlt, zunächst `--methods itzu selinho lookahead` nutzen. Für belastbarere Ergebnisse erst nach dem Smoke-Test die Batchgröße erhöhen. Die Vergleichsbasen Base07 und Base10 waren Trainingsbasen; bessere Ergebnisse sind kein Generalisierungsnachweis. Beobachtungsmodell, Suchbudget und Laufzeit unterscheiden sich zwischen den Verfahren. Ausgewiesen werden deshalb auch Planungszeit und ausgelassene Befehle, nicht nur Sterne und Zerstörung.

## Gespeicherte Angriffe diagnostizieren

Wenn Lookahead schlechter abschneidet als die Basisstrategien, nicht blind das Suchbudget erhöhen. `audit_plans.py` spielt die bereits festgeschriebenen Befehle auf der ursprünglichen öffentlichen Layout-Hypothese erneut ab und vergleicht das Ergebnis mit den vorhandenen vollständigen Auswertungskämpfen. Es findet dabei weder eine neue Suche noch Training statt. Der Audit prüft den Dokument-Hash, den Engine-Commit und das gespeicherte Endergebnis der Trajektorie. Nicht eingecheckte Engine-Änderungen sind damit nicht vollständig absicherbar.

```bash
.venv/bin/python training/audit_plans.py \
  --run results/training/lookahead/comparison02 \
  --methods itzu lookahead \
  --out results/training/lookahead/audit02.json
```

`predicted` ist das Endergebnis auf der öffentlichen Hypothese, `actual` das bisher gespeicherte vollständige Auswertungsergebnis. Unterschiedliche Gebäudemengen können auch die Prozentwerte beeinflussen. `star_delta` ist daher besonders wichtig. `all_scores_equal`, `baseline_selected` und `tied_winner` beschreiben die protokollierten Suchentscheidungen; identische Punktwerte bedeuten nicht automatisch identische Kampfzustände. `last_commit_tick` zeigt, bis wann tatsächlich vorausschauend entschieden wurde. Der Audit bewertet nur vorhandene Angriffe, ohne geheime Layoutinformationen an den Planer zurückzugeben.

## Experiment: Lookahead V2

Der Audit von `comparison02` zeigte bei 57 von 93 Entscheidungen gleiche Punktwerte aller Varianten. Auf Base10 verlor Lookahead beim Transfer in zwei von drei Fällen einen prognostizierten Stern. Die nächste Version adressiert zuerst die Such- und Bewertungslogik, nicht den Modellfehler der öffentlichen Hypothese:

- Nur noch plausible Parameter für Karten, die noch verfügbar sind, variieren; alternative Parameter über Entscheidungen hinweg rotieren. Wenn keine konfigurierbare Aktion verbleibt, läuft der unveränderte Controller weiter. Dies spart potenziell Rollouts, garantiert aber nicht, dass die verbleibenden Varianten unterschiedliche Aktionen erzeugen.
- Sterne erhalten ein höheres Gewicht. Zusätzlich wird sichtbarer Teilfortschritt am Rathaus berücksichtigt. Die Gewichte sind experimentelle Heuristiken, keine gelernten Werte.
- Jede Variante liefert einen Hash ihrer simulierten Aktionsfolge. Der Audit unterscheidet damit gleiche Punktwerte von identischen Aktionsfolgen. Die ältere Methode `lookahead` bleibt unverändert in ihrer Auswahl- und Bewertungslogik; `lookahead_v2` ist separat wählbar.

Mit dem gleichen Seed und Budget wie in `comparison02` prüfen:

```bash
.venv/bin/python training/compare_plans.py --methods lookahead_v2 \
  --batch 3 --seed 41 --budget 48 --width 3 --horizon 20 --interval 6 \
  --out results/training/lookahead/comparison03
.venv/bin/python training/audit_plans.py --run results/training/lookahead/comparison03 \
  --methods lookahead_v2 --out results/training/lookahead/audit03.json
```

Vergleiche danach Sterne, Zerstörung, Planungszeit und `identical_action_traces` sowie die öffentliche gegenüber der vollständigen Auswertung. Der Transferfehler durch unbekannte Fallen und Verteidigungszustände bleibt offen; mehrere unabhängige öffentliche Hypothesen sind der nächste Architekturbaustein, wenn dieser Fehler bestehen bleibt. Keine Testbasis Base20/Base21 zur Parameterauswahl verwenden.

## Experiment: robuste Portfolio-Auswahl

`comparison03` reduzierte die Gesamtplanungszeit der sechs Angriffe von 165,47 s auf 91,79 s. Auf Base10 wurden auf der öffentlichen Hypothese zweimal drei Sterne erzielt, in der vollständigen Auswertung blieb jedoch nur einmal ein Zweisterne-Angriff. Deshalb vergleichen wir jetzt eine Auswahl des besten Plans auf einem Szenario mit einer Auswahllogik über mehrere plausible öffentliche Szenarien.

`stress_plans.py` nutzt die bereits gespeicherten Befehlsfolgen aus den bisherigen Vergleichsläufen. Es erzeugt drei unabhängige Hypothesen für den unbekannten Clanburginhalt (Standard, gemischt, Luftdruck) mit der bestehenden Engine. Alle drei Varianten werden aus dem öffentlichen Layout erstellt; die tatsächliche unbekannte Clanburgbesetzung, Fallen und Teslas werden nicht übernommen. Pro Befehlsfolge sind drei vollständige Replays erforderlich, aber keine erneute Makrosuche und kein Training. Identische Befehlsfolgen werden dedupliziert.

Die robuste Auswahl maximiert zuerst die schlechteste Sternzahl unter den Szenarien, danach mittlere Sterne, schlechteste und mittlere Zerstörung. Die Referenzauswahl nutzt nur die Standardhypothese. Erst nach Festlegung der Gewinner werden die gespeicherten vollständigen Endergebnisse geladen. Dies ist ein explorativer Vergleich auf bereits verwendeten Entwicklungsbasen und keine unabhängige Validierung. Die Szenarien stellen keine Wahrscheinlichkeitsverteilung und modellieren noch keine unbekannten Fallenpositionen dar.

```bash
.venv/bin/python training/stress_plans.py \
  --runs results/training/lookahead/comparison02 results/training/lookahead/comparison03 \
  --methods itzu lookahead lookahead_v2 \
  --out results/training/lookahead/stress01.json
```

`best_public` und `best_robust` sind die IDs der jeweiligen Kandidaten in `candidates`. Prüfe, wie oft sich die Auswahl unterscheidet und ob sich die tatsächlich bisher erreichte Sternzahl verbessert. Wenn die Clanburg-Szenarien die Transferlücke nicht erklären, müssen wir die Interaktionen mit verborgenen Hindernissen gesondert untersuchen. Nicht einfach die Auswahlgewichte an den bekannten vollständigen Ergebnissen optimieren.

## Private Ablationsdiagnose (keine Planung)

`stress01` wählte auf Base07 mit der robusten Auswahl einen tatsächlich um 6 Prozentpunkte besseren Zweisterne-Angriff. Auf Base10 blieb dieselbe Auswahl bei 2 Sternen/59 %, obwohl zwei Kandidaten in sämtlichen drei Clanburg-Hypothesen drei Sterne prognostizierten. Deshalb genügt allein die Variation des Clanburginhalts nicht.

`ablate_plans.py` untersucht die bereits aufgezeichneten Befehlsfolgen in allen acht Kombinationen der drei Faktoren: vorhandene Fallen, vorhandene versteckte Teslas und tatsächlicher statt öffentlicher Clanburgbesetzung. Es verändert nur Kopien des vorhandenen vollständigen Simulations-Setups; native IDs der verbleibenden Objekte, sonstige Verteidigungseinstellungen und Replay-Seed-Felder bleiben gleich. Die öffentliche Prognose wird als neunter Vergleich erfasst. Der Hash des vollständigen Setups sowie die Wiederholung des unveränderten vollständigen Kampfes müssen mit der gespeicherten Auswertung übereinstimmen, andernfalls bricht die Diagnose ab.

```bash
.venv/bin/python training/ablate_plans.py \
  --runs results/training/lookahead/comparison03 \
  --methods lookahead_v2 \
  --out results/training/lookahead/ablation01.json
```

`no_traps` und `no_teslas` entfernen die jeweilige Gruppe; `default_castle` ersetzt nur die Besetzung durch den öffentlichen Standard (nicht die Clanburg selbst). Kombinationen sind mit `__` verbunden. `hall_hp_fraction` zeigt die verbleibende Rathausgesundheit, soweit der Engine-Frame die Information liefert. Positive Delta-Werte bedeuten mehr Sterne bzw. Zerstörung nach Entfernen des Faktors (bei Clanburg: nach Ersetzen). Für jeden Faktor werden vier kontrollierte Paare mit den übrigen Faktoren konstant ausgewertet. Wechselwirkungen können stark und nichtadditiv sein; entfernte Gebäude ändern zudem den Nenner der Zerstörungsquote. Den Vergleich `no_traps__no_teslas__default_castle` gegen `public` nutzen, um weitere Unterschiede wie native IDs und generierte Einstellungen zu erkennen, nicht um diese jeweils einzeln zu identifizieren.

Die abgeleiteten Ergebnisse sind ausdrücklich **private Auswertungslabels**. Keine tatsächliche Fallenposition, tatsächliche Besetzung oder auf diesen Labels basierende Kandidatenwahl wird in die Planung übernommen. Die nächsten Modellierungsmaßnahmen hängen von den gemessenen Effekten ab.

## Experiment: unbekannte Positionen als Unsicherheit

`ablation01` zeigte über je drei V2-Angriffe folgende mittlere Änderungen (vier kontrollierte Kontraste je Faktor und Angriff):

| Faktor entfernt/ersetzt | Base07 Sterne / Prozentpunkte | Base10 Sterne / Prozentpunkte |
|---|---:|---:|
| Fallen | +0,17 / +9,67 | +0,25 / +9,58 |
| Teslas | 0 / −0,17 | +0,58 / +17,92 |
| Clanburg durch Standard ersetzt | −0,17 / −2,33 | −0,08 / +2,08 |

Die Kontraste sind nicht additiv; der Nenner der Zerstörungsquote kann sich ändern. Die Stichprobe ist klein. Der Test legt insbesondere nahe, auch unbekannte Positionen zu berücksichtigen.

`hidden_scenarios.py` erzeugt synthetische Szenarien aus dem sichtbaren Layout und aggregierten Beobachtungen von elf anderen vorhandenen Trainingsbasen (Base04–16, ohne Base07 und Base10). Es verwendet Mediananzahlen und -level sowie grobe Häufigkeiten relativ zum Basiszentrum und zur nächsten sichtbaren Verteidigung. Freie Positionen werden reproduzierbar gezogen, ohne die tatsächlichen Zielpositionen zu übernehmen. Die sichtbaren Objekte und die Standard-Clanburgbesetzung müssen mit der öffentlichen Referenz übereinstimmen. Die Platzierungshypothesen sind keine kalibrierte Wahrscheinlichkeitsverteilung; insbesondere fehlen räumliche Abhängigkeiten zwischen Fallen und unbekannte Modi.

```bash
.venv/bin/python training/stress_plans.py \
  --runs results/training/lookahead/comparison02 results/training/lookahead/comparison03 \
  --methods itzu lookahead lookahead_v2 \
  --hidden-samples 3 --hidden-seed 101 \
  --out results/training/lookahead/stress02.json
```

Drei zusätzliche synthetische Hypothesen mit Standard-Clanburg ergänzen die drei ursprünglichen Clanburgvarianten. Alle Kandidaten werden anhand derselben Szenarien beurteilt. Die realen vollständigen Ergebnisse bleiben bis zur Gewinnerauswahl unberücksichtigt. Ohne `--hidden-samples` bleibt die bisherige Auswahl unverändert. `stress02` prüft nur die Auswahl bereits vorhandener Pläne, nicht eine neue Suche oder laufende Anpassung im Kampf. Erst bei aussagekräftigen Ergebnissen lohnt sich die Integration mehrerer Hypothesen in Lookahead selbst. Eine unabhängige Validierung steht weiterhin aus.

## Experiment: Beobachtungs-Feedback statt starrer Befehlsfolge

`stress02` lieferte auf Base07 mit sechs Szenarien 2 Sterne/76 % statt 2/72 % (Standardhypothese); auf Base10 verschlechterte sich die gewählte Befehlsfolge von 2/59 % auf 1/64 %. Auf Base10 sagten alle drei Hypothesen ohne versteckte Objekte 3 Sterne für die beiden besten V2-Kandidaten voraus, die drei synthetischen Positionshypothesen dagegen nur 2. Das korrigiert die optimistische Prognose teilweise, hat aber noch keinen robusten Auswahlvorteil nachgewiesen. Die größere Szenarienmenge wird daher noch nicht in Lookahead integriert.

`observe_plans.py` isoliert nun den Nutzen laufender Beobachtungen mit derselben vorhandenen Makro-Regelstrategie und denselben Startparametern:

1. `predicted`: Regelcontroller auf der öffentlichen Hypothese, mit gefiltertem Beobachtungsadapter.
2. `blind`: exakt dessen aufgezeichnete Aktionsfolge auf der vollständigen Basis (keine Neuplanung).
3. `reactive`: derselbe Regelcontroller auf der vollständigen Basis, aber ausschließlich mit der öffentlichen Projektion jedes neuen Frames. Das vollständige Setup ist nur für die Ausführung zuständig.

Der Controller bekommt eine separate Sicht mit dem öffentlichen Ausgangslayout, geschätzten sichtbaren Gebäude-Lebensanteilen, eigenen Positionen/Lebensanteilen und Karteninventar. Es gibt keine nativen Ziel-IDs, keine exakten HP, keine Fallendaten und keine nicht verifizierten Gegner- oder Tesla-Beobachtungen. Die sichtbaren Gebäude werden anhand Name und Koordinaten zugeordnet. Fehlende HP werden als intakt angenommen; eine auf null gerundete HP-Anzeige zählt nicht automatisch als Zerstörung. Die Queen-Ausrichtung muss ohne bekanntes Ziel aus Positionsänderungen geschätzt werden. Deshalb ist dieses Verfahren nicht identisch mit bisherigen ungefilterten Itzu/Selinho-Ergebnissen. Es ist auch noch keine bildbasierte Zustandsmessung und kein Lookahead-V3.

```bash
.venv/bin/python training/observe_plans.py \
  --methods itzu selinho --batch 3 --seed 41 \
  --out results/training/lookahead/observe01.json
```

Drei vollständige Kämpfe je Paar, insgesamt 36 für zwei Basen, zwei Methoden und drei Startparameter. `star_delta` und `destruction_delta` vergleichen ausschließlich reactive gegen blind. `reactive_wins`/ `reactive_losses` priorisieren Sterne vor Zerstörung. Die Zeit `planning_s` misst Beobachtungsprojektion und Entscheidungslogik, nicht den Simulator oder spätere Bildverarbeitung. Der Test quantifiziert den Feedbacknutzen auf beiden Entwicklungsbasen; unabhängige Validierung und Beobachtung gegnerischer Einheiten stehen weiterhin aus.

## Experiment: phasenspezifisches Beobachtungs-Feedback

`observe02` ergab auf zwölf gepaarten Angriffen drei Verbesserungen, acht Verschlechterungen und einen Gleichstand (Sterne vor Zerstörung). Blind: 19 Sterne, 72,42 % im Mittel; reaktiv: 17 Sterne, 69,83 %. Die Rechenzeit für Beobachtungsprojektion und Entscheidungslogik betrug ca. 0,35–0,56 s pro vollständigem reaktivem Angriff, ohne Simulations- und Bildverarbeitungszeit. Das Feedback allein verbessert diese Regelstrategie nicht zuverlässig. Die Ursache ist noch offen.

Mit `--phase-handoffs` ergänzt `observe_plans.py` zwei kontrollierte Übergänge in die bereits bestehende reaktive Regelstrategie:

- `entry`: öffentlichen Befehlspräfix bis unmittelbar vor der in der öffentlichen Prognose gewählten Hauptangriffsentscheidung übernehmen, ab diesem Zeitpunkt reaktiv entscheiden.
- `late`: denselben öffentlichen Befehlspräfix bis zur ersten Entscheidung mindestens 20 s nach geplantem Hauptangriffsbeginn übernehmen, dann reaktiv entscheiden.

Beide Übergänge starten auf der vollständigen Basis mit unverändertem Befehlspräfix, übernommenem öffentlichen Policy-Gedächtnis und aktueller öffentlicher Beobachtung. Es wird kein nativer Kampfzustand kopiert. Die vorherige Queen-Position aus der Prognose wird zurückgesetzt, um falsche Bewegungsrichtungen durch unterschiedliche Zustände zu vermeiden. Die Phasengrenzen sind vorab festgelegt und beziehen sich auf die Prognose, nicht auf das tatsächliche Ergebnis. Ist ein öffentlicher Präfix nicht ausführbar, endet der Kampf frühzeitig oder wurde die öffentliche Befehlsfolge abgelehnt, wird das betreffende Paar ausgeschlossen und separat gezählt. Dadurch können sich die Stichproben der beiden Phasen unterscheiden. `first_difference` erfasst erstmals die erste abweichende angeforderte Nicht-Warte-Aktion einschließlich Zeitpunkt und Kartenname.

```bash
.venv/bin/python training/observe_plans.py \
  --methods itzu selinho --batch 3 --seed 41 --phase-handoffs \
  --out results/training/lookahead/observe03.json
```

Maximal 60 vollständige Simulationen. Vergleiche `handoffs.entry` und `handoffs.late` jeweils gegen denselben blinden Referenzangriff. Kein Training; weder neue Regeln noch Änderungen am Engine-Kampfmodell. Der Vergleich dient der Diagnose auf Entwicklungsbasen und ist noch keine unabhängige Validierung einer Phasenstrategie.

## Validation der unveränderten Feedback-Varianten

`observe03` ergab auf denselben zwölf Paaren:

| Strategie | Sterne gesamt | Mittlere Zerstörung | Siege/Niederlagen gegenüber blind |
|---|---:|---:|---:|
| Blind | 19 | 72,42 % | – |
| Reactive | 17 | 69,83 % | 3 / 8 |
| Entry | 16 | 69,42 % | 3 / 8 |
| Late | 18 | 74,17 % | 5 / 6 |

Alle Übergänge waren ausführbar. Das späte Feedback hat die Zerstörung erhöht, aber insgesamt einen Stern verloren; ein Leistungsgewinn ist nicht belegt. Bei zehn der zwölf vollständig reaktiven Angriffe lag die erste abweichende angeforderte Nicht-Warte-Aktion nicht im Heldenauftakt. Zwei hatten eine unterschiedliche Queen-Fähigkeitszeit. Das erklärt noch nicht kausal den Leistungsverlust. Diese Paare sind zudem keine unabhängigen Stichproben: insbesondere können beide Stile bei gleichen Startparametern identische Aktionsfolgen erzeugen.

Vor weiteren Änderungen prüfen wir die unveränderten vier Varianten explizit auf den drei bereits für Multi2 als Validierung vorgesehenen Basen Base17–19 und mit neuen Startparameter-Seeds. `--validation` kann nicht mit `--bases` kombiniert werden. Base20/Base21 bleiben gesperrt; auch Lookahead-Suche und Szenarienerzeugung behalten ihre bisherige Beschränkung auf die Entwicklungsbasen.

```bash
.venv/bin/python training/observe_plans.py \
  --validation --methods itzu selinho --batch 3 --seed 101 \
  --phase-handoffs --out results/training/lookahead/observe-validation01.json
```

18 Paare, maximal 90 vollständige Simulationen. Die JSON-Ausgabe enthält die zusammengefassten Ergebnisse über alle Basen und getrennt je Methode, inklusive absoluter Stern-/Zerstörungswerte, Anzahl unterschiedlicher öffentlicher Pläne und Anzahl unterschiedlicher blind/reaktiver Skriptpaare. Für Übergänge werden ausschließlich auswertbare Paare und deren jeweils passende blinde Referenz gemittelt. Die Anzahl unterschiedlicher Skripte weist auf Duplikate hin, ist aber keine statistische Korrektur. Keine neuen Taktikregeln, kein Training, keine Auswahl des Gewinners anhand von privaten Daten vor Kampfausführung. Diese Validierung ist kein finaler, unbekannter Test und nicht als solcher zu berichten.

## Validationsergebnis und Kapazitätsdiagnose der Regelstrategie

`observe-validation01` auf Base17–19 (Seeds 101–103, 18 Paare, alle Übergänge ausführbar):

| Strategie | Sterne gesamt | Mittlere Zerstörung | Siege/Niederlagen gegenüber blind |
|---|---:|---:|---:|
| Blind | 25 | 63,67 % | – |
| Reactive | 28 | 68,06 % | 12 / 6 |
| Entry | 27 | 68,00 % | 11 / 7 |
| Late | 25 | 62,72 % | 7 / 6 |

Damit kehrt sich der Befund aus den beiden Entwicklungsbasen teilweise um. Auf den Validierungsbasen verbessert frühes oder vollständiges Feedback die Ergebnisse, spätes Feedback dagegen nicht. Besonders Selinho profitiert (+9 Prozentpunkte reaktiv, Itzu −0,22). Insgesamt gibt es weiterhin keinen nachgewiesenen universell besseren Phasenwechsel. Wichtiger: Keine der vier Varianten erzielte in diesen 18 Paaren oder den vorherigen zwölf Paaren drei Sterne. Die Daten belegen noch keine grundsätzliche Grenze des Controllers.

Die nächste Diagnose trennt **Kandidatenerzeugung von Kandidatenwahl**. `observe_plans.py` erstellt jetzt alle öffentlichen Angriffsprognosen pro Basis, fixiert den besten Kandidaten nach Sternen, Zerstörung, ausgelassenen und abgelehnten Befehlen, und lädt erst danach das vollständige Layout. Es bewertet weiterhin jede Variante blind und reaktiv. `portfolio.public_selection` enthält die vorab gewählte Variante mit ihrer Prognose und tatsächlichen Ergebnissen. `diagnostic_sample_best` enthält den besten erst nachträglich anhand vollständiger Auswertung identifizierten Kandidaten pro Ausführungsmodus, einschließlich Differenz zum vorab gewählten Plan. Das ist eine diagnostische Obergrenze innerhalb der Stichprobe, keine deployierbare Auswahlmethode. `triples` zählt alle beobachteten Dreisterne-Ergebnisse pro Modus.

```bash
.venv/bin/python training/observe_plans.py \
  --methods itzu selinho --batch 12 --seed 201 \
  --out results/training/lookahead/portfolio01.json
```

48 Kandidaten auf den beiden Entwicklungsbasen, 144 Simulationen (öffentlich, blind, reaktiv). Keine weitere Parameterauswahl auf den Validierungsbasen, keine Änderung der Regeln, kein Lernen. Die neuen Startparameter werden ausschließlich aus dem vorhandenen Makro-Suchraum gezogen. Findet die Stichprobe starke tatsächliche Angriffe, während die öffentliche Auswahl schwach bleibt, ist die Kandidatenwahl ein konkreter Ansatzpunkt. Bleiben auch die besten tatsächlichen Kandidaten schwach, lohnt es sich, den Aktions-/Strategieraum vor weiterer Arbeit an der Bewertung zu erweitern. Ein fehlender Triple in 48 Kandidaten beweist nicht, dass die Regeln grundsätzlich keine Triple ermöglichen. Die frühere Auswertung mit vollständiger Engine-Information in Multi3 ist ein anderes Beobachtungsmodell; nicht als direkt vergleichbaren öffentlichen Steuerungsbenchmark interpretieren.

## Portfolio01: Angriffsqualität vor Unsicherheitsmodellierung

| Entwicklungsbasis | Öffentlich gewählter Plan prognostiziert | Blind / reaktiv tatsächlich | Beste Kandidaten blind / reaktiv |
|---|---:|---:|---:|
| Base07 (24 Parameterkandidaten) | 3 / 100 % | 1 / 73 %; 1 / 70 % | 2 / 79 %; 2 / 82 % |
| Base10 (24 Parameterkandidaten) | 2 / 84 % | 2 / 73 %; 2 / 66 % | 2 / 73 %; 2 / 70 % |

In 48 Kandidaten keine Triple auf der vollständigen Basis (96 blinde/reaktive Ausführungen); eine öffentliche Triple-Prognose. Base07 hat einen Auswahlfehler von einem Stern, Base10 keinen Sternverlust gegenüber dem jeweils besten Kandidaten. Der wichtigste nächste Hebel ist deshalb die Erzeugung stärkerer Kandidaten, nicht weitere Unsicherheitsszenarien. Diese Stichprobe ist kein Beweis einer absoluten Leistungsgrenze.

### Fehlende öffentliche Kampfinformation beheben

Der ursprüngliche Provider liefert nur eigene Einheiten und der Adapter filtert Gegner erneut. Dadurch sind `blockers`, die gegnerabhängige Staffelung und die gegnerabhängigen Poison-Regeln in den bisherigen öffentlichen Beobachtungen deaktiviert. Dies gilt auch für Selinho-Varianten. Ein direkter Policy-Test reproduziert den Unterschied: mit zwei bereits eingesetzten Squads führt ein explizit sichtbarer Gegner zur Reserve- und Giftentscheidung, ohne Gegner zur weiteren Squad-Platzierung.

Opt-in `--visible-combat` verwendet dieselben lebenden, positionierten, teamzugeordneten Actor-Visual-Frames, aus denen der **vorhandene Simulator-Viewer** Einheiten zeichnet. Diese Daten sind eine idealisierte Viewer-Projektion, kein nachgewiesener Sichtbarkeitsindikator für das echte Spiel (Verdeckung, Unsichtbarkeit, Erkennungsfehler sind nicht modelliert). Ohne aktuelle Anzeige-Evidenz oder mit explizit unsichtbarem Gegner erfolgt keine Übernahme. IDs werden lokal pseudonymisiert, Positionen und HP-Anteile quantisiert; keine exakten HP, Ziel-IDs oder nicht gestartete Clanburgbesetzung. Im späteren Bildprovider muss `visible=True` aus tatsächlich erkannter Darstellung stammen.

Teslas werden erst nach einem gezeichneten firing pulse (Beam-Frame, Quelltyp Tesla, Strahlursprung) als dynamisches Ziel aufgenommen; keine Distanzschwelle, kein Durchsuchen der vollständigen Tesla-Liste zur Offenlegung. Der Ursprung kommt aus dem visualisierten Signal, nicht aus der geheimen Basisdatei. Nach dem Aufdecken bleiben Position und beobachteter Zustand im Gedächtnis. Level bleibt unbekannt; der Controller schätzt die Bedrohung konservativ aus dem vorhandenen Katalog-Maximalprofil, ohne tatsächliches Level zu übernehmen. Die dynamischen Ziele ändern nur die kampflokale Kopie des Layouts. Keine bestätigte Entladung bedeutet keine Freigabe. Der Native-Worker muss Projektildaten unterstützen; fehlende Fähigkeiten werden ausgegeben und fehlende Beobachtungen werden nicht ergänzt. Die bisherigen Versuche bleiben standardmäßig erhalten.

```bash
.venv/bin/python training/observe_plans.py \
  --methods itzu selinho --batch 3 --seed 41 --visible-combat \
  --out results/training/lookahead/observe-visible01.json
```

Gleiche Startparameter wie `observe02`. Ausgaben `visible_enemy_seen`, `revealed_teslas` und `visibility_capabilities` zeigen, ob die neue Evidenz in der echten Linux-Runtime überhaupt ankommt. Tests bestätigen den Filter und die Regelwirkung; eine Leistungsverbesserung muss der native Versuch zeigen.

### Privater Stärkebenchmark und taktische Symptome

`strength_probe.py` ist **absichtlich privilegiert** und auf Base04–16 begrenzt. Es verwendet das vollständige Layout mit Teslas, exakte live Actor-/Gebäudezustände und vorhandene Zielinformationen. Fallen und Clanburgbesetzung wirken in der bestehenden Simulation; es gibt aber noch keine eigene Fallenausweichregel oder explizite Besetzungsoptimierung. Die Elite-Suche variiert vorhandene Makroparameter anhand tatsächlicher Ergebnisse. Das ist der bestgefundene Kandidat bei festem Budget, keine mathematische Obergrenze und keine Aussage über öffentliche Planungsqualität. Die Ergebnisse sind als private Trainingsdaten markiert und werden nicht an die öffentliche Suche übergeben.

```bash
.venv/bin/python training/strength_probe.py \
  --bases Base07 Base10 --methods itzu selinho \
  --batch 12 --generations 2 --seed 301 \
  --out results/training/strength01
```

96 Kandidaten plus vier kontrollierte Best-Replays und Wiederholungen aller unterschiedlichen 3-Sterne/100-%-Befehlsfolgen. Letztere werden erst nach Reproduktionsprüfung unter `verified_triples/` als private Trainingsbeispiele gespeichert. Pro Basis/Methode gibt es `games.json` mit Kandidaten, Befehlen, 5-s-Zustandssamples, Eröffnungs-/Endstand und Fehlerindikatoren sowie `best_replay.json` mit geprüfter gespeicherter Befehlsfolge. Messungen umfassen Rathaus-HP, verbleibende Verteidigungen, Ballons und deren HP, Warden-Abdeckung, gegnerische Einheiten, ungenutzte Karten, Zeitlimit und geometrische Zauberabdeckung beim Setzen. Die Zauberradien sind die bereits vorhandenen taktischen Schätzwerte; Abdeckung bei Auslösung ist nicht gleich tatsächlicher Effekt. Flags sind Symptome und keine kausalen Erklärungen.

Entscheidung nach dem Benchmark: Wenn selbst privilegierte Kandidaten nicht regelmäßig Triple erzielen, zuerst Eröffnungsqualität, Lalo-Einstieg, Gruppierung und Zaubereinsatz anhand gemessener Fehlermuster verbessern. Wenn privilegierte Kandidaten gut sind, können deren bestätigte Befehlsfolgen als private Trainingsbeispiele dienen; dann getrennt öffentliche Beobachtungs- und Entscheidungsqualität verbessern. Keine Validierungs- oder Testbasen zur Elite-Auswahl verwenden.

## Abgrenzung und offene Aufgaben

1. Native Reproduzierbarkeit und Laufzeit messen, insbesondere spät im Kampf und mit repräsentativem Befehlspräfix.
2. Prüfen, wie häufig private Auswertung und öffentliche Layout-Hypothese abweichen; anschließend mehrere plausible Hypothesen und sichtbare Gegner unterstützen.
3. Budget, Horizont und Bewertungsfunktion erst mit realen Messdaten kalibrieren. Für reproduzierbare Vergleiche die Codespace-Engine-Version und Laufzeit festhalten.
4. Trajektorien später optional in weitere Trainingsläufe integrieren; Speicherkosten je Angriff messen und Grenzen festlegen.
5. Erst danach Bildschirm-/Video-Provider, Zustandsschätzung und echte rollierende Anpassung an beobachtete Abweichungen bauen. Ein World Model ist erst bei einem nachgewiesenen Geschwindigkeitsproblem sinnvoll.
6. Base20/Base21 bleiben bis zur abschließenden, getrennten Evaluation vollständig unbenutzt.

Lokaler Teststand: 33 Tests und 6 bisherige Multi2-/Multi3-Tests bestanden in einer lokalen Python-Umgebung. Die Tests verwenden echte vorhandene Layout-/Armeedaten und synthetische Kampf-Fixtures; sie belegen die Kontrolllogik, nicht die tatsächliche Lalo-Leistung oder native Reproduzierbarkeit.

### Koordination und Schutz der Hauptarmee (privilegierter Paarvergleich)

`strength01`: 96 vollständige Angriffe, kein Triple. Alle 96 verlieren die
Ballons bei verbleibenden Verteidigungen; nur fünf erreichen das Zeitlimit.
Der alte Warden-Indikator zählt auch Ballons vor dem Warden-Einsatz, nicht
nur nach seinem Verlust. `balloons_after_warden_loss` trennt diese Fälle.

`training/protection_probe.py` vergleicht dieselben Startparameter ohne
Elite-Selektion (Generation 0) mit und ohne das Paket `protection`:
Warden nach mindestens zwei Squads priorisieren (frühestens 2,4 Sekunden
nach Beginn der Hauptwelle); bei niedriger Gesundheit des Wardens oder
mehrerer Ballons im geschätzten Schutzradius und bedrohlichen Verteidigungen
Tome/Freeze vor der nächsten planmäßigen Aktion prüfen. Die Grenze 55 %,
der Radius 9 und die Bedrohungsreichweite sind heuristisch, keine exakten
Effektmodelle. Das Paket ist standardmäßig deaktiviert. Es wird hier nur
mit voller Simulationsinformation auf Trainingsbasen evaluiert.

```bash
python training/protection_probe.py --batch 12 --seed 301 \
  --out results/training/strength/protection01
```

Entscheidung: Sternzahl, Triple-Rate und paarweise Siege vor Zerstörung
priorisieren. Bei Verbesserung das Paket auf weiteren Trainingsbasen
bestätigen und erst anschließend Einzelbeiträge trennen bzw. öffentliche
Beobachtung testen. Ohne Verbesserung die Hauptwelle und Zielpfade
überarbeiten, nicht blind weitere Schutzschwellen optimieren. Replays werden
wie im Strength-Benchmark auf identische Endwerte geprüft.

### Gefahrenbewusste Einstiegsauswahl

`protection01` (48 Paare): 15 Siege, 10 Niederlagen, 23 Gleichstände,
+0,021 Sterne und +0,458 Prozentpunkte Zerstörung im Mittel; keine Triples.
In beiden Armen verlieren alle 48 Angriffe die Ballons vor dem Ende der
Verteidigungen. Die Schutzvariante bleibt deshalb optional; keine Kombination
mit der nächsten Variante ohne separaten Vergleich.

`route` ersetzt ausschließlich die Rangfolge der Einstiegspunkte nach der
Heldenphase. Sie schätzt die nächsten acht Verteidigungsziele geometrisch,
bewertet Luftschaden entlang der Wege (Reichweite, Mindestreichweite,
Flächenschaden, Gegenwind), entfernt hypothetisch abgearbeitete Ziele und
bestraft fehlenden Fortschritt zum noch stehenden Rathaus. Die Gewichte und
Schussbelastung sind ausdrücklich Heuristiken, keine native Schadensprognose.
Der Warden bleibt Teil der normalen Lalo-Hauptarmee. Der Vergleich evaluiert
keine Kombination mit `protection` und lässt die öffentliche Planung unverändert.

```bash
python training/protection_probe.py --variant route --batch 12 --seed 301 \
  --out results/training/strength/route01
```

`entry_changed` zeigt, ob die neue Rangfolge tatsächlich den Einstieg verändert.
Sterne und Triples sind vorrangig; bei ausbleibendem Fortschritt muss die
Struktur der Truppeneinsätze bzw. die Suche nach vollständigen Angriffen
überarbeitet werden, nicht lediglich das Routengewicht.

### Suche nach vollständigen Angriffen

`route01` (48 Paare): 22 Siege, 21 Niederlagen, 5 Gleichstände; Sterne
1,375 → 1,542, Angriffe mit mindestens zwei Sternen 19 → 26, Zerstörung
67,27 → 65,88 %. Keine Triples. In allen Varianten gehen die Ballons vor dem
Ende der Verteidigungen verloren. Beide Einstiegsheuristiken bleiben als
Kandidaten, keine globale Umstellung.

`training/attack_search.py` sucht ausschließlich auf Trainingsbasen mit
vollständiger Simulationsinformation nach erfolgreichen ganzen Angriffen:

1. Zwei bestehende Controller, jeweils mit altem und neuem Einstiegsranking.
2. Für ausgewählte Eröffnungsfamilien sämtliche vorhandenen Absetzsektoren
   explizit simulieren. Ein Eliteplatz berücksichtigt gezielt die gemessene
   Heldenphase (Rathaus-HP, verbleibende Luftbedrohung, gegnerische Helden).
3. Sechs strukturelle Formationen mit 6–14 initialen Squads, engerem
   Center-out-Absetzen, Warden bei der Ballonwelle und unterschiedlichen
   Reserve-Einsätzen testen. Die Armee und native Regeln bleiben unverändert.
4. Erfolgversprechende vollständige Parameterkombinationen mutieren; alle
   Ergebnisse nach tatsächlichen Sternen/Zerstörung bewerten. Beste Replays
   sowie unterschiedliche fehlerfreie 3-Sterne-Angriffe exakt nachspielen.

```bash
python training/attack_search.py --bases Base07 Base10 --batch 12 \
  --entry-elites 3 --formation-elites 4 --refine 48 --seed 301 \
  --out results/training/strength/search01
```

Maximal je Basis 48 Startkandidaten + 3 × Anzahl der Absetzsektoren +
24 Formationen + 48 Verfeinerungen (bei 24 Sektoren bis zu 192); keine
Auswertung von Validierungs-/Testbasen. `games.json` wird nach jeder Phase
aktualisiert. Ergebnisse sind eine optimistische Trainingssuche, keine
Messung realistischer öffentlicher Planung und kein fairer Vergleich mit
einem kleineren Suchbudget. Erfolgsquote aller Versuche und verifizierte
Triples getrennt berichten; die vorhandene öffentliche Planung bleibt unverändert.

### Lokale Optimierung vollständiger Befehlsfolgen

`search01`: 384 vollständige Angriffe, 188 mit mindestens zwei Sternen,
keine Triples. Formation: Base07 81,08 % / 12 von 24 Zweisterner,
Base10 70,25 % / 24 von 24 Zweisterner. Beste Einzelangriffe 97 % und 86 %.
Die Formationen werden an vorselektierten Eröffnungen getestet; die Werte
sind keine kausale Schätzung gegenüber dem unselektierten Startfeld.

`training/replay_search.py` nimmt die besten unterschiedlichen gespeicherten
vollständigen Angriffe aus `search01`, verifiziert den Original-Score und
optimiert einzelne konkrete Befehle statt Controller-Parameter:

- Restgebäude aus dem tatsächlichen privaten Endzustand zur Auswahl von
  alternativen Absetzfeldern für späte Ballons und Aufräumtruppen nutzen.
- Einzelne Truppen- oder Zauberpositionen lokal ändern.
- Einzelne Befehle in angrenzenden Wartezeiten verschieben; die Zeitpunkte
  aller anderen Befehle bleiben dabei unverändert. Unzulässige Karten/
  Platzierungen werden nicht als erfolgreiche Kandidaten akzeptiert.
- Die Originalangriffe bleiben in der Elitemenge; nur vollständig gültige
  Nachläufe mit tatsächlich ausgeführten Befehlen können hinzukommen.
  Beste Aufnahme und verschiedene Triples werden nochmals exakt verifiziert.

```bash
python training/replay_search.py --run results/training/strength/search01 \
  --bases Base07 Base10 --parents 4 --budget 120 --seed 401 \
  --out results/training/strength/replay01
```

Bis zu 4 Original-Nachläufe und 120 neue Simulationsversuche je Basis plus
Replay-Verifikation. Nur Training, ausschließlich dieselbe Engine-Version,
keine öffentlichen Pläne. Restgebäude und Eltern-/Kindresultate werden
mitgeschrieben. Das Verfahren ist eine lokale Suche, keine Garantie für
Triples. Beste Ergebnisse sind optimistische Offline-Trainingsbeispiele.

### Reproduzierbare Triple-Beispiele und Familienvielfalt

`replay01` (Engine-Nachläufe Base07/Base10): 105 verschiedene, exakt
verifizierte Triples unter 240 lokalen Versuchen (43,75 %). Base07 77/120,
Base10 28/120; beide 100 %, alle Versuche gültig. Der erste Triple gelang
bereits beim vierten bzw. siebten Versuch durch die zielgerichtete
Umplatzierung eines Ballon-Squads auf eine Restverteidigung. Die Resultate
sind auf zwei vorselektierte Trainingsbasen bedingt, keine öffentliche
Triple-Rate und keine 105 unabhängigen Angriffsideen.

`replay_search.py --balanced` verwendet die Hälfte der Versuche weiterhin
auf globale Eliten und die andere Hälfte auf unterschiedliche ursprüngliche
Angriffsfamilien. `--verify-per-root 3` begrenzt nur die teuren abschließenden
Replay-Prüfungen je Ausgangsangriff, nicht die Zahl der Versuche oder erfassten
Triples. Beobachtete und verifizierte Triples getrennt berichten.

`teacher_corpus.py` kann auch die älteren `replay01`-Ergebnisse einlesen. Es
rekonstruiert die ursprüngliche Elternlinie, zählt erste Triple-Vorfahren,
prüft die gespeicherten verifizierten Ergebnisdateien, gruppiert konservativ
nach Drachenfürst-/Königin-/Hund-Einstieg des ursprünglichen Angriffs und
dedupliziert Befehlsfolgen. Maximal drei Beispiele pro Familie und zwölf pro
Basis verhindern starke Übergewichtung vieler lokaler Varianten. Alle
exportierten Beispiele bleiben explizit privilegierte Aktionslabels ohne
Zustandsdaten, noch kein öffentliches Beobachtungs-Trainingsset. Ein späterer
Schritt muss die Befehle mit ausschließlich öffentlichen Beobachtungen koppeln.

```bash
python training/attack_search.py --bases Base04 Base12 --batch 8 \
  --entry-elites 2 --formation-elites 3 --refine 24 --seed 301 \
  --out results/training/strength/search02
python training/replay_search.py --run results/training/strength/search02 \
  --bases Base04 Base12 --parents 4 --budget 80 --seed 401 \
  --balanced --verify-per-root 3 --out results/training/strength/replay02
python training/teacher_corpus.py --runs results/training/strength/replay01 \
  results/training/strength/replay02 --out results/training/strength/corpus02
```

Die zwei zusätzlichen Basen sind vorab ausgewählte Trainingsbasen; keine
Validierungs- oder Testbasen. Die Entscheidung für weiteres Lernen erfolgt
anhand der Anzahl erfolgreicher Basen und unterschiedlicher Familien statt
der Anzahl minimaler Varianten. `teacher_corpus.py` prüft die gespeicherten
Nachlaufdateien auf Konsistenz, startet aber nicht erneut den nativen Replay.

In `replay01` wurden einige spezielle Verteidigungen (u. a. Spiky Tower,
Multi Archer Tower und Crafting Station) wegen fehlender DPS-Profile als
Aufräumziele klassifiziert. Die Restgebäude-Suche berücksichtigt jetzt
zusätzlich die bestehende `EXTRA`-Liste des Taktikcontrollers.

### Fortsetzung bei knappen Fehlschlägen

`corpus01`: die 105 Triples aus `replay01` stammen aus genau zwei
ursprünglichen Familien, je eine auf Base07 und Base10. Der konservative
Export enthält sechs Beispiele. `search02`/`replay02`: Base04 90 → 99 %,
Base12 88 → 96 %, keine Triples in 160 weiteren lokalen Versuchen. Auf
Base04 bleibt ein Firecracker Tower mit 10,25 % HP; auf Base12 vier Gebäude,
darunter ein fast zerstörter Firespitter (0,81 % HP).

`replay_search.py --continue-from` lädt die ursprünglichen Eltern UND alle
vorherigen Versuche, behält die Abstammung unverändert und setzt neue
Versuchs-IDs dahinter. Die besten vorherigen Angriffe werden vor der
Fortsetzung erneut exakt geprüft. Im `--finish`-Modus dienen verbleibende
Verteidigungs-HP und Gesamtgebäude-HP bei gleicher Sternzahl und Zerstörung
als zusätzliche Rangfolge; ein Triple steht immer vor jedem Zweisterner.
Gezielte Kombinationen zweier Reserve-Einsätze, Freeze plus Ballons,
Aufräumtruppen plus Verteidigungsziel, nahegelegene Absetzfelder und
gegebenenfalls bisher ungenutzte Karten werden in der Engine erprobt.
Das Einfügen einer ungenutzten Karte verschiebt folgende Befehle um eine
Aktionsdauer; die übrigen Positions- und lokalen Timing-Varianten behalten
ihre bisherigen Garantien. Kein neues Training auf Test-/Validierungsbasen.

```bash
python training/replay_search.py --continue-from results/training/strength/replay02 \
  --bases Base04 Base12 --parents 2 --budget 96 --seed 402 --finish \
  --verify-per-root 3 --out results/training/strength/replay03
```

192 zusätzliche Versuche, keine erneute Startkandidatensuche. Alte und neue
Versuche bleiben gemeinsam auswertbar. `teacher_corpus.py` kann anschließend
`replay01` und `replay03` einlesen; `replay02` ist bereits in `replay03`
enthalten. Die erfolgreiche Familienzahl bleibt die wichtigste Kennzahl.

### Erfolgreiche Lehreraktionen mit öffentlichen Beobachtungen koppeln

`replay03`: beide neuen Trainingsbasen erreichen 3 Sterne / 100 %. Base04
57/96 beobachtete Triples, Base12 19/96; je drei unterschiedliche Replays
wurden nach dem bewusst gesetzten Verifikationslimit exakt geprüft. Damit
111 verifizierte Beispiele über vier Layouts, jeweils nur eine erfolgreiche
ursprüngliche Elternlinie pro Basis. Die Zahl der beobachteten Triples ist
nicht mit der Zahl re-verifizierter Befehlsfolgen gleichzusetzen.

`training/teacher_observations.py` materialisiert den ersten technischen
Beobachtungs-/Aktionsdatensatz. Es spielt jeden kuratierten Lehrerangriff
vollständig nach und schreibt vor jeder Aktion den Zustand vom öffentlichen
`EngineStateProvider` als whitelisted, gzip-komprimierte JSONL-Paare:

- Sichtbare Gebäude/Einheiten, gerundete HP-Balken, lokale Track-IDs,
  beobachtete Bewegung, sichtbarer Spielstand und eigene Kartenbestände.
- Statische sichtbare Gebäudegeometrie und erlaubte Absetzfelder aus der
  **separat rekonstruierten öffentlichen Hypothese**, nicht der tatsächlichen
  privaten Simulationsszene; kein tatsächlicher Legalitätsmasken-Input.
- Vergangene eigene Befehle, danach das getrennte nächste Aktionslabel.
  Ein nach öffentlicher Maske unzulässiges Lehrerlabel wird nicht exportiert
  (aber der Originalangriff für die Verifikation vollständig nachgespielt).
- Keine nativen Instanz-IDs, exakte Lebenspunkte/Levels, Ziel-IDs, verdeckte
  Fallen oder Teslas vor Beobachtungsbeleg, keine privaten Zauberzonen.
  Sichtbare Gegner und Tesla-Reveal nur mit bestehender Viewer-Evidenz.
- Provenienz, Basis, Familie und Endergebnis stehen separat im Manifest.
  Eine Episode wird erst nach gleicher Sternzahl, Zerstörung und gleichem
  Endtick sowie ohne Zurückweisungen übernommen. Keine Testbasen.

```bash
python training/teacher_corpus.py --runs results/training/strength/replay01 \
  results/training/strength/replay03 --out results/training/strength/corpus04
python training/teacher_observations.py --corpus results/training/strength/corpus04 \
  --out results/training/strength/public_teacher01 --visible-combat
```

Das Ergebnis ist ein idealisierter Screen-Proxy (kein Kamerabild, keine
reale Bild-Erkennungsqualität). Die Lehrerlabels stammen weiterhin aus
privilegierter Suche und können auf öffentlichen Zuständen mehrdeutig sein.
Noch kein generalisierendes Netz trainieren: erst die technische Pipeline
prüfen, die Anzahl tatsächlich exportierter Beispiele und maskierter Labels
berichten, danach weitere Trainingsfamilien und eine echte, nach Layout
getrennte Evaluation der reaktiven Policy aufbauen.

### Hauptwelle statt weiterer Schlussphasen-Optimierung

Der native Export `public_teacher01` bestätigt alle 12 Triple-Episoden und
2.323 Beobachtungs-/Aktionspaare, davon 1.723 Warteaktionen und 600 aktive
Befehle; kein durch die öffentliche Maske ausgeschlossenes Label.

`replay04` (vier weitere Trainingsbasen, je 144 lokale Versuche):
Base05 bereits 100 % im Ausgangsangriff, 57 beobachtete Triples, drei
verifiziert; Base08 90 → 93 %, Base11 77 → 80 %, Base15 79 → 81 %.
Auf den letzten beiden bleiben zahlreiche intakte Verteidigungen; eine
weitere ausschließlich auf Restgebäude gerichtete Suche ist deshalb nicht
die erste Wahl. Fünf von acht untersuchten Trainingslayouts haben
mindestens einen verifizierten Triple, insgesamt 114 verifizierte Varianten.

`attack_search.py --wave-from` bildet neue vollständige Angriffe aus
unterschiedlichen bestehenden Eröffnungs-/Einstiegsfamilien. Es wiederholt
die Originale mit exakt gleicher Befehlsfolge und gleichem Ergebnis; danach
testet es zwei koordinierte Varianten (`wave_gap` 0,55 bzw. 1,1 Sekunden).
Zuerst zwei Ballongruppen nah am Einstieg, dann der Warden an der beobachteten
Ballongruppe; danach dürfen Unterstützung und Zauber die weitere initiale
Welle unterbrechen. Die weiteren initialen Ballongruppen werden von der
Mitte aus mit Mindestabstand zwischen den Befehlen eingesetzt. Der übrige
taktische Controller bleibt unverändert. Der Versuch testet die Kombination
aus Formation, Priorisierung und Kadenz, nicht deren isolierte Wirkungen.
Die Werte sind Suchparameter, keine optimierten Spielkonstanten.

```bash
python training/attack_search.py --wave-from results/training/strength/search03 \
  --bases Base08 Base11 Base15 --wave-parents 12 --seed 501 \
  --out results/training/strength/search04
```

108 vollständige Simulationen bei zwölf verfügbaren Eltern pro Basis.
Die bisherigen Kandidaten verbleiben als Baselines und können zusammen
mit den neuen Varianten anschließend in die Replay-Suche einfließen.
`wave_pairs.json` berichtet die gepaarten Ergebnisse; unzulässige Befehle
werden getrennt ausgewiesen. Keine Änderung der öffentlichen Planung,
keine Test-/Validierungsbasen. Die lokale Fixture prüft Reihenfolge und
gültige Befehle, ist jedoch kein Nachweis besserer Angriffsstärke.

### Systematische Suche nach starken Eröffnungen

`search04`: alle 108 vollständigen Abläufe gültig, keine Triples.
Gegen dieselben 36 Ausgangspläne gewinnen die koordinierten Varianten
12/72, verlieren 58/72 und sind in zwei Fällen gleichauf. Mittelwert
der Zerstörung: Baseline 70,97 %, 0,55 s 66,72 %, 1,1 s 66,97 %.
Die koordinierte Ballonwelle bleibt ausschließlich eine optionale
Suchvariante; nicht in öffentliche Planung übernehmen. Die Kombination
aus Kadenz, Formation und Priorisierung wurde geprüft, nicht die
isolierten Einzelursachen.

`attack_search.py --opening-from` übernimmt je Taktik den besten gültigen
vollständigen Ausgangsangriff und bestätigt ihn erneut. Für die Eröffnung
prüft es alle vorhandenen Linien mit bis zu fünf Timing-Profilen
(ursprünglich, früher Königinnen-Einsatz, längerer Zielkorridor,
spätere Erdbeben bei 5,5 bzw. 7 s). Das sind bewusst Suchparameter, keine
bereits optimierten Zeiten. Jeder Kurzlauf verwendet exakt den
privilegierten Controller des vollständigen Angriffs und endet unmittelbar
vor dem ersten Eishund-Einsatz. Es fließen drei unterschiedliche
Rangfolgen in die Auswahl ein: verbleibende Luftbedrohung, Rathaus-HP
und überlebende eigene Eröffnungshelden (einschließlich HP). Die
Rangfolgen berücksichtigen zusätzlich gegnerische Helden und weitere
gemessene Zustandsmerkmale. Je Taktik werden unterschiedliche Linien
ausgewählt; jede wird mit dem früheren Einstieg und zwei reaktiven
geometrischen Einstiegsheuristiken vollständig simuliert. Nur
tatsächliche vollständige Ergebnisse bestimmen die beste Strategie.
Die Eröffnung und der Befehlspräfix müssen exakt zur Kurzsimulation
passen. Die native Engine muss die Wirksamkeit noch bestätigen.

```bash
python training/attack_search.py --opening-from results/training/strength/search03 \
  --bases Base08 Base11 Base15 --opening-keep 6 --seed 601 \
  --out results/training/strength/search05
```

Je Basis bis zu 240 Kurzläufe (24 Linien × 5 Profile × 2 Taktiken)
und 38 vollständige Angriffe (zwei Baselines und 36 neue Kombinationen);
identische Parameter werden übersprungen.
Die ursprüngliche Ballonsteuerung bleibt unverändert, auch die
Erdbebenzeit ohne ausdrücklichen Suchparameter. Nur Trainingsbasen,
keine Nutzung dieser privilegierten Auswertung zur öffentlichen Planung.

### Zustandsabhängige Zauberoptimierung im privaten Replay

`search05`: 720 gültige Kurzläufe, 108 neue vollständige Angriffe plus
sechs Baselines, keine neuen Triples. Beste neue Zweisterner:
Base08 78 %, Base11 79 %, Base15 77 %. Die besten zuvor optimierten
Replays aus `replay04` bleiben mit 93/80/81 % überlegen. Die
Eröffnungsrangfolge war in diesen getesteten Kombinationen kein
hinreichender Prädiktor für einen erfolgreichen Gesamtangriff.

`replay_search.py --combat` setzt deshalb auf bereits bessere vollständige
Angriffe und optimiert gezielt Frost-/Eile-Platzierungen. Während einer
erneuten nativen Simulation werden für den jeweiligen Befehl alle
50 × 50 Feldzentren geometrisch gewichtet:

- Frost: nur lebende Luftverteidigungen, welche die aktuell lebenden
  Ballons laut vorhandenen Reichweitenprofilen bedrohen. Gewichtet nach
  Luftbedrohung und Anteil tatsächlich exponierter Ballons.
- Eile: Anzahl aktuell lebender Ballons im bestehenden geschätzten
  Wirkungsradius.
- Nur Kandidaten mit höherem geometrischem Score als der alte Zielpunkt
  werden vorgeschlagen. Kein Anspruch auf exakte native Zauberwirkung.
- Einzelne Zauber, alle Frostzauber, alle Eilezauber oder beide zusammen.
  Folgende Vorschläge beziehen sich auf den bereits veränderten Zustand.
  Die Kartenauswahl und Zeitpunkte des Plans bleiben erhalten, soweit
  der veränderte Angriff nicht früher endet oder ungültig wird.

Zwei Drittel des neuen Budgets gehen an diese zustandsabhängigen
Varianten, ein Drittel an die bestehende lokale Suche. Vollständige
native Resultate entscheiden weiterhin über die Aufnahme in die Elite;
keine Verbesserung wird aus dem geometrischen Score allein abgeleitet.
Die Zusammenfassung trennt geänderte, gültige und unterschiedliche
Befehlsfolgen sowie Gewinn/Niederlage gegenüber dem jeweiligen Elternteil
je Modus. Ungenaue oder fehlende Reichweitenprofile sind eine Grenze
der Kandidatenvorschläge; die Simulation bleibt die Referenz.

```bash
python training/replay_search.py --continue-from results/training/strength/replay04 \
  --bases Base08 Base11 Base15 --parents 4 --budget 120 --combat --finish \
  --balanced --verify-per-root 3 --seed 404 --out results/training/strength/replay05
```

Der beste vorherige Angriff und die Abstammung bleiben erhalten.
Die Suche nutzt vollständige Simulationsinformation ausschließlich zur
Offline-Erzeugung besserer Trainingsbeispiele, nicht zum öffentlichen
Controller. Kein Einsatz auf Test-/Validierungsbasen.
