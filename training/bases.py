#!/usr/bin/env python3
# bases.py - Auf welchen Basen übt die KI, und auf welchen wird sie geprüft?
#
# WARUM VIELE BASEN? Übt die KI nur auf einer, lernt sie diese auswendig ("Königin immer auf Feld 48/8").
# So geschehen am 22.12.: 45 % 3-Sterne-Angriffe auf der Trainingsbasis, aber auf Base01 kein Fortschritt.
# Muss sie viele verschiedene Basen schlagen, hilft Auswendiglernen nicht mehr. Dann lohnt es sich,
# hinzuschauen: Wo steht die Luftabwehr, wo ist die schwache Seite?
#
# WOHER KOMMEN SIE?
#   - eigene Basen aus data/bases/ (aus dem Layout-Editor)
#   - Dörfer, die mit der Engine geliefert werden (examples/villages). Alle werden als Rathaus 19 auf
#     höchstem Level gespielt. Ältere Dörfer haben etwas weniger Gebäude und sind dadurch leichter.
#   - Jede Basis gibt es in 8 Lagen: 4x gedreht, dazu jeweils gespiegelt. Für die KI ist das jedes Mal
#     eine andere Aufgabe, für uns kostet es nichts.
#
# EIGENE BASIS DAZU? Datei nach data/bases/ legen und unten in TRAINING eintragen.

import contextlib
import copy
import io

from check_env import prepare
from engine_live import ENGINE_DIR
from lalo_env import LaloEnv

VIDEO = "bases/meine_basis_video.json"            # die Basis aus Antons Video, darauf lernte learn.py
TRAINING = {
    "Video": VIDEO,
    "Base03": "bases/Base03.json",
    "RH16": "th16-52fb465a38439851",
    "RH17": "th17-76f4e8ad7e7993e8",
    "RH18a": "th18-9117ac9f11d4cb08",
    "RH18b": "th18-f3b402dc5280b013",
    "RH19": "th19-2f03efe41b696c5f",
}
# Auf diesen Basen wird NIE gelernt. Nur so zeigen sie ehrlich, was die KI bei fremden Basen kann.
TEST = {
    "Base01": "bases/base01.json",
    "RH19 Test": "th19-7def0011b94c5d93",
}
TURNS = 8


class BaseBook:
    """Baut Basen beim ersten Gebrauch auf und merkt sie sich."""

    def __init__(self, engine, sources=None, cache_limit=None):
        self.engine = engine
        self.ready = {}
        self.sources = sources if sources is not None else {**TRAINING, **TEST}
        self.cache_limit = cache_limit

    def env(self, name, turn=0):
        """Eine frische Umgebung für eine Basis in einer der 8 Lagen."""
        if (name, turn) not in self.ready:
            source = self.sources[name]
            defense = "defenses/defense_video.json" if source == VIDEO else None
            path = source if source.endswith(".json") else ENGINE_DIR / "examples/villages" / f"{source}.json"
            with contextlib.redirect_stdout(io.StringIO()):       # die Hinweise stehen schon in check_env.py
                setup, _ = prepare(self.engine, path, defense, turn)
            if self.cache_limit and len(self.ready) >= self.cache_limit:
                del self.ready[next(iter(self.ready))]
            self.ready[name, turn] = LaloEnv(self.engine, setup)
        # Die Kopie teilt sich die großen Karten mit dem Original, hat aber ihren eigenen Kampf.
        # So können mehrere Kämpfe auf derselben Basis gleichzeitig laufen.
        return copy.copy(self.ready[name, turn])
