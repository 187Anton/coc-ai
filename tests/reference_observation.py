"""Frozen copies of the observation code before the performance changes.

The differential tests compare the optimized implementations with these
copies. Do not edit them except to follow renamed imports.
"""
import numpy as np

import support  # noqa: F401  (sets the import paths)
from base_map import BUILDING_ID_OFFSET, center
from game_state import (BattleEvent, BuildingState, EngineStateProvider, GameState, HeroState,
                        SpellState, UnitState, ArmyState, _health)
from lalo_env import (CELLS, MAP_SIZE, PLACE_TICKS, SPELL_MEMORY, STAR_REWARD, TESLA_REVEAL_TILES,
                      LaloEnv, clock)
from observe_plans import PublicView


class ReferenceProvider(EngineStateProvider):
    def observe(self) -> GameState:
        raw = self._battle.state
        tick = raw["tick"]
        if self._last is not None and tick < self._last.tick:
            raise ValueError("Use a fresh provider after restarting a battle")
        if self._last is not None and tick > self._last.tick:
            self._previous = self._last
        prev = self._previous
        old_units = {u.id: u for u in prev.units} if prev else {}
        old_buildings = {b.id: b for b in prev.buildings} if prev else {}
        events, units, buildings = [], [], []
        for native, fields in self._items:
            _, hp, maximum = raw.get("buildings", {}).get(native, (None, None, None))
            b = BuildingState(**fields, **_health(hp, maximum, self._private))
            buildings.append(b)
            if hp == 0 and b.id in old_buildings and old_buildings[b.id].hp != 0 and old_buildings[b.id].hp_fraction is not None:
                events.append(BattleEvent(tick, "destroyed", b.id))
        if self._visible_combat and not self._private:
            for native, x, y in raw.get("viewer_tesla_beams", ()):
                if not (0 <= x < 50 and 0 <= y < 50):
                    continue
                if native not in self._revealed:
                    # Use ONLY the rendered beam origin; IDs are allocated at reveal.
                    self._revealed[native] = BuildingState(id=len(self._items)+len(self._revealed)+1,
                        name="Hidden Tesla", x=x, y=y, visible=True)
            for native, item in self._revealed.items():
                if item.id not in old_buildings:
                    events.append(BattleEvent(tick, "revealed", item.id))
                _, hp, maximum = raw.get("buildings", {}).get(native, (None, None, None))
                b = BuildingState(id=item.id, name=item.name, x=item.x, y=item.y,
                                  visible=True, **_health(hp, maximum, False))
                # After reveal, retain an observed destruction even if row disappears.
                if hp is None and b.id in old_buildings and old_buildings[b.id].hp == 0:
                    b = old_buildings[b.id]
                buildings.append(b)
        visible_actors = set(raw.get("viewer_actor_ids", ())) if self._visible_combat else set()
        for actor in raw.get("actors", ()):
            team = actor.get("team")
            display_visible = team == 0 or (team == 1 and actor["id"] in visible_actors
                                              and actor.get("visible") is not False)
            if not self._private and not display_visible:
                continue
            identity = actor["id"]
            x, y = actor["x"], actor["y"]
            if not self._private:
                identity = self._ids.setdefault(identity, -1 - len(self._ids))
                x, y = round(x * 8) / 8, round(y * 8) / 8
            old = old_units.get(identity)
            vx = vy = None
            target = actor.get("target") if self._private else None
            if target == -1:
                target = None
            if old and actor["data_id"] == old.data_id:
                dt = (tick - prev.tick) * .016
                vx, vy = (x - old.x) / dt, (y - old.y) / dt
                if old.target_id is not None and target is not None and old.target_id != target:
                    events.append(BattleEvent(tick, "retarget", identity, target))
            cls = HeroState if 28_000_000 <= actor["data_id"] < 29_000_000 else UnitState
            hp, maximum = actor.get("hp"), actor.get("max_hp")
            # replay_worker.c prints buildings in HP, actors in hundredths of HP.
            units.append(cls(identity, actor["data_id"], team, x, y,
                             target_id=target, vx=vx, vy=vy, visible=True if display_visible else None,
                             **_health(hp / 100 if hp is not None and hp >= 0 else None,
                                       maximum / 100 if maximum and maximum > 0 else None,
                                       self._private)))
        spells = None
        if self._private and "spell_zones" in raw:
            spells = tuple(SpellState(i, data, x / 512, y / 512, radius / 512, bool(applied))
                           for i, data, x, y, radius, applied in raw["spell_zones"])
        remaining = getattr(getattr(self._battle, "orders", None), "remaining", None)
        army = ArmyState(tuple((k, s, n) for (k, s), n in remaining.items()) if remaining is not None else None)
        self._last = GameState(tick, tuple(units), tuple(buildings), raw.get("stars"),
                               raw.get("destruction"), raw.get("finished"), army, spells,
                               tuple(events), "engine", self._private)
        return self._last


class ReferenceEnv(LaloEnv):
    def reset(self):
        """Start a new battle and return the first observation."""
        self.close()
        self.battle = self.engine.battle(self.setup)
        self.battle.capture_projectiles = getattr(self, "capture_visible_combat", False)
        try:
            self.battle.__enter__()
            # The start response is incomplete, so observe tick 0 again in full.
            self.battle.step_to(0)
        except BaseException:
            self.battle = None
            raise
        self.done = False
        self.actions = []                 # sufficient to replay the battle exactly
        self.spell_log = []               # (tick, spell, x, y)
        self.last_deploy = 0
        self.last_action = (0, None)      # (tick, card) of the last action other than waiting
        self.rejected = []
        self.max_hp = {}                  # highest observed health per hero
        self.seen_tesla = np.zeros(len(self.buildings), dtype=bool)
        return self._observe()

    def step(self, action, *, skipped_placement=False):
        """Execute one action. skipped_placement waits exactly PLACE_TICKS in place of an illegal
        placement, so an offline transfer keeps the timing of the remaining commands.
        """
        if self.done:
            raise RuntimeError("The battle is over, call reset() first")
        card_number, cell = int(action[0]), int(action[1])
        if not self.card_mask()[card_number] or not self.cell_mask(card_number)[cell]:
            raise ValueError(f"Illegal action: {self.cards[card_number]['name']} on cell {cell % 50, cell // 50}")
        card, before = self.cards[card_number], self.battle.state
        if skipped_placement and card_number != 0:
            raise ValueError("skipped_placement requires the short-wait card")
        if card["kind"] == "wait":
            duration = PLACE_TICKS if skipped_placement else card["source"]
        else:
            duration = PLACE_TICKS
            if card["kind"] == "hero_ability":
                self.battle.ability(card["source"])
            else:
                x, y = cell % MAP_SIZE, cell // MAP_SIZE
                self.battle.deploy(card["kind"], card["source"], x, y)
                if card["kind"] == "spell":
                    self.spell_log.append((self.battle.tick, card["source"], x, y))
                else:
                    self.last_deploy = self.battle.tick
        self.actions.append((card_number, cell))
        if card["kind"] != "wait":
            self.last_action = (self.battle.tick, card_number)
        state = self.battle.step_to(self.battle.tick + duration)
        if state["rejected"] and card["kind"] != "hero":
            # The engine also rejects heroes that move off the exact cell in the next tick, so
            # rejected heroes are not counted.
            self.rejected.append(card["name"])
        # Privileged full-horizon evaluation can disable the heuristic
        # early stop. Active effects may still change the native score
        # after the final attacker disappears.
        self.done = self.battle.finished() or (not getattr(self, "full_horizon", False)
                                               and self._nothing_left())
        reward = (state["destruction"] - before["destruction"]) / 100 + STAR_REWARD * (state["stars"] - before["stars"])
        info = {"tick": self.battle.tick, "stars": state["stars"], "destruction": state["destruction"]}
        return self._observe(), reward, self.done, info

    def _observe(self):
        """Return the observation.

        "map": layers of 50 x 50 cells, named in self.channels
        "numbers": time, destruction, stars, remaining cards, hero health, last own card and
                   the clock since then"""
        state = self.battle.state
        actors = [actor for actor in state["actors"] if actor["hp"] > 0]
        own = [actor for actor in actors if actor["team"] == 0]
        health = np.array([self._health(state, native_id) for native_id in self.native_ids], dtype=np.float32)
        # Hidden Teslas appear once they would have been revealed.
        visible = ~self.is_tesla | self.seen_tesla | (health < 1)
        if own:
            positions = np.array([(actor["x"], actor["y"]) for actor in own])
            for number in np.flatnonzero(~visible):
                nearest = np.hypot(*(positions - self.centers[number]).T).min()
                visible[number] = nearest <= TESLA_REVEAL_TILES
        self.seen_tesla |= self.is_tesla & visible
        health = health * visible
        alive = (health > 0).astype(np.float32)

        maps = np.zeros((len(self.channels), MAP_SIZE, MAP_SIZE), dtype=np.float32)
        maps[0] = np.tensordot(health, self.footprint, axes=1)
        maps[1] = np.tensordot(alive * self.value, self.footprint, axes=1)
        maps[2] = np.tensordot(alive, self.air_cover, axes=1)
        maps[3] = np.tensordot(alive, self.ground_cover, axes=1)
        maps[4] = self.walls
        maps[5] = self.deploy_cells.reshape(MAP_SIZE, MAP_SIZE)
        for actor in actors:
            x, y = min(49, max(0, int(actor["x"]))), min(49, max(0, int(actor["y"])))
            channel = 8 if actor["team"] != 0 else 6 if actor["data_id"] in self.flying else 7
            maps[channel, y, x] += actor["hp"] / 5000              # scale to roughly 1
        for tick, source, x, y in self.spell_log:
            strength = 1 - (state["tick"] - tick) / SPELL_MEMORY
            if strength > 0:
                channel = 9 + self.spell_cards.index(source)
                maps[channel, max(0, y - 2):y + 3, max(0, x - 2):x + 3] = strength

        remaining = self.battle.orders.remaining
        numbers = [state["tick"] / self.battle.end_tick, state["destruction"] / 100, state["stars"] / 3]
        numbers += [remaining[card["kind"], card["source"]] / card["count"] for card in self.cards if card["kind"] != "wait"]
        for hero in self.heroes:
            hp = max((actor["hp"] for actor in own if actor["data_id"] == self._hero_type(hero)), default=0)
            self.max_hp[hero] = max(self.max_hp.get(hero, 1), hp)
            numbers.append(hp / self.max_hp[hero])
        action_tick, action_card = self.last_action
        numbers += [float(number == action_card) for number in range(len(self.cards))]
        numbers += list(clock((state["tick"] - action_tick) * 0.016))
        return {"map": maps, "numbers": np.array(numbers, dtype=np.float32)}


class ReferencePublicView(PublicView):
    def update(self, observation):
        if observation.privileged:
            raise ValueError("Private observation not allowed")
        if observation.army.remaining is None:
            raise ValueError("Incomplete army observation")
        self._remaining = observation.army
        # Match by visible geometry, not by native IDs (the IDs differ between
        # the public and full scenes). Unknown building HP is assumed intact.
        visible = {(b.name, b.x, b.y): b for b in observation.buildings
                   if b.visible is True and b.name != "Hidden Tesla" and b.kind != "trap"}
        if self.visible_combat:
            for b in observation.buildings:
                if b.name != "Hidden Tesla" or b.kind != "building" or b.visible is not True:
                    continue
                if b.id not in self._revealed:
                    # No private object IDs, positions or exact level. A conservative
                    # catalogue-max threat profile is attached only after observation.
                    item = dict(id=-b.id, name=b.name, kind="building",
                                x=b.x-1, y=b.y-1, width=2, height=2, level=999)
                    self._revealed[b.id] = item
                    self.buildings.append(item)
                    self.native_ids.append(BUILDING_ID_OFFSET+item["id"])
                    self.is_tesla = np.append(self.is_tesla, True)
                    self.seen_tesla = np.append(self.seen_tesla, True)
                visible[(b.name, b.x, b.y)] = b
        buildings = {}
        for native_id, item in zip(self.native_ids, self.buildings):
            b = visible.get((item["name"], *center(item)))
            hp = 1.0 if b is None or b.hp_fraction is None else b.hp_fraction
            if b is not None and b.hp != 0:
                hp = max(.01, hp)  # a rounded zero bar is not a destruction event
            elif b is not None and b.hp == 0:
                hp = 0.
            buildings[native_id] = (0, hp, 1.)
        # Only explicitly displayed enemy units in the opt-in projection.
        # Never pass exact HP or native target IDs.
        actors = [dict(id=u.id, data_id=u.data_id, team=u.team, x=u.x, y=u.y,
                       hp=max(.01, u.hp_fraction if u.hp_fraction is not None else 1.),
                       max_hp=1.) for u in observation.units
                  if (u.team == 0 or (self.visible_combat and u.team == 1))
                  and u.visible is True and u.hp != 0]
        self.battle.tick = observation.tick
        self.battle.state = dict(actors=actors, buildings=buildings, tick=observation.tick)
