"""Whitelisted public observations shared by rollout and export code."""


def frame_input(state, history, public):
    """Strict schema, with no native IDs/target/HP, actual masks or future labels."""
    if state.privileged or state.army.remaining is None or state.spells is not None:
        raise ValueError('Require public observation with visible army inventory')
    units = []
    for u in state.units:
        if u.visible is not True or u.team not in (0, 1) or u.hp == 0:
            continue
        if not -100000 < u.id < 0 or u.hp is not None or u.max_hp is not None or u.target_id is not None:
            raise ValueError('Unsafe unit observation')
        units.append(
            dict(
                track=u.id,
                type=u.data_id,
                team=u.team,
                x=u.x,
                y=u.y,
                hp_bar=u.hp_fraction,
                vx=round(u.vx, 2) if u.vx is not None else None,
                vy=round(u.vy, 2) if u.vy is not None else None,
            )
        )
    buildings = []
    for b in state.buildings:
        if b.visible is not True or b.kind not in ('building', 'wall'):
            continue
        if not 0 < b.id < 100000 or b.hp not in (None, 0) or b.max_hp is not None:
            raise ValueError('Unsafe building observation')
        # Do not export native damage/range/mode estimates or exact levels.
        buildings.append(
            dict(
                track=b.id,
                name=b.name,
                kind=b.kind,
                x=b.x,
                y=b.y,
                hp_bar=b.hp_fraction,
                destroyed=True if b.hp == 0 else (False if b.hp_fraction is not None else None),
            )
        )
    alive = {u['type'] for u in units if u['team'] == 0}
    counts = []
    allowed = []
    for c in public.cards:
        if c['kind'] == 'wait':
            counts.append(None)
            allowed.append(True)
            continue
        count = state.army.count(c['kind'], c['source'])
        counts.append(count)
        allowed.append(count > 0 and (c['kind'] != 'hero_ability' or public._hero_type(c['source']) in alive))
    return dict(
        tick=state.tick,
        stars=state.stars,
        destruction=state.destruction,
        units=units,
        buildings=buildings,
        remaining_cards=counts,
        card_mask=allowed,
        recent_own_actions=list(history),
    )


def static_input(public):
    """Public hypothesis supplies deployment geometry, not the actual setup."""
    if not public.setup.get('public_hypothesis'):
        raise ValueError('Require reconstructed public layout')
    if any(b['name'] == 'Hidden Tesla' or b['kind'] == 'trap' for b in public.buildings):
        raise ValueError('Hidden building in public deployment geometry')
    visible_layout = [
        dict(name=b['name'], kind=b['kind'], x=b['x'], y=b['y'], width=b.get('width') or 1, height=b.get('height') or 1)
        for b in public.setup['scene']['objects']
        if b['kind'] in ('building', 'wall')
        and b.get('blocksDeployment') is True
        and not b.get('hidden')
        and 'tesla' not in b['name'].casefold()
    ]
    return dict(
        visible_layout=visible_layout,
        cards=[
            dict(
                name=c['name'],
                kind=c['kind'],
                count=c['count'],
                wait_ticks=c['source'] if c['kind'] == 'wait' else None,
            )
            for c in public.cards
        ],
        deployable_cells=[int(i) for i in public.deploy_cells.nonzero()[0]],
    )
