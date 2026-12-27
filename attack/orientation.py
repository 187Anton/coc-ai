"""The eight rotations and reflections of a base, usable without the engine."""

import math

ORIENTATIONS = 8
# Engine convention: 0 degrees is +x, 90 degrees is +y.
DIRECTION_ANGLES = {
    name: 45 * step
    for step, name in enumerate(
        ("east", "southeast", "south", "southwest", "west", "northwest", "north", "northeast")
    )
}


def turn_point(x, y, turn, size=50, width=0, height=0):
    """Rotate or mirror a point with the whole map.

    The eight variants (turn 0 to 7) combine three switches: 1 swaps x and y, 2 mirrors
    horizontally, 4 mirrors vertically. With width and height the result is the new top
    left corner of a building."""
    if turn & 1:
        x, y, width, height = y, x, height, width
    if turn & 2:
        x = size - x - width
    if turn & 4:
        y = size - y - height
    return x, y


def turn_direction(name, turn):
    """Rotate or mirror one of the eight compass directions with the base."""
    angle = math.radians(DIRECTION_ANGLES[name])
    x, y = turn_point(math.cos(angle), math.sin(angle), turn, size=0)
    return max(
        DIRECTION_ANGLES,
        key=lambda other: x * math.cos(math.radians(DIRECTION_ANGLES[other]))
        + y * math.sin(math.radians(DIRECTION_ANGLES[other])),
    )
