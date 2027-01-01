"""Choose the scrambled ring of the perm control (`polyporient_abl_perm`).

PolypOrient turns a 3x3 kernel by shifting its 8 border taps along RING, one step per 45 degrees. The perm control
shifts them along another cycle through the same 8 cells, so that its weight sharing, parameters and compute are
those of PolypOrient while the 8 copies of a kernel are no longer rotations of each other. The cycle is the first
ordering of the border cells, starting at cell 5, in lexicographic order of the places of the cells along RING,
such that
  1. no shift along it (1 to 7 steps) is a rotation or a reflection of the 3x3 grid;
  2. the 4-step shift pairs no cell with the opposite cell;
  3. the 1-step shift moves no cell to one of its two neighbours on RING;
  4. the 2-step shift does not keep the 4 corner cells together.
Cells are numbered row by row, 0-8, with 4 at the centre.
"""
import itertools

RING = [5, 2, 1, 0, 3, 6, 7, 8]
CORNERS = {0, 2, 6, 8}
MAPS = [lambda r, c: (r, c), lambda r, c: (c, 2 - r), lambda r, c: (2 - r, 2 - c), lambda r, c: (2 - c, r),
        lambda r, c: (r, 2 - c), lambda r, c: (2 - r, c), lambda r, c: (c, r), lambda r, c: (2 - c, 2 - r)]


def grid_symmetries():
    """The 8 rotations and reflections of the 3x3 grid, each as the tuple of the images of cells 0-8."""
    return {tuple(3 * row + col for row, col in (f(cell // 3, cell % 3) for cell in range(9))) for f in MAPS}


def shift(ring, steps):
    """The tuple of the images of cells 0-8 when each border cell moves `steps` places along `ring`."""
    image = {4: 4}
    for place, cell in enumerate(ring):
        image[cell] = ring[(place + steps) % 8]
    return tuple(image[cell] for cell in range(9))


def passes(ring):
    symmetries = grid_symmetries()
    opposite = {cell: RING[(place + 4) % 8] for place, cell in enumerate(RING)}
    neighbours = {frozenset((RING[place], RING[(place + 1) % 8])) for place in range(8)}
    two = shift(ring, 2)
    return (all(shift(ring, steps) not in symmetries for steps in range(1, 8))
            and all(ring[(place + 4) % 8] != opposite[ring[place]] for place in range(8))
            and all(frozenset((ring[place], ring[(place + 1) % 8])) not in neighbours for place in range(8))
            and {two[cell] for cell in CORNERS} != CORNERS)


def candidates():
    """The orderings of the border cells that start at cell 5, in lexicographic order of their places along RING."""
    return [[5, *rest] for rest in itertools.permutations(RING[1:])]


def choose():
    """The chosen ring and the number of orderings that pass."""
    passing = [ring for ring in candidates() if passes(ring)]
    return passing[0], len(passing)


if __name__ == '__main__':
    ring, count = choose()
    print(f'{count} of {len(candidates())} orderings pass; chosen ring: {ring}')
    for steps in (1, 2, 4):
        image = shift(ring, steps)
        print(f'{steps}-step shift:', {cell: image[cell] for cell in range(9) if cell != 4})
