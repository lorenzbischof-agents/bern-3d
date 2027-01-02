"""Tests of the walls that only the scan shows and of the paving at its edges (ground_edges.py); no data is needed:

    python3 -m unittest discover -s source -p '*_test.py'"""
import unittest

import numpy as np
import shapely
from scipy.ndimage import median_filter

from ground_edges import THIN, Line, Paving, stretches, walls
from ground_walls import Walled, footprint
from swissdata import Grid

BOX = 0, 0, 80, 60
EDGE = 30.3   # m north, of a street south of it at 500 m
STREET = {'Strasse_Weg': shapely.box(-50, -50, 130, EDGE)}
HIGH = 2.0


def scan(high):
    """The cells of a scan with the ground `high` m over the street at so many m behind its edge; the row that the edge cuts is mixed unevenly."""
    jj, ii = np.mgrid[0:60, 0:80] + 0.5
    z = 500 + high(jj - EDGE)
    z[30] = 500 + high(1) * np.random.default_rng(1).random(80)
    return z, np.column_stack([ii.ravel(), jj.ravel()])


WALL, BANK = (lambda d: np.where(np.asarray(d) > 0, HIGH, 0)), lambda d: np.clip(d, 0, 4) * 0.5


def thin(lines):
    return [footprint(line, THIN) for line in lines]


def found(high, covers=STREET, under=(), mapped=(), known=()):
    z, centres = scan(high)
    return thin(walls(z.ravel(), np.ones(z.size, bool), centres, covers, list(under), list(mapped), list(known), BOX))


def ground(high, paved=True):
    z, _ = scan(high)
    made = Walled(Grid.of(0.5, 0.5, 1, median_filter(z, 3)), z, np.ones(z.shape, bool), found(high), [])
    if paved:
        made.pave(Paving(made, STREET, [], BOX))
    return made


class Walls(unittest.TestCase):
    def test_a_step_at_an_edge_is_a_wall_behind_it(self):
        wall, = found(WALL)
        self.assertGreater(wall.length, 2 * 70)
        self.assertAlmostEqual(wall.bounds[1], EDGE, delta=0.01)

    def test_a_bank_is_none(self):
        self.assertEqual(found(BANK), [])

    def test_a_low_one_has_to_be_in_openstreetmap(self):
        low, yard = (lambda d: np.where(np.asarray(d) > 0, 0.8, 0)), shapely.box(-50, EDGE, 130, 90)
        self.assertEqual(found(low), [])
        self.assertEqual(found(low, under=[yard]), [])
        self.assertEqual(len(found(low, mapped=[shapely.LineString([(5, EDGE + 1.5), (75, EDGE + 1.5)])])), 1)

    def test_nor_what_is_known_or_beside_a_wood_or_field(self):
        self.assertEqual(found(WALL, known=[shapely.box(0, EDGE, 80, EDGE + 0.4)]), [])
        self.assertEqual(found(WALL, covers=STREET | {'geschlossener_Wald': shapely.box(0, EDGE + 2, 80, 60)}), [])
        self.assertEqual(found(WALL, covers=STREET | {'Acker_Wiese_Weide': shapely.box(0, EDGE, 80, 60)}), [])

    def test_nor_between_a_street_and_its_sidewalk(self):
        self.assertEqual(found(WALL, covers={'Strasse_Weg': shapely.box(-50, -50, 130, EDGE), 'Trottoir': shapely.box(-50, EDGE, 130, 90)}), [])

    def test_at_an_underground_building_it_is_its_own(self):
        wall, = found(WALL, covers={}, under=[shapely.box(10, EDGE, 70, 55)])
        self.assertAlmostEqual(wall.bounds[1], EDGE, delta=0.01)

    def test_one_in_openstreetmap_is_moved_to_the_step(self):
        wall, = found(WALL, covers={}, mapped=[shapely.LineString([(5, EDGE + 1.5), (75, EDGE + 1.5)])])
        self.assertAlmostEqual(wall.centroid.y, EDGE, delta=0.8)
        self.assertEqual(found(lambda d: np.clip(d, 0, 7) * 0.3, covers={}, mapped=[shapely.LineString([(5, EDGE + 1.5), (75, EDGE + 1.5)])]), [])


    def test_one_all_round(self):
        terrace = shapely.box(20.2, 15.2, 60.2, 45.2)
        jj, ii = np.mgrid[0:60, 0:80] + 0.5
        z = np.where(shapely.contains_xy(terrace, ii, jj), 502.0, 500.0)
        made = thin(walls(z.ravel(), np.ones(z.size, bool), np.column_stack([ii.ravel(), jj.ravel()]), {'Strasse_Weg': shapely.box(-50, -50, 130, 90) - terrace}, [], [], [], BOX))
        self.assertAlmostEqual(shapely.area(made).sum(), THIN * terrace.length, delta=THIN * 8)

    def test_a_ring_has_no_start(self):
        ring = shapely.LineString([(0, 0), (20, 0), (20, 20), (0, 20), (0, 0)])
        line = Line(ring, 1)
        rise = np.where(np.hypot(*line.points.T) < 4, 1.0, 0)
        part, = stretches(line, rise)
        self.assertAlmostEqual(part.length, 8, delta=0.1)


class Edges(unittest.TestCase):
    along = np.column_stack([np.arange(10, 70, 0.5), np.full(120, EDGE)])

    def test_the_paving_is_level_to_its_edge(self):
        before, after = (ground(BANK, paved).at_many(self.along - (0, 0.2)) for paved in (False, True))
        self.assertGreater(np.ptp(before), 0.1)
        self.assertLess(np.abs(after - 500).max(), 0.05)

    def test_the_bank_goes_on_behind_it(self):
        np.testing.assert_allclose(ground(BANK).at_many(self.along + (0, 3)), 501.5, atol=0.1)

    def test_no_steps_along_an_edge_aslant_to_the_cells(self):
        way = np.array([np.cos(np.radians(3)), np.sin(np.radians(3))])
        behind = np.array([-way[1], way[0]])
        jj, ii = np.mgrid[0:60, 0:80] + 0.5
        off = (ii - 40) * behind[0] + (jj - EDGE) * behind[1]
        z = 500 + np.clip(off, 0, 4) * 0.5
        made = Walled(Grid.of(0.5, 0.5, 1, median_filter(z, 3)), z, np.ones(z.shape, bool), [], [])
        edge = [(40, EDGE) + t * way for t in (-90, 90)]
        made.pave(Paving(made, {'Strasse_Weg': shapely.Polygon([*edge, (200, -200), (-200, -200)])}, [], BOX))
        for side in (-0.1, 0.1):
            heights = made.at_many((40, EDGE) + np.arange(-30, 30, 0.1)[:, None] * way + side * behind)
            self.assertLess(np.abs(np.diff(heights)).max(), 0.05)

    def test_on_an_edge_with_ground_on_one_side_only(self):
        z, _ = scan(BANK)
        house = shapely.box(0, EDGE + 0.5, 80, 50)
        made = Walled(Grid.of(0.5, 0.5, 1, median_filter(z, 3)), z, np.ones(z.shape, bool), [], [house])
        made.pave(Paving(made, STREET, [], BOX))
        self.assertLess(np.abs(made.at_many(self.along + (0, 0.02)) - 500).max(), 0.1)

    def test_not_past_a_wall_across_it(self):
        # a street that goes on HIGH over itself behind a wall, as at a ramp's end
        z, _ = scan(lambda d: 0 * np.asarray(d))
        z[:, 40:] += HIGH
        made = Walled(Grid.of(0.5, 0.5, 1, median_filter(z, 3)), z, np.ones(z.shape, bool), [shapely.box(39.9, 0, 40.1, 32)], [])
        made.pave(Paving(made, STREET, [], BOX))
        for n in (EDGE - 0.1, EDGE - 1):
            np.testing.assert_allclose(made.at_many([(39.6, n), (38, n), (40.4, n), (42, n)]), [500, 500, 500 + HIGH, 500 + HIGH], atol=0.05)

    def test_the_same_points_on_a_line_that_is_cut(self):
        whole, cut = (Line(shapely.LineString(c), 0.25).points for c in ([(0, 0), (3.1, 0), (3.1, 7.3), (9, 9)], [(3.1, 0), (3.1, 7.3), (4, 8)]))
        there = {tuple(p) for p in whole.round(6)}
        self.assertTrue({tuple(p) for p in cut.round(6) if p[1] < 7.3} <= there)


if __name__ == '__main__':
    unittest.main()
