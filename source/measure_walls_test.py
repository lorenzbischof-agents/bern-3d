"""Tests of what the laser scan's points show of walls (measure_walls.py) and of their tops (wall_tops.py); no data is needed:

    python3 -m unittest discover -s source -p '*_test.py'"""
import tempfile, unittest
from pathlib import Path

import numpy as np
import shapely
from scipy.spatial import cKDTree

from measure_walls import GROUND, halfway, measure, real, top
from wall_tops import Top, Tops, sides, straight

RANDOM = np.random.default_rng(1)
ACROSS = RANDOM.uniform(-2.5, 2.5, 110)


def noise(n):
    return RANDOM.normal(0, 0.02, n)


class Upright(unittest.TestCase):
    def height(self, ground):
        return halfway(ACROSS, 500 + ground(ACROSS) + noise(len(ACROSS)))

    def test_a_wall(self):
        self.assertAlmostEqual(self.height(lambda x: np.where(x > 0.3, 1.5, 0)), 500.75, delta=0.1)

    def test_a_wall_before_a_slope(self):
        self.assertIsNotNone(self.height(lambda x: np.where(x > 0, 1.2 + 0.6 * x, 0)))

    def test_a_bank_is_none(self):
        def share(steep, high):
            """Of many times that the scan could have seen it, those that look like a wall."""
            places = RANDOM.uniform(-2.5, 2.5, (100, 110))
            return np.mean([halfway(x, 500 + np.clip(steep * x + high / 2, 0, high) + noise(len(x))) is not None for x in places])
        for steep, high in ((0.5, 1.2), (1, 1), (1, 2), (1, 3)):   # real() wants most of five places side by side
            self.assertLess(share(steep, high), 0.25, (steep, high))
        for steep in (3, 10):
            self.assertGreater(share(steep, 1.5), 0.95, steep)

    def test_not_where_a_bush_hides_the_ground(self):
        x = ACROSS[np.abs(ACROSS) > 0.8]
        self.assertIsNone(halfway(x, np.where(x > 0, 501.5, 500)))

    def test_only_the_part_that_is_one(self):
        xy = RANDOM.uniform((0, -3), (40, 3), (4000, 2))
        z = 500 + np.where(xy[:, 0] < 15, np.where(xy[:, 1] > 0, 1.5, 0), np.clip(0.5 * xy[:, 1], 0, 1.5))
        (part, half), = real(shapely.LineString([(1, 0), (39, 0)]), np.column_stack([xy, z]), cKDTree(xy))
        self.assertAlmostEqual(part.length, 14, delta=1.5)
        self.assertAlmostEqual(half, 500.75, delta=0.1)

    def test_over_the_edge_of_a_square(self):
        xy = RANDOM.uniform((980, 497), (1020, 503), (5000, 2))
        points = np.column_stack([xy, 500 + 0.05 * (xy[:, 0] - 980) + np.where(xy[:, 1] > 500, 1.5, 0), np.full(len(xy), GROUND)])
        ends = []
        with tempfile.TemporaryDirectory() as folder:
            for k in (0, 1):
                np.save(Path(folder) / f'{k}-0.npy', points[xy[:, 0] // 1000 == k])
            for k, line in enumerate(([(985, 500), (1005, 500)], [(995, 500), (1001.5, 500)])):
                ((what, _),), (_, length, _) = measure((k, 0), [shapely.LineString(line)], [], [(0, 0), (1, 0)], folder)
                ends.append(what[::2])
        self.assertEqual((ends[0][-1], ends[1][0]), (1000, 1000))   # also a part too short for a wall of its own


class Straight(unittest.TestCase):
    s = np.arange(0, 30.1, 0.5)

    def test_level_with_a_step(self):
        ends, heights = straight(self.s, np.where(self.s < 15.2, 500, 501) + noise(len(self.s)))
        self.assertEqual(len(ends), 4)
        np.testing.assert_allclose(heights, [500, 500, 501, 501], atol=0.05)
        self.assertLess(ends[2] - ends[1], 0.05)

    def test_bumps_and_bushes_are_none(self):
        z = 500 + 0.05 * self.s + 0.08 * np.sin(self.s)
        z[20:24] += 1
        ends, heights = straight(self.s, z)
        self.assertEqual(len(ends), 2)
        np.testing.assert_allclose(heights, [500, 501.5], atol=0.15)

    def test_single_heights_off_the_others_dont_count(self):
        z = 500 + 0.05 * self.s
        z[3::7] += 1
        ends, heights = straight(self.s, z)
        self.assertEqual(len(ends), 2)
        np.testing.assert_allclose(heights, [500, 501.5], atol=0.06)

    def test_over_what_is_not_seen(self):
        z = np.where((self.s > 3) & (self.s < 24), 500 + 0.1 * self.s, np.nan)
        ends, heights = straight(self.s, z)
        np.testing.assert_allclose(ends, [0, 3.5, 23.5, 30])   # level where nothing is known, and as it is elsewhere
        np.testing.assert_allclose(heights, [500.35, 500.35, 502.35, 502.35])
        self.assertIsNone(straight(self.s, np.full(len(self.s), np.nan)))

    def test_both_sides_of_a_wall_are_one(self):
        side, = sides(shapely.box(0, 0, 20, 0.4))
        self.assertAlmostEqual(np.ptp(side), 20, delta=1.2)
        bent = shapely.LineString([(0, 0), (20, 0), (20, 15)]).buffer(0.15, cap_style='flat', join_style='mitre')
        self.assertAlmostEqual(sum(np.ptp(side) for side in sides(bent)), 35, delta=3)

    def test_the_top_from_the_points_on_it(self):
        wall = shapely.box(0, 0, 20, 0.4)
        xy = RANDOM.uniform((-1, -1), (21, 1.4), (900, 2))
        on, leaves = shapely.contains_xy(wall, *xy.T), RANDOM.random(900) < 0.2
        points = np.column_stack([xy, np.where(on, 502, 500) + leaves * RANDOM.uniform(0.5, 2, 900)])
        foot = lambda at: np.full(len(at), 500.0)
        found = top(wall, points, cKDTree(xy), foot, foot)
        np.testing.assert_allclose(Tops([(wall, found)]).at(np.array([(5, 0), (10, 0.4), (10, 5)])), [502, 502, np.nan], atol=0.1)

    def test_an_end_under_a_bush_is_not_known(self):
        wall = shapely.box(0, 0, 20, 0.4)
        xy = RANDOM.uniform((-1, -1), (21, 1.4), (900, 2))
        points = np.column_stack([xy, np.where(shapely.contains_xy(wall, *xy.T), 502, 500)])[xy[:, 0] < 14]
        foot = lambda at: np.full(len(at), 500.0)
        found = Top(wall, top(wall, points, cKDTree(points[:, :2]), foot, foot))
        np.testing.assert_allclose(found.at(np.array([(5, 0), (18, 0)])), [502, np.nan], atol=0.1)

    def test_a_wall_inside_an_enclosure_has_its_own_top(self):
        yard = shapely.box(0, 0, 40, 20).difference(shapely.union_all([shapely.box(0.3, 0.3, 19.85, 19.7), shapely.box(20.15, 0.3, 39.7, 19.7)]))
        for wall in (yard, shapely.Polygon([*yard.exterior.coords[2:-1], *yard.exterior.coords[:3]], yard.interiors)):   # from wherever its outline begins
            lines = [(s[[0, -1]], np.full(2, 500.0 + k)) for k, s in enumerate(sides(wall))]
            found = Top(wall, lines).at(np.array([(10, 0), (20, 10)]))
            self.assertEqual(found[0], 500)
            self.assertGreater(found[1], 500)

    def test_a_side_is_found_by_its_rounded_place(self):
        wall = shapely.box(0, 0, 40.003, 20).difference(shapely.box(3, 3, 37, 17))
        for s in sides(wall):
            self.assertAlmostEqual(Top(wall, [(np.round(s, 2), 0 * s)]).parts[0].length, np.ptp(s), delta=0.02)

    def test_corners_where_one_side_ends_over_the_next(self):
        wall = shapely.box(0, 0, 40, 20).difference(shapely.box(0.3, 0.3, 39.7, 19.7))
        top = Top(wall, [(np.array([0.0, 60]), np.array([500.0, 500])), (np.array([60.0, 120]), np.array([502.0, 502]))])
        corner = shapely.get_coordinates(shapely.line_interpolate_point(shapely.normalize(wall).exterior, [59.99, 60.01]))
        self.assertLess(shapely.distance(shapely.points(corner), shapely.union_all(top.bends())).max(), 1e-6)
        np.testing.assert_allclose(top.at(corner), [500, 502])


if __name__ == '__main__':
    unittest.main()
