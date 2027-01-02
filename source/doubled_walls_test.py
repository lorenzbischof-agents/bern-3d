"""Tests of finding walls that two sources draw (doubled_walls.py), and of drawing each once (barriers.py); no data is needed:

    python3 -m unittest discover -s source -p '*_test.py'"""
import unittest

import numpy as np
import shapely

import barriers
from doubled_walls import Model
from wall_tops import Top

UP = lambda p: np.where(p[:, 1] > 0.3 - 1e-6, 503.0, 500.0)   # a garden 3 m over the street, behind a wall from 0 to 0.3


def box(south, north, low=500, high=503, west=0, east=20):
    faces = barriers.solid(shapely.box(west, south, east, north), lambda p: np.zeros(len(p)), (low, high))
    return np.array([(p[0], p[i], p[i + 1]) for _, p in faces for i in range(1, len(p) - 1)])


class DoubledWalls(unittest.TestCase):
    def share(self, faces, model):
        area, double = Model(model).doubled(faces)
        return double.sum() / area.sum()

    def test_one_in_front_of_the_other(self):
        self.assertGreater(self.share(box(-0.4, 0), box(0, 0.4)), 0.4)   # its front; the back faces the other way

    def test_one_within_the_other_is_not_seen(self):
        self.assertLess(self.share(box(0.1, 0.2, west=1, east=19), box(0, 0.4)), 0.01)

    def test_walls_apart_or_across(self):
        self.assertEqual(self.share(box(-5, -4.7), box(0, 0.4)), 0)
        self.assertLess(self.share(box(-8, -0.01, west=9, east=9.3), box(0, 0.4)), 0.05)


def survey_wall(top=None, heights=UP):
    wall = barriers.Wall(shapely.box(0, 0, 20, 0.3), heights)
    wall.cover(0.15, top)
    return wall


def corners(wall, *most):
    return np.array([p for _, face in wall.solid(wall.shape, *most) for p in face])


class SurveyWall(unittest.TestCase):
    def test_goes_from_its_foot_to_the_higher_side(self):
        wall = survey_wall()
        self.assertTrue(wall.steps)
        points = corners(wall)
        self.assertAlmostEqual(points[:, 2].min(), 500 - 0.08)
        self.assertAlmostEqual(points[:, 2].max(), 503.15)
        self.assertEqual({round(z, 2) for z in points[:, 2]}, {499.92, 503.15})   # and level

    def test_level_over_the_bumps_behind_it(self):
        tops = corners(survey_wall(heights=lambda p: UP(p) + 0.1 * np.sin(p[:, 0]) * (p[:, 1] > 0.29)))[:, 2]
        tops = tops[tops > 502]
        self.assertLess(np.ptp(tops), 0.06)
        self.assertGreater(tops.min(), 503.05)

    def test_its_measured_top_steps_and_ends_at_an_opening(self):
        # along the north side from (0, 0.3) to (20, 0.3): 503 from east 10 on, 502 before, open from 0 to 4; the same on the south side
        top = Top(shapely.box(0, 0, 20, 0.3), [(np.array([0.3, 4.29, 4.31, 10.29, 10.31, 20.3]), np.array([500, 500, 502, 502, 503, 503.0]))])
        points = corners(survey_wall(top))
        for south in (False, True):
            side = points[(points[:, 1] < 0.15) == south]
            high = lambda a, b: side[(side[:, 0] > a) & (side[:, 0] < b), 2].max()
            self.assertEqual((high(10.1, 21), high(4.1, 9.9)), (503, 502))
            self.assertLess(high(-1, 3.9), 500)

    def test_what_the_model_has_is_left_out_along_it(self):
        wall = survey_wall()
        left = wall.shape.difference(shapely.union_all(wall.modelled(barriers.Surfaces(box(-0.2, 0.2, west=0, east=8), walls_only=True))[0]))
        self.assertAlmostEqual(left.area, 12 * 0.3, delta=0.15)
        across = wall.shape.difference(shapely.union_all(wall.modelled(barriers.Surfaces(box(0.3, 8, west=9, east=9.3), walls_only=True))[0]))
        self.assertGreater(across.area, 19 * 0.3)

    def test_the_model_has_only_the_upper_part(self):
        wall = survey_wall()
        whole, upper = wall.modelled(barriers.Surfaces(box(-0.2, 0.2, low=502, high=506), walls_only=True))
        self.assertEqual(whole, [])
        self.assertEqual({z for _, z in upper}, {502})
        self.assertAlmostEqual(corners(wall, 502)[:, 2].max(), 502)


class MappedWall(unittest.TestCase):
    def test_straight_but_neither_under_the_ground_nor_far_over_it(self):
        line, at = shapely.LineString([(0, 0), (30, 0)]), np.column_stack([np.linspace(0, 30, 301), np.zeros(301)])
        uneven = lambda p: 500 + 0.1 * np.sin(3 * p[:, 0])
        top, _ = barriers.straight_over(line, uneven, 1, 0.3)
        self.assertLess(np.ptp(top(at)), 0.05)
        mound = lambda p: 500 + 1.5 * (np.abs(p[:, 0] - 15) < 1.25) - 4 * (p[:, 0] > 28)
        top, _ = barriers.straight_over(line, mound, 1, 0.3)
        at = at[np.abs(at[:, 0] * 2 % 1) < 1e-6]   # where the ground is looked at
        over = top(at) - mound(at)
        self.assertGreater(over.min(), 0.49)
        self.assertLess(over.max(), 1.51)

    def test_over_the_ground_on_both_sides(self):
        line, step = shapely.LineString([(0, 0), (30, 0)]), lambda p: np.where(p[:, 1] > 0.1, 503.0, 500)
        top, _ = barriers.straight_over(line, step, 1, 0.3)
        np.testing.assert_allclose(top(np.array([(5, 0.15), (20, -0.15)])), 503 + barriers.LOWEST)


if __name__ == '__main__':
    unittest.main()
