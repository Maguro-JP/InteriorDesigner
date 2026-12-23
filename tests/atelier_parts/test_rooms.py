"""部屋の部品。見下ろした部屋の斜めの柱を崩れにせず、傾いた部屋を見逃さない"""
import math
import unittest

import numpy as np
from PIL import Image, ImageDraw

from atelier.interior import rooms

W, H, S = 768, 768, 2


def room(pitch=0.0, roll=0.0):
    """箱の部屋（壁の板、床板、棚）を、pitch 度見下ろし、roll 度傾けて描く"""
    im = Image.new("RGB", (W * S, H * S), (225, 215, 200))
    d = ImageDraw.Draw(im)
    p, r = math.radians(pitch), math.radians(roll)

    def see(x, y, z):   # 目は床から 1.5、奥が z
        y = y - 1.5
        y, z = y * math.cos(p) + z * math.sin(p), z * math.cos(p) - y * math.sin(p)
        x, y = x * math.cos(r) - y * math.sin(r), x * math.sin(r) + y * math.cos(r)
        return np.array([(W / 2 + x / z * W * .8) * S, (H / 2 - y / z * W * .8) * S])

    def line(a, b):
        a, b = see(*a), see(*b)
        d.line([*a, *b], fill=(60, 45, 40), width=3 * S)

    for i in range(9):
        z = 2.4 + i * .45
        for x in (-2, 2):
            line((x, 0, z), (x, 2.8, z))                        # 横の壁の板
        line((-2 + i * .5, 0, 6), (-2 + i * .5, 2.8, 6))        # 奥の壁の板
        line((-2 + i * .5, 0, 2.4), (-2 + i * .5, 0, 6))  # 床板
    for y in (.5, 1, 1.9, 2.3, 2.8):
        for x in (-2, 2):
            for z in (2.4, 4.2):
                line((x, y, z), (x, y, z + 1.7))          # 棚
        line((-2, y, 6), (2, y, 6))
    return np.asarray(im.resize((W, H), Image.LANCZOS).convert("L"), dtype=float)


class RoomsTest(unittest.TestCase):
    def test_looking_down_or_up_is_not_a_flaw(self):
        for pitch in (0, 12, 25, -12):
            got = rooms.check(room(pitch))
            self.assertTrue(got["readable"], pitch)
            self.assertEqual(got["flaws"], [], (pitch, got))
            self.assertLess(abs(got["lean"]), 1.5, pitch)

    def test_a_tilted_room_is_a_flaw_unless_asked(self):
        for pitch, roll in ((0, 7), (0, -7), (20, 7)):
            got = rooms.check(room(pitch, roll))
            self.assertAlmostEqual(abs(got["lean"]), 7, delta=1.5)
            self.assertIn("傾いている", " ".join(got["flaws"]))
            self.assertEqual(rooms.check(room(pitch, roll), tilted=True)["flaws"], [])

    def test_a_blank_or_bare_wall_is_not_judged(self):
        self.assertFalse(rooms.check(np.full((400, 600), 230.0))["readable"])
        wall = np.full((400, 600), 230.0)
        wall[:, 300:] = 120
        self.assertEqual(rooms.check(wall)["flaws"], [])


if __name__ == "__main__":
    unittest.main()
