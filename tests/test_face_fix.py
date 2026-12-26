"""Faces: following them, cutting the close-up and pasting it back."""

import unittest

try:
    import torch
except ImportError:
    raise unittest.SkipTest("needs PyTorch")

from engine.backends import face_fix as ff


class TestFaceFix(unittest.TestCase):
    def test_follow_fills_gaps_and_drops_passers_by(self) -> None:
        boxes = [[[100 + i, 50, 140 + i, 100]] for i in range(20)]
        boxes[7] = []
        boxes[3] = boxes[3] + [[400, 50, 440, 100]]
        people = ff.follow(boxes)
        self.assertTrue(len(people) == 1 and people[0].shape == (20, 3))
        self.assertTrue(abs(float(people[0][7, 0]) - 127) < 1.5 and abs(float(people[0][7, 2]) - 50) < 0.1)

    def test_cut_and_paste_give_the_same_picture_back(self) -> None:
        ramp = torch.linspace(0, 1, 640)[None, None].expand(3, 360, 640).clone()
        window = torch.tensor([300.0, 170.0, 60.0])
        out = ff.paste(ramp, ff.cut(ramp, window), window)
        self.assertTrue((out - ramp).abs().max() < 0.02)

    def test_paste_changes_only_the_window_and_follows_the_enlarged_clip(self) -> None:
        frame = torch.full((3, 720, 1280), 0.5)
        new = torch.full((1, 3, ff.SIZE, ff.SIZE), 128, dtype=torch.uint8)
        new[:, :, 368:400, 368:400] = 255  # a small bright dot in the middle
        faces = [{"frames": new, "windows": torch.tensor([[100.0, 60.0, 30.0]]), "strength": 1.0}]
        out = ff.paste_all(frame, 0, faces, 640, 360)
        y, x = divmod(int(out[0].argmax()), 1280)
        self.assertTrue(abs(x - 200) < 5 and abs(y - 120) < 5)
        self.assertTrue(torch.equal(out[:, 400:], frame[:, 400:]))

    def test_photos_redraw_only_small_faces_of_the_people_themselves(self) -> None:
        from engine.backends.native_sensenova import pick_faces

        box = lambda x, tall: [x, 0, x + tall * 0.8, tall]  # noqa: E731
        lena, omar, far = box(100, 120), box(400, 150), box(900, 40)
        self.assertEqual([int(w[2]) for w in pick_faces([lena, omar, far], 2, 260)], [150, 120])
        self.assertEqual([int(w[2]) for w in pick_faces([lena, far], 2, 260)], [120])  # the stranger far behind keeps their face
        self.assertEqual(pick_faces([box(0, 400), lena], 1, 260), [])  # large enough already
        self.assertEqual(pick_faces([], 1, 260), [])


class TestLongClips(unittest.TestCase):
    def test_a_long_clip_is_drawn_smaller_and_a_short_one_is_not(self) -> None:
        from engine.backends.native_h3 import fit_size

        self.assertEqual(fit_size(1280, 704, 120, 12200), (1280, 704))
        w, h = fit_size(1280, 704, 240, 12200)
        self.assertTrue(w < 1280 and w % 32 == 0 and h % 32 == 0 and abs(w / h - 16 / 9) < 0.05)


if __name__ == "__main__":
    unittest.main()
