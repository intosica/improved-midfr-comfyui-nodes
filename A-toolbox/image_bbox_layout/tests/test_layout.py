"""Run: python -m unittest discover -s tests   (from the simple_image_upload_resize folder; needs only Pillow)."""
import importlib.util
import json
import os
import tempfile
import unittest

from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


def _load(name):  # import the ComfyUI-free modules directly, without the package __init__
    spec = importlib.util.spec_from_file_location(name, os.path.join(ROOT, name + ".py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


layout = _load("layout")
common = _load("common")


def boxes(*b):
    return json.dumps([dict(x=x, y=y, w=w, h=h, caption=c) for x, y, w, h, c in b])


class LayoutTests(unittest.TestCase):
    def test_no_boxes_returns_plain_prompt(self):
        for data in ("[]", "", "not json", "{}", "null", boxes((0.1, 0.1, 0, 0.2, "x"))):
            self.assertEqual(layout.build_prompt(data, 1024, 1024, "a cat on a sofa"), "a cat on a sofa", data)

    def test_centred_yxyx_pixels(self):
        # box covering the left half of a 1024x512 canvas
        out = json.loads(layout.build_prompt(boxes((0, 0, 0.5, 1, "a cat")), 1024, 512, "scene"))
        self.assertEqual(out["items"][0]["bbox"], [-256, -512, 256, 0])  # [ymin, xmin, ymax, xmax]
        self.assertEqual(out["bbox_coord_space"], "abs_centralized")
        self.assertEqual(out["bbox_format"], "yxyx")
        self.assertEqual(out["summary"], {"caption": "scene"})

    def test_matches_core_node_shape(self):
        s = layout.build_prompt(boxes((0.1, 0.2, 0.5, 0.25, " title ")), 1024, 1024, " scene ")
        out = json.loads(s)
        self.assertEqual(list(out), ["summary", "items", "bbox_coord_space", "bbox_format"])
        self.assertEqual(out["items"][0], {"label": "object", "caption": "title", "bbox": [-308, -410, -51, 103]})
        self.assertNotIn(" ", s.replace("title", "").replace("scene", ""))  # compact, like core

    def test_legacy_label_and_text_fields_are_ignored(self):
        data = json.dumps([{"x": 0, "y": 0, "w": 1, "h": 1, "caption": "c", "label": "text", "text": "HELLO"}])
        item = json.loads(layout.build_prompt(data, 64, 64))["items"][0]
        self.assertEqual(list(item), ["label", "caption", "bbox"])
        self.assertEqual(item["label"], "object")

    def test_clamp_and_swap(self):
        out = json.loads(layout.build_prompt(boxes((-0.2, 0.5, 1.5, -0.25, "c")), 100, 100))
        self.assertEqual(out["items"][0]["bbox"], [-25, -50, 0, 50])

    def test_box_rects_for_mask(self):
        r = layout.box_rects(boxes((0.1, 0.2, 0.5, 0.25, "a"), (0, 0, 1, 1, "b"), (0.5, 0.5, 0, 0.3, "empty")), 1000, 400)
        self.assertEqual(r, [(100, 80, 600, 180), (0, 0, 1000, 400)])
        self.assertEqual(layout.box_rects("[]", 100, 100), [])

    def test_unicode_not_escaped(self):
        self.assertIn("é", layout.build_prompt(boxes((0, 0, 1, 1, "é")), 64, 64))


class ImageTests(unittest.TestCase):
    def _png(self, size, mode, color):
        d = tempfile.mkdtemp()
        p = os.path.join(d, "t.png")
        Image.new(mode, size, color).save(p)
        return p

    def test_alpha_becomes_mask_source(self):
        rgb, alpha = common.load_rgb_and_alpha(self._png((8, 8), "RGBA", (10, 20, 30, 64)))
        self.assertEqual(rgb.mode, "RGB")
        self.assertEqual(alpha.getpixel((0, 0)), 64)

    def test_no_alpha(self):
        rgb, alpha = common.load_rgb_and_alpha(self._png((8, 8), "RGB", (1, 2, 3)))
        self.assertIsNone(alpha)

    def test_resize_keeps_old_behaviour_and_resizes_alpha(self):
        rgb = Image.new("RGB", (4000, 3000)); alpha = Image.new("L", (4000, 3000), 255)
        r, a = common.resize_pair(rgb, alpha, 1.0, 32, False)
        self.assertEqual(r.size, a.size)
        self.assertTrue(r.size[0] % 32 == 0 and r.size[1] % 32 == 0)
        self.assertLessEqual(r.size[0] * r.size[1], 1.1e6)
        small = Image.new("RGB", (500, 333))
        self.assertEqual(common.resize_pair(small, None, 1.0, 32, False)[0].size, (500, 333))  # untouched

    def test_always_snap_16(self):
        r, _ = common.resize_pair(Image.new("RGB", (500, 333)), None, 1.0, 16, True)
        self.assertEqual(r.size, (496, 336))
        self.assertEqual(common.snap(1, 16), 16)


class MaskTests(unittest.TestCase):
    def test_soften_and_combine(self):
        import numpy as np
        combine_mask, soften_mask = layout.combine_mask, layout.soften_mask
        box = np.zeros((128, 128), "float32"); box[48:80, 48:80] = 1
        a = soften_mask(box, 16, 16)
        assert a[64, 64] > 0.99 and 0 < a[40, 64] < 1 and a[0, 0] == 0 and a[44, 64] > box[44, 64]
        assert (soften_mask(box, 0, 0) == box).all()
        assert combine_mask("whole image", box, None, None).min() == 1
        assert combine_mask("masks only", box, None, None).max() == 0
        ext = np.zeros_like(box); ext[0, 0] = 1
        assert combine_mask("boxes + masks", box, None, ext)[0, 0] == 1
        assert combine_mask("boxes only", box, None, ext)[0, 0] == 0


if __name__ == "__main__":
    unittest.main()


class PaintedMaskTests(unittest.TestCase):
    def test_alpha_is_the_mask_and_resizes(self):
        common = _load("common")
        im = Image.new("RGBA", (40, 20), (0, 0, 0, 0))
        for x in range(10, 20):
            for y in range(5, 15):
                im.putpixel((x, y), (255, 59, 59, 255))
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "m.png"); im.save(p)
            m = common.load_painted_mask(p, (40, 20))
            self.assertEqual(m.shape, (20, 40))
            self.assertEqual(float(m[10, 15]), 1.0)
            self.assertEqual(float(m[0, 0]), 0.0)
            big = common.load_painted_mask(p, (80, 40))
            self.assertEqual(big.shape, (40, 80))
            self.assertGreater(float(big[20, 30]), 0.99)
            self.assertIsNone(common.load_painted_mask(os.path.join(d, "nope.png"), (4, 4)))

class PassesTests(unittest.TestCase):
    def test_one_pass_per_box_with_strength(self):
        import json

        L = layout
        data = json.dumps([{"x": 0.0, "y": 0.0, "w": 0.5, "h": 0.5, "caption": "a", "strength": 0.95},
                           {"x": 0.5, "y": 0.5, "w": 0.5, "h": 0.5, "caption": "b"}])
        out = json.loads(L.build_passes(data, 64, 64, "scene"))
        self.assertEqual([p["rect"] for p in out], [[0, 0, 32, 32], [32, 32, 64, 64]])
        self.assertEqual([p["strength"] for p in out], [0.95, None])
        self.assertIn('"caption":"a"', out[0]["prompt"])
        self.assertNotIn('"caption":"b"', out[0]["prompt"])
        self.assertEqual(L.build_passes("[]", 64, 64), "[]")


class SubtractTests(unittest.TestCase):
    data = json.dumps([{"x": 0.0, "y": 0.0, "w": 0.5, "h": 0.5, "caption": "a"},
                       {"x": 0.25, "y": 0.25, "w": 0.5, "h": 0.5, "caption": "ignored", "subtract": True},
                       {"x": 0.75, "y": 0.75, "w": 0.25, "h": 0.25, "caption": "b"},
                       {"x": 0.75, "y": 0.75, "w": 0.25, "h": 0.25, "subtract": True}])

    def test_cut_mask(self):
        c = layout.cut_mask(self.data, 64, 64)
        self.assertEqual(c[16:32, 16:32].min(), 1.0)  # taken out of box a
        self.assertEqual(c[40:48, 40:48].max(), 0.0)  # cut outside every box: nothing taken
        self.assertEqual(c[48:, 48:].min(), 1.0)  # box b fully cut
        self.assertEqual((c + layout.box_mask(self.data, 64, 64)).max(), 1.0)  # together: the full boxes

    def test_box_feather(self):
        d = json.dumps([{"x": 0.25, "y": 0.25, "w": 0.25, "h": 0.25, "caption": "a"},
                        {"x": 0.0, "y": 0.75, "w": 0.25, "h": 0.25, "caption": "b", "feather": 4, "context": 40}])
        self.assertEqual(layout.auto_feather((0, 0, 16, 16)), 14)  # 3.6 x sqrt(16)
        self.assertEqual(layout.auto_feather((0, 0, 864, 240), 1.0), 56)
        self.assertEqual(layout.auto_feather((0, 0, 864, 240), 2.0), 112)
        self.assertEqual(layout.auto_feather((0, 0, 864, 240), 0.0), 0)
        m = layout.box_mask(d, 64, 64, 0.5)               # box a: auto 0.5 x 14 = 7 px
        self.assertEqual(m[16:32, 16:32].min(), 1.0)       # inside: untouched
        self.assertTrue(0.0 < m[24, 36] < 1.0)             # 4 px past box a: fading
        self.assertEqual(m[24, 42], 0.0)
        self.assertEqual(m[56, 22], 0.0)                   # box b's own 4 px feather is over by 6 px out
        self.assertEqual(layout.box_mask(d, 64, 64)[24, 33], 0.0)  # auto 0 = hard edges
        p = json.loads(layout.build_passes(d, 64, 64, "", 0.5))
        self.assertEqual([(q["feather"], q["context_px"], q["auto"]) for q in p], [(7, None, 0.5), (4, 40, 0.5)])

    def test_mask_prompt_and_passes(self):
        m = layout.box_mask(self.data, 64, 64)
        self.assertEqual(m[0:16, 0:32].min(), 1.0)  # untouched part of box a
        self.assertEqual(m[16:32, 16:32].max(), 0.0)  # cut out of box a
        self.assertEqual(m[48:, 48:].max(), 0.0)  # box b fully cut
        self.assertEqual(layout.box_rects(self.data, 64, 64, subtract=True), [(16, 16, 48, 48), (48, 48, 64, 64)])
        p = layout.build_prompt(self.data, 64, 64, "s")
        self.assertNotIn("ignored", p)
        self.assertEqual(p.count('"label"'), 2)  # a and b, no items for cuts
        out = json.loads(layout.build_passes(self.data, 64, 64, "s"))
        self.assertEqual(len(out), 1)  # b is covered by its cut: no pass
        self.assertEqual(out[0]["rect"], [0, 0, 32, 32])
        self.assertEqual(out[0]["cut"], [[16, 16, 32, 32]])
        self.assertFalse(layout.parse_boxes(boxes((0, 0, 1, 1, "x")))[0]["subtract"])
