"""Offline fixtures for rank_events.py."""
import unittest

from rank_events import parse, summarize, vulkan_coverage


CUDA = """CUDA_EVENTS,op,kernel,shape,count,gpu_ms,host_submit_ms
CUDA_EVENTS,PackedMLP,packed_dit,225x3680x1280,2,0.25,0.125
CUDA_EVENTS,PackedMLP,packed_dit,75x3680x1280,1,0.50,0.125
CUDA_EVENTS,Upload,h2d,512x0x0,2,0.10,0.11
CUDA_COUNTS kernels=0 blas=3 d2d_calls=0 h2d_bytes=1024 d2h_bytes=0 replays=0"""

VK = """vk_timing serial=true extra_memory_barriers=6
vk_profile dispatches=500 replays=2 pending=0 failed=false
vk_op replay count=2 total_ms=4.000000 mean_us=2000.000
vk_op short_gate_225x3680x1280 count=1 total_ms=0.125000 mean_us=125.000"""


class ProfileTests(unittest.TestCase):
    def test_aggregate_totals(self):
        mode, rows = parse(CUDA.splitlines())
        self.assertEqual(mode, "cuda")
        self.assertEqual(summarize(rows, "kernel")[0],
                         (("PackedMLP", "packed_dit", ""), (3, .75, .25)))
        self.assertEqual(summarize(rows, "shape")[0][0][2], "75x3680x1280")

    def test_replay_has_one_timing_per_launch(self):
        mode, rows = parse(VK.splitlines())
        self.assertEqual(mode, "vulkan-serial")
        self.assertIn(("short_gate", "short_gate", "225x3680x1280"), rows)
        self.assertEqual(rows["replay", "replay", ""][0], 2)

    def test_vulkan_coverage_excludes_transfers_and_replay_markers(self):
        lines = VK.replace("barriers=6", "barriers=12").splitlines()
        lines += ["vk_op h2d count=2 total_ms=0.010000 mean_us=5.000",
                  "vk_op d2h count=1 total_ms=0.001000 mean_us=1.000"]
        _, rows = parse(lines)
        self.assertEqual(vulkan_coverage(lines, rows), (499, 500))

    def test_node_breakdown(self):
        lines = VK.replace("dispatches=500", "dispatches=3").splitlines()
        lines.append("vk_node short_gate_225x3680x1280 count=2 total_ms=3.0 mean_us=1500.0")
        mode, rows = parse(lines, nodes=True)
        self.assertEqual(mode, "vulkan-nodes")
        self.assertEqual(list(rows.values()), [(2, 3.0, 0.0)])
        self.assertEqual(len(parse(lines)[1]), 2)
        with self.assertRaises(ValueError):
            parse(lines[:-1], nodes=True)
        with self.assertRaises(ValueError):
            parse(VK.splitlines() + lines[-1:], nodes=True)

    def test_incomplete(self):
        for bad in [CUDA + "\n" + VK, CUDA + "\n" + CUDA, CUDA.replace("blas=3", "blas=4"),
                    CUDA.replace("1024", "512"), CUDA.replace("0.25", "nan"),
                    VK.replace("pending=0", "pending=1"), VK.replace("failed=false", "failed=true"),
                    VK.replace("replays=2", "replays=1"), VK.rsplit("\n", 1)[0]]:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                parse(bad.splitlines())


if __name__ == "__main__":
    unittest.main()
