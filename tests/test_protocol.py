import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "host"))
from glove.calibration import force_newtons
from glove.protocol import Packet, Parser, encode


def pkt(seq):
    return encode(Packet(0, seq, 10, 1.0, 0.0, 0.0, 0.0, 100))


class Tests(unittest.TestCase):
    def test_split_and_noise(self):
        p, data = Parser(), b"junk" + pkt(1)
        self.assertEqual(p.feed(data[:9]), [])
        self.assertEqual(p.feed(data[9:])[0].seq, 1)

    def test_corrupt_and_lost(self):
        p, bad = Parser(), bytearray(pkt(2))
        bad[12] ^= 1
        got = p.feed(pkt(1) + bytes(bad) + pkt(3))
        self.assertEqual([x.seq for x in got], [1, 3])
        self.assertEqual((p.lost, p.bad >= 1), (1, True))

    def test_wrap(self):
        p = Parser()
        p.feed(pkt(65535) + pkt(0))
        self.assertEqual(p.lost, 0)

    def test_calibration(self):
        self.assertEqual(force_newtons(150, [(100, 0), (200, 10)]), 5)


if __name__ == "__main__":
    unittest.main()
