import binascii
import struct
from collections import namedtuple

MAGIC = b"\xaa\x55"
VERSION = 1
BODY = struct.Struct("<2sBBHI4fH")
SIZE = BODY.size + 2
Packet = namedtuple("Packet", "sensor_id seq t_us qw qx qy qz force")


def crc16(data):
    return binascii.crc_hqx(data, 0xFFFF)


def encode(p):
    body = BODY.pack(MAGIC, VERSION, *p)
    return body + struct.pack("<H", crc16(body))


class Parser:
    def __init__(self):
        self.buf = bytearray()
        self.bad = 0
        self.lost = 0
        self.last = {}

    def feed(self, data):
        self.buf += data
        out = []
        while True:
            i = self.buf.find(MAGIC)
            if i < 0:
                del self.buf[:-1]
                return out
            del self.buf[:i]
            if len(self.buf) < SIZE:
                return out
            body = bytes(self.buf[:BODY.size])
            crc = struct.unpack_from("<H", self.buf, BODY.size)[0]
            if body[2] != VERSION or crc != crc16(body):
                self.bad += 1
                del self.buf[0]
                continue
            p = Packet(*BODY.unpack(body)[2:])
            if p.sensor_id in self.last:
                gap = (p.seq - self.last[p.sensor_id] - 1) & 0xFFFF
                if gap < 0x8000:
                    self.lost += gap
            self.last[p.sensor_id] = p.seq
            del self.buf[:SIZE]
            out.append(p)
