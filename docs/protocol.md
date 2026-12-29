# Packet v1 (little-endian, 30 bytes)
| field | type |
|---|---|
| magic | 0xAA 0x55 |
| version | u8 = 1 |
| sensor_id | u8 |
| seq | u16, per sensor, wraps |
| t_us | u32, device clock, wraps |
| quat w,x,y,z | 4 x f32 |
| force_raw | u16, 0-4095 |
| crc | u16, CRC-16/CCITT-FALSE over all previous bytes |
