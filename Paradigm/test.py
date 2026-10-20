import serial
import struct
import time

# 换成你的实际串口号
ser = serial.Serial('COM7', 921600, timeout=1)
print("串口已打开，等待数据...")

while True:
    if ser.in_waiting >= 35:
        header = ser.read(2)
        if header == b'\xAA\x55':
            payload = ser.read(33)
            if len(payload) == 33 and payload[-1] == 0x5A:
                ch_data = struct.unpack('<8f', payload[:-1])
                print(f"收到: {ch_data}")
        else:
            ser.seek(ser.tell() - 1)