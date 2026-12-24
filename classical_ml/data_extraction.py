from LD2410 import *
import time
import logging
import pandas as pd
from pathlib import Path
import numpy as np
logging.disable(logging.CRITICAL)

name = input("enter the name of the file :")

file_path = Path(__file__).resolve().parent / 'data' / f'{name}.csv'
radar = LD2410(port='COM3')
radar.enable_engineering_mode()
radar.start()

df = pd.DataFrame(columns=['Status', 'Moving_Distance', 'Moving_Energy', 'Static_Distance', 'Static_Energy', 'Detection_Distance','m0', 'm1', 'm2', 'm3', 'm4', 'm5', 'm6', 'm7', 'm8','s0', 's1', 's2', 's3', 's4', 's5', 's6', 's7', 's8'])

time.sleep(8)

for _ in range(100):
    info,moving_gates,static_gates = radar.get_data()
    if info and moving_gates and static_gates:
        status = info[0]
        moving_dist = info[1]
        moving_energy = info[2]
        static_dist = info[3]
        static_energy = info[4]
        dist = info[5]

        new_row = {
            'Status': status,
            'Moving_Distance': moving_dist,
            'Moving_Energy': moving_energy,
            'Static_Distance': static_dist,
            'Static_Energy': static_energy,
            'Detection_Distance': dist,
            'm0':moving_gates[0],
            'm1':moving_gates[1],
            'm2':moving_gates[2],
            'm3':moving_gates[3],
            'm4':moving_gates[4],
            'm5':moving_gates[5],
            'm6':moving_gates[6],
            'm7':moving_gates[7],
            'm8':moving_gates[8],
            's0':static_gates[0],
            's1':static_gates[1],
            's2':static_gates[2],
            's3':static_gates[3],
            's4':static_gates[4],
            's5':static_gates[5],
            's6':static_gates[6],
            's7':static_gates[7],
            's8':static_gates[8],
        }
        df = pd.concat([df, pd.DataFrame([new_row])], ignore_index=True)
    time.sleep(0.1)
df.to_csv(file_path, index=False)

radar.stop()