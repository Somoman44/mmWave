from LD2410 import *
import time
import logging
logging.disable(logging.CRITICAL)
#logging.disable(logging.CRITICAL)
 # This hides DEBUG and INFO logs
radar = LD2410(port='COM3')
radar.enable_engineering_mode()
radar.start()

for _ in range(100):
    basic_info, moving_gates, static_gates = radar.get_data()

    if basic_info and moving_gates and static_gates:
        status = basic_info[0]  # 03 = Both, 01 = Moving
        dist = basic_info[5]    # Detection Distance
        

        # Access specific gates for your Boxing vs Jumping logic (use 0-based indices safely)
        gate1_move = moving_gates[0] if len(moving_gates) > 0 else None
        gate2_move = moving_gates[1] if len(moving_gates) > 1 else None
        gate1_static = static_gates[0] if len(static_gates) > 0 else None

        print(static_gates)

    time.sleep(0.1)

radar.stop()