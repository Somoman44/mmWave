import matplotlib.pyplot as plt

import serial
import time

# --- CONFIGURATION ---
PORT = 'COM3'        # Change this to your specific port
BAUD = 256000        # Standard baud for LD2410C
PACKET_SIZE = 23     # Total bytes in Normal Mode

def parse_normal_packet(packet):
    """
    Parses the 23-byte LD2410C Normal Mode frame.
    Data offsets based on official protocol:
    Byte 8: Target Status
    Bytes 9-10: Moving Distance
    Byte 11: Moving Energy
    Bytes 12-13: Static Distance
    Byte 14: Static Energy
    """
    # Byte 8: Status (0:None, 1:Moving, 2:Static, 3:Both)
    status = packet[8]
    
    # Bytes 9-10: Moving Distance (Little Endian: Low byte + High byte * 256)
    mov_dist = packet[9] + (packet[10] << 8)
    
    # Byte 11: Moving Energy (0-100)
    mov_energy = packet[11]
    
    # Bytes 12-13: Static Distance
    stat_dist = packet[12] + (packet[13] << 8)
    
    # Byte 14: Static Energy (Breathing Energy)
    stat_energy = packet[14]
    
    return {
        "status": status,
        "moving_dist_cm": mov_dist,
        "moving_energy": mov_energy,
        "static_dist_cm": stat_dist,
        "static_energy": stat_energy
    }

def main():
    plt.ion() # Interactive mode ON
    fig, ax = plt.subplots(subplot_kw={'projection': 'polar'})
    ax.set_theta_zero_location("N") # 0 degrees at the top
    ax.set_thetamin(-60)            # LD2410 120-degree FOV
    ax.set_thetamax(60)
    ax.set_ylim(0, 600)
    target_dot, = ax.plot([], [], 'ro', markersize=10, label='Moving')
    breath_circle, = ax.plot([], [], 'bo', markersize=5, alpha=0.3, label='Static')

    try:
        ser = serial.Serial(PORT, BAUD, timeout=1)
        ser.flushInput() # Clear old data from the buffer
        print(f"Connected to {PORT}. Listening for packets...")

        start_time = time.perf_counter()

        while True:
            # 1. HUNT: Look for the first byte of the header (0xF4)
            if ser.read(1) == b'\xf4':
                # 2. CATCH: Verify the rest of the header (F3 F2 F1)
                header_rest = ser.read(3)
                if header_rest == b'\xf3\xf2\xf1':
                    # 3. READ: Since we have the 4-byte header, read the next 19 bytes
                    payload = ser.read(19)
                    full_packet = b'\xf4\xf3\xf2\xf1' + payload
                    
                    if len(full_packet) == PACKET_SIZE:
                        data = parse_normal_packet(full_packet)
                        #print(f"Status: {data['status']} | Mov: {data['moving_dist_cm']}cm ({data['moving_energy']}) | Stat: {data['static_dist_cm']}cm ({data['static_energy']}) {time.perf_counter()-start_time:.2f}s")
                        m,s = data["moving_dist_cm"], data["static_dist_cm"]
                        if m>0: # Moving present
                            target_dot.set_data([0], [m])
                        if s>0:
                            breath_circle.set_data([0], [s])
                        plt.pause(0.01)
                        fig.canvas.draw()
                    
    except KeyboardInterrupt:
        print("\nStopping...")
    except Exception as e:
        print(f"Error: {e}")
    finally:
        if 'ser' in locals():
            ser.close()

if __name__ == "__main__":
    main()



