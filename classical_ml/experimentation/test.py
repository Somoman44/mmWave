import serial

# Configure the port
port = "COM3"
baud = 256000

try:
    # Open the connection
    ser = serial.Serial(port, baud, timeout=1)
    print(f"Listening to LD2410C on {port}...")

    while True:
        # Read a small chunk of data
        if ser.in_waiting > 0:
            raw_data = ser.read(ser.in_waiting)
            # Look for the 'F4 F3 F2 F1' frame header
            hex_out = raw_data.hex(' ').upper()
            print(f"Data Received: {hex_out}")

except Exception as e:
    print(f"Error: {e}")
finally:
    if 'ser' in locals():
        ser.close()