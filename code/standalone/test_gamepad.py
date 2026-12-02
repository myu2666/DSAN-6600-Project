"""
Quick check that Assetto Corsa receives input from the virtual gamepad.

Usage (from the standalone folder, with AC in a session and the car on track):
    python test_gamepad.py
Then click into the Assetto Corsa window within 5 seconds and watch the car.
"""
import time
import vgamepad

pad = vgamepad.VX360Gamepad()

# Tap A so the game registers the controller
pad.press_button(button=vgamepad.XUSB_BUTTON.XUSB_GAMEPAD_A)
pad.update()
time.sleep(0.5)
pad.release_button(button=vgamepad.XUSB_BUTTON.XUSB_GAMEPAD_A)
pad.update()

print("Virtual Xbox 360 controller created. Switch to Assetto Corsa now...")
for i in range(5, 0, -1):
    print(i)
    time.sleep(1)

print("Full throttle for 3 s")
pad.right_trigger_float(value_float=1.0)
pad.update()
time.sleep(3)

print("Steer left 1 s, right 1 s")
pad.left_joystick_float(x_value_float=-1.0, y_value_float=0.0)
pad.update()
time.sleep(1)
pad.left_joystick_float(x_value_float=1.0, y_value_float=0.0)
pad.update()
time.sleep(1)

print("Release throttle, full brake for 2 s")
pad.right_trigger_float(value_float=0.0)
pad.left_joystick_float(x_value_float=0.0, y_value_float=0.0)
pad.left_trigger_float(value_float=1.0)
pad.update()
time.sleep(2)

pad.reset()
pad.update()
print("Done. If the car did not move, the game is not reading this controller.")
