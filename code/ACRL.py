import sys
import os
import platform
import time  # [CI3 change] for respawn_listener's sleep

# The name of the app (ACRL: Assetto Corsa Reinforcement Learning)
APP_NAME = 'ACRL'
APP_DIR = 'apps/python/{}'.format(APP_NAME)

# Add the third party libraries to the path BEFORE importing anything that
# needs them (socket, ctypes, sim_info, IS_ACUtil).
if platform.architecture()[0] == "64bit":
    sysdir = "stdlib64"
else:
    sysdir = "stdlib"
sys.path.insert(0, APP_DIR)
sys.path.insert(0, os.path.join(APP_DIR, 'third_party'))
sys.path.insert(0, os.path.join(APP_DIR, 'third_party', sysdir))
os.environ['PATH'] += ";."

import ac  # noqa: E402

# [CI3 change] AC's built-in Python 3.3 has no 'idna' codec. Sockets need it to encode
# string host names: IS_ACUtil.sendCMD() sends the F10 respawn commands to
# ('localhost', 9666) and failed with "LookupError: unknown encoding: idna", which
# silently killed respawn_listener, so F10 did nothing. Map 'idna' to plain ASCII
# (enough for 'localhost' and IP addresses).
import codecs  # noqa: E402


def _idna_as_ascii(name):
    if name == 'idna':
        return codecs.lookup('ascii')
    return None


codecs.register(_idna_as_ascii)

# Import everything else, and if anything fails, write the full traceback to
# apps/python/ACRL/acrl_error.txt and to py_log.txt so it is easy to find.
try:
    import socket  # noqa: E402
    import threading  # noqa: E402
    import ac_api.car_info as ci  # noqa: E402
    import ac_api.input_info as ii  # noqa: E402
    import ac_api.lap_info as li  # noqa: E402
    from IS_ACUtil import *  # noqa: E402,F401,F403
except Exception:
    import traceback
    _tb = traceback.format_exc()
    try:
        with open(os.path.join(APP_DIR, 'acrl_error.txt'), 'w') as _f:
            _f.write(_tb)
    except Exception:
        pass
    ac.log("[ACRL] IMPORT FAILED:\n" + _tb)
    raise

# Training enabled flag
training = False
completed = False

# Socket variables
# HOST = "127.0.0.1"  # The server's hostname or IP address
# [CI3 change] bytes, not str: AC's built-in Python has no 'idna' codec, which
# socket.connect() needs to encode a str host ("LookupError: unknown encoding: idna").
HOST = b"127.0.0.1"
PORT = 65431  # The port used by the server
sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
connected = False
# Socket thread
t_sock = None

# Respawn thread
t_res = None
RES_KEY = 121  # F10

# Label & button variables
label_model_info = None
btn_start = None

# [CI3 change] Auto-start: while training is off, try to connect to main.py every
# AUTO_START_INTERVAL seconds, so the 'Start Training' button is not needed (the
# app window can end up off-screen after a resolution change). Runs in its own thread
# (like respawn_listener), so it works while the pit menu is open. False = old behavior.
AUTO_START = True
AUTO_START_INTERVAL = 2.0

# [CI3 change] Lock the helicopter (top-down) camera only while training and only
# while the car is out of the pit box. Forcing it on every frame kept the pit menu's
# Drive button (and the F10 'start driving' command) from taking the car out.
# False = never touch the camera.
LOCK_CAMERA = True
t_auto = None


def acMain(ac_version):
    """
    The main function of the app, called on app start.
    :param ac_version: The version of Assetto Corsa as a string.
    """
    global label_model_info, btn_start, t_res
    ac.console("[ACRL] Initializing...")

    # Create the app window
    APP_WINDOW = ac.newApp(APP_NAME)
    ac.setSize(APP_WINDOW, 320, 140)
    ac.setTitle(APP_WINDOW, APP_NAME +
                ": Reinforcement Learning")

    # Background fully black
    ac.setBackgroundOpacity(APP_WINDOW, 1)

    # Info label
    label_model_info = ac.addLabel(
        APP_WINDOW, "Training: " + str(training) + "\nClick start to begin!")
    ac.setPosition(label_model_info, 320/2, 40)
    ac.setFontAlignment(label_model_info, "center")

    # Start button
    btn_start = ac.addButton(APP_WINDOW, "Start Training")
    ac.setPosition(btn_start, 20, 90)
    ac.setSize(btn_start, 280, 30)
    ac.addOnClickedListener(btn_start, start)
    ac.setVisible(btn_start, 1)

    # Start the respawn listener thread
    t_res = threading.Thread(target=respawn_listener)
    t_res.start()

    # [CI3 change] Start the auto-start thread (see AUTO_START above)
    global t_auto
    if AUTO_START:
        t_auto = threading.Thread(target=auto_start_loop)
        t_auto.daemon = True
        t_auto.start()

    ac.console("[ACRL] Initialized")
    return APP_NAME


def acUpdate(deltaT):
    """
    The update function of the app, called every frame.
    :param deltaT: The time since the last frame as a float.
    """
    # Update the model info label
    global completed, training
    if completed:
        ac.setText(label_model_info, "Training completed!" +
                   "\nRestart to train again!")
    else:
        ac.setText(label_model_info, "Training: " + str(training))

    # if ac.getCameraMode() != 4:
    #     # Lock the camera mode to helicopter
    #     ac.setCameraMode(4)
    # [CI3 change] see LOCK_CAMERA above
    if LOCK_CAMERA and training and not _car_in_pit():
        if ac.getCameraMode() != 4:
            # Lock the camera mode to helicopter
            ac.setCameraMode(4)


def acShutdown():
    """
    The shutdown function of the app, called on app close.
    """
    global training
    training = False
    try:
        stop()
        t_res.join()
        t_sock.join()
    except:
        pass
    ac.console("[ACRL] Shutting down...")


def start(*args):
    """
    The function called when the start button is pressed.
    :param args: The arguments passed to the function.
    """
    global btn_start, training, connected, t_sock
    if not connect():
        ac.console("[ACRL] Didn't start model, could not connect to socket!")
        connected = False
        training = False
        return

    ac.console("[ACRL] Starting model...")

    ac.setVisible(btn_start, 0)
    training = True

    # Start the socket listener thread
    if t_sock is None:
        t_sock = threading.Thread(target=sock_listener)
    t_sock.start()


def stop(*args):
    """
    The function called when the training has stopped.
    :param args: The arguments passed to the function.
    """
    global btn_start, training, sock, connected, t_sock, completed

    ac.console("[ACRL] Stopping model...")
    sock.close()
    connected = False
    training = False
    completed = True


def connect():
    """
    Attempts to connect to the socket server.
    """
    global sock, connected
    if connected:
        return True
    try:
        sock.connect((HOST, PORT))
        connected = True
        ac.console("[ACRL] Socket connection successful!")
        return True
    # except:
    except Exception as e:  # [CI3 change] log why the connection failed
        ac.console("[ACRL] Socket could not connect to host...")
        ac.log("[ACRL] connect() failed: " + repr(e))  # [CI3 change]
        return False


def auto_start_loop():
    """
    [CI3 change] Keeps trying to connect to main.py until training starts.
    """
    global sock
    import time
    attempts = 0
    ac.log("[ACRL] Auto-start: waiting for main.py on {}:{}".format(HOST, PORT))
    while not training and not completed:
        attempts += 1
        start()
        if training:
            ac.log("[ACRL] Auto-start: connected after {} attempt(s)".format(attempts))
            break
        # A failed connect() can leave the socket unusable; use a fresh one
        try:
            sock.close()
        except Exception:
            pass
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        if attempts == 1 or attempts % 30 == 0:
            ac.log("[ACRL] Auto-start: main.py not reachable yet (attempt {})".format(attempts))
        time.sleep(AUTO_START_INTERVAL)


def _car_in_pit():
    """
    [CI3 change] True while the player's car is in the pit box (False if unknown).
    """
    try:
        return bool(ac.isCarInPit(0))
    except Exception:
        return False


def respawn_listener():
    """
    Listens for particular key press and will respawn the car at the finish line when pressed.
    """
    global completed
    while not completed:
        if getKeyState(RES_KEY):
            ac.console("[ACRL] Respawning...")
            # Restart to session menu
            sendCMD(68)
            # Start the lap + driving
            sendCMD(69)
        # [CI3 change] don't busy-wait: on a slow VM the tight loop starves the game
        time.sleep(0.01)


def sock_listener():
    global sock, training
    while True:

        # If not training, don't do anything
        if not training:
            break

        # If the socket is not connected, try to connect
        if not connect():
            ac.console(
                "[ACRL] Socket could not connect to host in acUpdate, stopping training!")
            stop()
            break

        # Receive signals from the socket
        data = sock.recv(1024)
        if not data:
            ac.console("[ACRL] Received stop signal, stopping training...")
            stop()
            break
        ac.console("[ACRL] Received request, responding with game data...")

        # Get the data from the game
        track_progress = ci.get_location()
        speed_kmh = ci.get_speed()
        world_loc = ci.get_world_location()
        throttle = ii.get_gas_input()
        brake = ii.get_brake_input()
        steer = ii.get_steer_input()
        lap_time = li.get_current_lap_time()
        lap_invalid = li.get_invalid()
        lap_count = li.get_lap_count()
        velocity = ci.get_velocity()

        # Turn the data into a string
        data = "track_progress:" + str(track_progress) + "," + "speed_kmh:" + str(speed_kmh) + "," + "world_loc[0]:" + str(world_loc[0]) + "," + "world_loc[1]:" + str(world_loc[1]) + "," + "world_loc[2]:" + str(world_loc[2]) + "," + "throttle:" + str(
            throttle) + "," + "brake:" + str(brake) + "," + "steer:" + str(steer) + "," + "lap_time:" + str(lap_time) + "," + "lap_invalid:" + str(lap_invalid) + "," + "lap_count:" + str(lap_count) + "," + "velocity[0]:" + str(velocity[0]) + "," + "velocity[1]:" + str(velocity[1]) + "," + "velocity[2]:" + str(velocity[2])

        # Send the data in bytes
        sock.sendall(str.encode(data))
