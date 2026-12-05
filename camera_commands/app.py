import math
import queue
from pathlib import Path
import threading
import time
import tkinter as tk
from tkinter import ttk, messagebox

import cv2
import numpy as np

# Virtual-camera support is optional: Windows Application Control can block
# pyvirtualcam's native OBS DLL even when the rest of the app is safe to run.
try:
    import pyvirtualcam
    PYVIRTUALCAM_AVAILABLE = True
    PYVIRTUALCAM_ERROR = None
except Exception as exc:
    pyvirtualcam = None
    PYVIRTUALCAM_AVAILABLE = False
    PYVIRTUALCAM_ERROR = str(exc)

try:
    from pynput import mouse
    PYNPUT_AVAILABLE = True
except Exception:
    PYNPUT_AVAILABLE = False

try:
    import mediapipe as mp
    MEDIAPIPE_AVAILABLE = hasattr(mp, "tasks")
except Exception:
    mp = None
    MEDIAPIPE_AVAILABLE = False

MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "hand_landmarker.task"
HAND_CONNECTIONS = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (0, 17), (17, 18), (18, 19), (19, 20),
)

try:
    import sounddevice as sd
    SOUNDDEVICE_AVAILABLE = True
except Exception:
    sd = None
    SOUNDDEVICE_AVAILABLE = False


class StringSynth:
    """Small local plucked-string synthesizer. No sound files or online service needed."""

    def __init__(self, sample_rate=44100):
        self.sample_rate = sample_rate
        self.frequency = 220.0
        self.volume = 0.35
        self.phase = 0.0
        self.samples_since_pluck = sample_rate * 10
        self.lock = threading.Lock()
        self.stream = None

    def start(self):
        if not SOUNDDEVICE_AVAILABLE:
            raise RuntimeError("sounddevice is not installed")
        if self.stream is not None:
            return
        self.stream = sd.OutputStream(
            samplerate=self.sample_rate,
            channels=1,
            dtype="float32",
            callback=self._audio_callback,
            blocksize=512,
        )
        self.stream.start()

    def set_frequency(self, frequency):
        with self.lock:
            self.frequency = float(max(45.0, min(1400.0, frequency)))

    def pluck(self):
        with self.lock:
            self.samples_since_pluck = 0

    def _audio_callback(self, outdata, frames, time_info, status):
        with self.lock:
            frequency = self.frequency
            volume = self.volume
            phase = self.phase
            start_sample = self.samples_since_pluck
            self.samples_since_pluck += frames

        positions = np.arange(frames, dtype=np.float64)
        phases = phase + (2.0 * math.pi * frequency / self.sample_rate) * positions
        elapsed = start_sample + positions
        envelope = np.exp(-elapsed / (self.sample_rate * 0.95))
        signal = (np.sin(phases) + 0.28 * np.sin(2 * phases) + 0.10 * np.sin(3 * phases))
        signal = signal * envelope * volume * 0.42
        outdata[:, 0] = signal.astype(np.float32)

        with self.lock:
            self.phase = float((phase + (2.0 * math.pi * frequency / self.sample_rate) * frames) % (2.0 * math.pi))

    def stop(self):
        if self.stream is not None:
            try:
                self.stream.stop()
                self.stream.close()
            finally:
                self.stream = None


class CameraCommands:
    def __init__(self, root):
        self.root = root
        self.root.title("Camera Commands")
        self.root.geometry("510x790")
        self.root.minsize(460, 690)
        self.cap = None
        self.virtual_cam = None
        self.running = False
        self.worker = None
        self.frozen = False
        self.frozen_frame = None
        self.latest_frame = None
        self.lock = threading.Lock()
        self.mouse_listener = None
        self.camera_index = tk.IntVar(value=0)
        self.pixelate = tk.BooleanVar(value=False)
        self.invert = tk.BooleanVar(value=False)
        self.pixel_size = tk.IntVar(value=12)
        self.global_mouse = tk.BooleanVar(value=False)
        self.hand_tracking = tk.BooleanVar(value=False)
        self.music_volume = tk.DoubleVar(value=0.35)
        self.status = tk.StringVar(value="Not running")
        self.music_mode = False
        self.last_clap_time = 0.0
        self.previous_palm_distance = None
        self.last_pluck_time = 0.0
        self.previous_index_tips = {}
        self.persistent_strings = []
        self.active_string = None
        self.was_two_pinching = False
        self.string_hover_active = set()
        self.menu_anchor = None
        self.menu_open = False
        self.menu_hover = None
        self.menu_open_started = 0.0
        self.single_pinch_since = None
        self.pinch_states = {}
        self.undo_stack = []
        self.redo_stack = []
        self.sound_menu = False
        self.audio_muted = False
        self.synth = StringSynth()
        self.preview_queue = queue.Queue(maxsize=1)
        self.ui_actions = queue.Queue()
        self.worker_error = None
        self.preview_window = None
        self.preview_label = None
        self.preview_photo = None
        self._build_ui()
        self.root.protocol("WM_DELETE_WINDOW", self.close)
        self.root.after(33, self._preview_tick)

    def _build_ui(self):
        style = ttk.Style()
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass
        outer = ttk.Frame(self.root, padding=18)
        outer.pack(fill="both", expand=True)
        ttk.Label(outer, text="CAMERA COMMANDS", font=("Segoe UI", 19, "bold")).pack(anchor="w")
        ttk.Label(outer, text="Live effects • Freeze • Hand tracking • Music mode",
                  foreground="#666").pack(anchor="w", pady=(0, 14))

        camera_row = ttk.Frame(outer)
        camera_row.pack(fill="x", pady=4)
        ttk.Label(camera_row, text="Camera device index").pack(side="left")
        ttk.Spinbox(camera_row, from_=0, to=20, width=6, textvariable=self.camera_index).pack(side="right")

        ttk.Separator(outer).pack(fill="x", pady=10)
        ttk.Label(outer, text="VIDEO EFFECTS", font=("Segoe UI", 10, "bold")).pack(anchor="w")
        ttk.Checkbutton(outer, text="Pixelate", variable=self.pixelate).pack(anchor="w", pady=3)
        ttk.Label(outer, text="Pixel block size").pack(anchor="w")
        ttk.Scale(outer, from_=2, to=40, variable=self.pixel_size, orient="horizontal").pack(fill="x")
        ttk.Checkbutton(outer, text="Invert colors", variable=self.invert).pack(anchor="w", pady=3)

        ttk.Separator(outer).pack(fill="x", pady=10)
        ttk.Label(outer, text="FRAME CONTROL", font=("Segoe UI", 10, "bold")).pack(anchor="w")
        buttons = ttk.Frame(outer)
        buttons.pack(fill="x", pady=7)
        ttk.Button(buttons, text="Freeze", command=self.freeze).pack(side="left", expand=True, fill="x", padx=(0, 4))
        ttk.Button(buttons, text="Unfreeze", command=self.unfreeze).pack(side="left", expand=True, fill="x", padx=4)
        ttk.Button(buttons, text="Step 1 frame", command=self.step_frame).pack(side="left", expand=True, fill="x", padx=(4, 0))

        ttk.Separator(outer).pack(fill="x", pady=10)
        ttk.Label(outer, text="HAND TRACKING + MUSIC", font=("Segoe UI", 10, "bold")).pack(anchor="w")
        ttk.Checkbutton(outer, text="Track hands (21 landmarks per hand)",
                        variable=self.hand_tracking, command=self.toggle_hand_tracking).pack(anchor="w", pady=3)
        self.music_label = ttk.Label(outer, text="Music mode: OFF • Clap to toggle it")
        self.music_label.pack(anchor="w", pady=(2, 4))
        ttk.Label(outer, text="Music volume").pack(anchor="w")
        volume = ttk.Scale(outer, from_=0.0, to=1.0, variable=self.music_volume,
                           orient="horizontal", command=self._set_music_volume)
        volume.pack(fill="x")
        ttk.Label(
            outer,
            text="Pinch both hands to create strings. Pinch one hand for the radial menu: undo, redo, remove, clear, and sound. "
                 "Hover a fingertip over a string to play it. Clap toggles Music Mode.",
            foreground="#666", wraplength=455, justify="left"
        ).pack(anchor="w", pady=(5, 2))

        if not MEDIAPIPE_AVAILABLE:
            ttk.Label(outer, text="MediaPipe Tasks is unavailable. Re-run run_windows.bat.", foreground="#a55").pack(anchor="w")
        elif not MODEL_PATH.is_file():
            ttk.Label(outer, text="Hand model missing. Close the app and re-run run_windows.bat.", foreground="#a55").pack(anchor="w")
        if not SOUNDDEVICE_AVAILABLE:
            ttk.Label(outer, text="Install sounddevice to hear the virtual string.", foreground="#a55").pack(anchor="w")

        ttk.Separator(outer).pack(fill="x", pady=10)
        ttk.Checkbutton(outer, text="Enable global mouse controls (Left = freeze, Right = unfreeze)",
                        variable=self.global_mouse, command=self.toggle_mouse).pack(anchor="w", pady=3)
        if not PYNPUT_AVAILABLE:
            ttk.Label(outer, text="Install pynput to enable global mouse controls.", foreground="#a55").pack(anchor="w")

        ttk.Separator(outer).pack(fill="x", pady=10)
        ttk.Button(outer, text="Open camera preview", command=self._open_preview).pack(fill="x", pady=4)
        ttk.Button(outer, text="Start camera", command=self.start).pack(fill="x", pady=4)
        ttk.Button(outer, text="Stop camera", command=self.stop).pack(fill="x", pady=4)
        ttk.Label(outer, textvariable=self.status, wraplength=455).pack(anchor="w", pady=(10, 4))
        ttk.Label(outer, text="Shortcuts: F = one frame • Space = toggle freeze • Esc = quit",
                  foreground="#666", wraplength=455).pack(anchor="w", pady=3)

        self.root.bind("<KeyPress-f>", lambda _e: self.step_frame())
        self.root.bind("<KeyPress-F>", lambda _e: self.step_frame())
        self.root.bind("<space>", lambda _e: self.toggle_freeze())
        self.root.bind("<Escape>", lambda _e: self.close())


    def _open_preview(self):
        if self.preview_window is not None and self.preview_window.winfo_exists():
            self.preview_window.deiconify()
            self.preview_window.lift()
            return
        self.preview_window = tk.Toplevel(self.root)
        self.preview_window.title("Camera Commands • Live Preview")
        self.preview_window.geometry("820x620")
        self.preview_window.minsize(480, 360)
        self.preview_window.protocol("WM_DELETE_WINDOW", self._close_preview)
        self.preview_label = ttk.Label(
            self.preview_window,
            text="Camera preview will appear here. Press Start camera.",
            anchor="center",
            justify="center",
        )
        self.preview_label.pack(fill="both", expand=True, padx=10, pady=10)

    def _close_preview(self):
        if self.preview_window is not None and self.preview_window.winfo_exists():
            self.preview_window.destroy()
        self.preview_window = None
        self.preview_label = None
        self.preview_photo = None

    def _queue_preview_frame(self, frame):
        # Keep only the newest frame so the UI never builds up a backlog.
        try:
            self.preview_queue.put_nowait(frame.copy())
        except queue.Full:
            try:
                self.preview_queue.get_nowait()
            except queue.Empty:
                pass
            try:
                self.preview_queue.put_nowait(frame.copy())
            except queue.Full:
                pass

    def _preview_tick(self):
        while True:
            try:
                action, value = self.ui_actions.get_nowait()
            except queue.Empty:
                break
            if action == "music":
                self._set_music_mode(value)
            elif action == "freeze":
                self.freeze()
            elif action == "unfreeze":
                self.unfreeze()
            elif action == "menu":
                self._apply_menu_action(value)

        if self.worker_error:
            error = self.worker_error
            self.worker_error = None
            self.running = False
            if self.cap is not None:
                self.cap.release()
                self.cap = None
            if self.virtual_cam is not None:
                self.virtual_cam.close()
                self.virtual_cam = None
            self.status.set(f"Camera stopped because of an error: {error}")

        try:
            frame = self.preview_queue.get_nowait()
        except queue.Empty:
            frame = None

        if frame is not None and self.preview_window is not None and self.preview_window.winfo_exists():
            try:
                height, width = frame.shape[:2]
                scale = min(780.0 / width, 540.0 / height, 1.0)
                view_w = max(1, int(width * scale))
                view_h = max(1, int(height * scale))
                if scale < 1.0:
                    frame = cv2.resize(frame, (view_w, view_h), interpolation=cv2.INTER_AREA)
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                ok, encoded = cv2.imencode(".ppm", rgb)
                if ok:
                    self.preview_photo = tk.PhotoImage(data=encoded.tobytes(), format="PPM")
                    self.preview_label.configure(image=self.preview_photo, text="")
            except tk.TclError:
                pass
        if self.root.winfo_exists():
            self.root.after(33, self._preview_tick)

    def _set_music_volume(self, _value=None):
        with self.synth.lock:
            self.synth.volume = float(self.music_volume.get())

    def toggle_hand_tracking(self):
        if self.hand_tracking.get() and (not MEDIAPIPE_AVAILABLE or not MODEL_PATH.is_file()):
            self.hand_tracking.set(False)
            messagebox.showerror(
                "Hand tracking unavailable",
                "MediaPipe Tasks or its hand model is missing. Close the app and run run_windows.bat again."
            )
            return
        if self.hand_tracking.get():
            self.status.set("Hand tracking enabled. Start the camera, then clap to enter Music Mode.")
        else:
            self._set_music_mode(False)
            self.status.set("Hand tracking disabled.")

    def _set_music_mode(self, enabled):
        self.music_mode = bool(enabled)
        self.previous_index_tips.clear()
        self.persistent_strings.clear()
        self.active_string = None
        self.was_two_pinching = False
        self.string_hover_active.clear()
        self.menu_anchor = None
        self.menu_open = False
        self.menu_hover = None
        self.sound_menu = False
        self.undo_stack.clear()
        self.redo_stack.clear()
        if self.music_mode:
            try:
                self.synth.start()
                self._set_music_volume()
                self.music_label.configure(text="Music mode: ON • Pinch both hands to make a string")
                self.status.set("MUSIC MODE ON — pinch thumb and index finger on both hands.")
            except Exception as exc:
                self.music_mode = False
                self.music_label.configure(text="Music mode: OFF • Audio device unavailable")
                self.status.set(f"Could not start audio: {exc}")
        else:
            self.synth.stop()
            self.music_label.configure(text="Music mode: OFF • Clap to toggle it")
            self.status.set("Music mode off.")

    def start(self):
        if self.running:
            return
        index = self.camera_index.get()
        cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
        if not cap.isOpened():
            cap.release()
            messagebox.showerror("Camera unavailable", f"Could not open camera index {index}. Try another index.")
            return
        ok, frame = cap.read()
        if not ok:
            cap.release()
            messagebox.showerror("Camera error", "The camera opened but did not return a frame.")
            return
        height, width = frame.shape[:2]
        virtual_cam = None
        virtual_error = PYVIRTUALCAM_ERROR if not PYVIRTUALCAM_AVAILABLE else None
        if PYVIRTUALCAM_AVAILABLE:
            try:
                virtual_cam = pyvirtualcam.Camera(width=width, height=height, fps=30, print_fps=False)
            except Exception as exc:
                virtual_error = str(exc)
        self.cap = cap
        self.virtual_cam = virtual_cam
        self.running = True
        self.frozen = False
        self.frozen_frame = None
        if virtual_cam is not None:
            self.status.set(f"Running: camera {index} → {virtual_cam.device}")
        else:
            self.status.set("Preview-only mode: webcam and effects are running, but virtual-camera output is blocked. "
                            f"Windows/pyvirtualcam: {virtual_error}")
        self._open_preview()
        self.worker = threading.Thread(target=self._video_loop, daemon=True)
        self.worker.start()

    def _process(self, frame):
        output = frame.copy()
        if self.pixelate.get():
            h, w = output.shape[:2]
            block = max(2, int(self.pixel_size.get()))
            small_w = max(1, w // block)
            small_h = max(1, h // block)
            output = cv2.resize(output, (small_w, small_h), interpolation=cv2.INTER_LINEAR)
            output = cv2.resize(output, (w, h), interpolation=cv2.INTER_NEAREST)
        if self.invert.get():
            output = cv2.bitwise_not(output)
        return output

    @staticmethod
    def _point(landmark, width, height):
        return (int(landmark.x * width), int(landmark.y * height))

    def _draw_hand_skeleton(self, frame, landmarks):
        height, width = frame.shape[:2]
        points = [self._point(point, width, height) for point in landmarks]
        for start, end in HAND_CONNECTIONS:
            cv2.line(frame, points[start], points[end], (80, 220, 255), 2, cv2.LINE_AA)
        for point in points:
            cv2.circle(frame, point, 4, (255, 170, 40), -1, cv2.LINE_AA)
        return points

    def _apply_menu_action(self, action_data):
        action, menu_point = action_data if isinstance(action_data, tuple) else (action_data, None)
        if action == "UNDO" and self.undo_stack:
            self.redo_stack.append(list(self.persistent_strings))
            self.persistent_strings = self.undo_stack.pop()
        elif action == "REDO" and self.redo_stack:
            self.undo_stack.append(list(self.persistent_strings))
            self.persistent_strings = self.redo_stack.pop()
        elif action == "REMOVE" and self.persistent_strings:
            self.undo_stack.append(list(self.persistent_strings))
            self.redo_stack.clear()
            if menu_point is None:
                self.persistent_strings.pop()
            else:
                mx, my = menu_point
                nearest = min(
                    range(len(self.persistent_strings)),
                    key=lambda i: math.hypot(
                        (self.persistent_strings[i][0][0] + self.persistent_strings[i][1][0]) / 2 - mx,
                        (self.persistent_strings[i][0][1] + self.persistent_strings[i][1][1]) / 2 - my,
                    ),
                )
                self.persistent_strings.pop(nearest)
        elif action == "CLEAR" and self.persistent_strings:
            self.undo_stack.append(list(self.persistent_strings))
            self.redo_stack.clear()
            self.persistent_strings.clear()
        elif action == "SOUND":
            self.sound_menu = True
        elif action == "BACK":
            self.sound_menu = False
        elif action == "MUTE":
            with self.synth.lock:
                self.synth.volume = 0.0 if self.synth.volume > 0 else float(self.music_volume.get())
                self.audio_muted = self.synth.volume == 0.0
        elif action in ("VOL-", "VOL+"):
            with self.synth.lock:
                delta = -0.05 if action == "VOL-" else 0.05
                self.synth.volume = max(0.0, min(1.0, self.synth.volume + delta))
                self.audio_muted = self.synth.volume == 0.0

    def _handle_hands(self, frame, hand_landmarks_list):
        height, width = frame.shape[:2]
        hand_points = [self._draw_hand_skeleton(frame, hand) for hand in (hand_landmarks_list or [])]

        # A clap is detected when two palm centers rapidly move together.
        if len(hand_points) >= 2:
            palm_a = np.mean([hand_points[0][0], hand_points[0][9]], axis=0)
            palm_b = np.mean([hand_points[1][0], hand_points[1][9]], axis=0)
            palm_distance = float(np.linalg.norm(palm_a - palm_b) / max(width, height))
            now = time.monotonic()
            closing = (self.previous_palm_distance is not None
                       and palm_distance < self.previous_palm_distance - 0.025)
            if palm_distance < 0.16 and closing and now - self.last_clap_time > 1.4:
                self.last_clap_time = now
                self.ui_actions.put(("music", not self.music_mode))
            self.previous_palm_distance = palm_distance
        else:
            self.previous_palm_distance = None

        if not self.music_mode:
            return

        hand_pinches = []
        for hand_id, points in enumerate(hand_points[:2]):
            thumb_tip = np.array(points[4], dtype=np.float32)
            index_tip = np.array(points[8], dtype=np.float32)
            # Scale the pinch gap to the user's palm, so camera distance and hand size
            # do not make ordinary hand poses trigger the menu.
            palm_width = float(np.linalg.norm(np.array(points[5], dtype=np.float32) -
                                              np.array(points[17], dtype=np.float32)))
            pinch_ratio = float(np.linalg.norm(thumb_tip - index_tip) / max(1.0, palm_width))
            was_pinched = self.pinch_states.get(hand_id, False)
            pinched = pinch_ratio < (0.30 if was_pinched else 0.23)
            self.pinch_states[hand_id] = pinched
            hand_pinches.append((pinched, (thumb_tip + index_tip) / 2.0))

        now = time.monotonic()
        pinched_hands = [point for pinched, point in hand_pinches if pinched]
        # A single-hand menu needs a deliberate hold. If both hands pinch, the
        # two-hand string gesture always wins immediately.
        menu_candidate = len(pinched_hands) == 1
        if menu_candidate:
            if self.single_pinch_since is None:
                self.single_pinch_since = now
        else:
            self.single_pinch_since = None
        menu_gesture = (menu_candidate and self.single_pinch_since is not None
                        and now - self.single_pinch_since >= 0.42)
        menu_hand = pinched_hands[0] if menu_gesture else None

        if menu_gesture and menu_hand is not None:
            moving = menu_hand
            if not self.menu_open:
                self.menu_open = True
                self.menu_open_started = now
                self.menu_anchor = tuple(np.round(moving).astype(int))
                self.menu_hover = None
            dx = float(moving[0] - self.menu_anchor[0])
            dy = float(moving[1] - self.menu_anchor[1])
            if math.hypot(dx, dy) > 32:
                angle = math.atan2(dy, dx)
                options = ["MUTE", "VOL-", "VOL+", "BACK"] if self.sound_menu else ["UNDO", "REDO", "REMOVE", "CLEAR", "SOUND"]
                sector = int(round((angle + math.pi) / (2 * math.pi / len(options)))) % len(options)
                self.menu_hover = options[sector]
            else:
                self.menu_hover = None
        elif self.menu_open:
            selected = self.menu_hover
            selected_near = self.menu_anchor
            self.menu_open = False
            self.menu_anchor = None
            self.menu_hover = None
            if selected:
                self.ui_actions.put(("menu", (selected, selected_near)))

        if self.menu_open and self.menu_anchor is not None:
            center = self.menu_anchor
            options = ["MUTE", "VOL-", "VOL+", "BACK"] if self.sound_menu else ["UNDO", "REDO", "REMOVE", "CLEAR", "SOUND"]
            elapsed = max(0.0, now - self.menu_open_started)
            pulse = 4.0 * (0.5 + 0.5 * math.sin(elapsed * 5.5))
            radius = int(92 + pulse)
            orbit = elapsed * 0.22
            cv2.circle(frame, center, radius + 9, (90, 65, 150), 2, cv2.LINE_AA)
            cv2.circle(frame, center, radius, (28, 28, 35), -1, cv2.LINE_AA)
            cv2.circle(frame, center, radius, (235, 235, 245), 2, cv2.LINE_AA)
            cv2.circle(frame, center, 9, (190, 150, 255), -1, cv2.LINE_AA)
            for index, label in enumerate(options):
                angle = -math.pi + index * (2 * math.pi / len(options)) + orbit
                point = (int(center[0] + 68 * math.cos(angle)), int(center[1] + 68 * math.sin(angle)))
                selected = self.menu_hover == label
                color = (70, 220, 130) if selected else (220, 220, 230)
                dot_radius = 29 if selected else 24
                if selected:
                    cv2.circle(frame, point, 36, (80, 170, 110), 2, cv2.LINE_AA)
                cv2.circle(frame, point, dot_radius, color, -1, cv2.LINE_AA)
                size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.36, 1)[0]
                cv2.putText(frame, label, (point[0] - size[0] // 2, point[1] + 4),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.36, (20, 20, 25), 1, cv2.LINE_AA)
            cv2.putText(frame, "MOVE PINCH TO OPTION • RELEASE TO SELECT",
                        (max(8, center[0] - 145), min(height - 12, center[1] + 125)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.43, (255, 255, 255), 1, cv2.LINE_AA)
            return

        pinch_points = [point for pinched, point in hand_pinches if pinched]
        two_pinching = len(pinch_points) == 2

        # Releasing both pinches saves the new string and records an undo point.
        if two_pinching:
            start_pt = tuple(np.round(pinch_points[0]).astype(int))
            end_pt = tuple(np.round(pinch_points[1]).astype(int))
            length_px = float(np.linalg.norm(np.array(end_pt, dtype=np.float32) -
                                             np.array(start_pt, dtype=np.float32)))
            if length_px >= 12:
                normalized = min(1.0, max(0.0, length_px / max(1.0, math.hypot(width, height))))
                frequency = 1100.0 * ((65.0 / 1100.0) ** normalized)
                self.active_string = (start_pt, end_pt, frequency)
        elif self.was_two_pinching and self.active_string is not None:
            self.undo_stack.append(list(self.persistent_strings))
            if len(self.undo_stack) > 80:
                self.undo_stack.pop(0)
            self.redo_stack.clear()
            self.persistent_strings.append(self.active_string)
            self.active_string = None
            self.string_hover_active.clear()
        self.was_two_pinching = two_pinching

        palette = [
            (255, 105, 210), (80, 220, 255), (130, 255, 120),
            (255, 190, 70), (190, 130, 255), (80, 170, 255),
            (255, 130, 120), (180, 240, 100),
        ]

        def draw_string(string_data, string_index, active=False):
            p1, p2, frequency = string_data
            a = np.array(p1, dtype=np.float32)
            b = np.array(p2, dtype=np.float32)
            vector = b - a
            length = float(np.linalg.norm(vector))
            if length < 1:
                return
            perpendicular = np.array([-vector[1], vector[0]], dtype=np.float32) / length
            sag = min(22.0, max(5.0, length * 0.035))
            curve_points = []
            for step in range(25):
                t = step / 24.0
                point = a * (1.0 - t) + b * t + perpendicular * (math.sin(math.pi * t) * sag)
                curve_points.append(np.round(point).astype(np.int32))
            curve = np.array(curve_points, dtype=np.int32).reshape((-1, 1, 2))
            color = palette[string_index % len(palette)]
            cv2.polylines(frame, [curve], False, (35, 35, 35), 7 if active else 6, cv2.LINE_AA)
            cv2.polylines(frame, [curve], False, color, 3 if active else 2, cv2.LINE_AA)
            cv2.circle(frame, p1, 7, (235, 235, 235), -1, cv2.LINE_AA)
            cv2.circle(frame, p2, 7, (235, 235, 235), -1, cv2.LINE_AA)
            mid = tuple(np.round(curve_points[len(curve_points) // 2]).astype(int))
            label = f"{frequency:.0f} Hz" if not active else f"NEW STRING  {frequency:.0f} Hz"
            cv2.putText(frame, label, (mid[0] + 10, mid[1] - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 2, cv2.LINE_AA)
            return curve_points

        # Draw all saved strings and test fingertip distance against each curved line.
        finger_tips = [np.array(points[8], dtype=np.float32) for points in hand_points[:2]]
        hovered_now = set()
        for string_index, string_data in enumerate(self.persistent_strings):
            curve_points = draw_string(string_data, string_index)
            if not curve_points:
                continue
            hovering = False
            for tip in finger_tips:
                for curve_point in curve_points:
                    if float(np.linalg.norm(tip - curve_point) / max(width, height)) < 0.028:
                        hovering = True
                        break
                if hovering:
                    break
            if hovering:
                hovered_now.add(string_index)
                if string_index not in self.string_hover_active and now - self.last_pluck_time > 0.10:
                    self.synth.set_frequency(string_data[2])
                    self.synth.pluck()
                    self.last_pluck_time = now
                    p1, p2, _ = string_data
                    mid = ((p1[0] + p2[0]) // 2, (p1[1] + p2[1]) // 2)
                    cv2.putText(frame, "PLUCK!", (mid[0] + 8, mid[1] + 24),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (100, 255, 130), 2, cv2.LINE_AA)
        self.string_hover_active = hovered_now

        if self.active_string is not None:
            draw_string(self.active_string, len(self.persistent_strings), active=True)

        if not self.persistent_strings and self.active_string is None:
            cv2.putText(frame, "PINCH BOTH HANDS, STRETCH, THEN RELEASE TO ADD A STRING",
                        (18, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                        (255, 255, 255), 2, cv2.LINE_AA)
        elif self.active_string is not None:
            cv2.putText(frame, "RELEASE TO SAVE • PINCH AGAIN TO ADD ANOTHER",
                        (18, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                        (255, 255, 255), 2, cv2.LINE_AA)

        # Keep the original quick-flick pluck gesture while creating a new string.
        if two_pinching:
            for hand_id, points in enumerate(hand_points[:2]):
                tip = np.array(points[8], dtype=np.float32)
                previous = self.previous_index_tips.get(hand_id)
                if previous is not None:
                    speed = float(np.linalg.norm(tip - previous) / max(width, height))
                    if speed > 0.045 and now - self.last_pluck_time > 0.16:
                        self.synth.pluck()
                        self.last_pluck_time = now
                self.previous_index_tips[hand_id] = tip
        else:
            self.previous_index_tips.clear()

        cv2.putText(frame, "MUSIC MODE", (18, height - 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 80, 220), 2, cv2.LINE_AA)

    def _video_loop(self):
        hand_detector = None
        hand_frame_count = 0
        cached_hands_result = None
        last_detection_timestamp_ms = 0
        try:
            # Keep OpenCV from starting a large worker pool on modest CPUs.
            cv2.setNumThreads(1)
            while self.running:
                # Allow hand tracking to be switched on or off while the camera is running.
                if self.hand_tracking.get() and hand_detector is None and MEDIAPIPE_AVAILABLE:
                    if not MODEL_PATH.is_file():
                        raise RuntimeError(
                            f"Hand model not found: {MODEL_PATH}. Close the app and run run_windows.bat."
                        )
                    options = mp.tasks.vision.HandLandmarkerOptions(
                        base_options=mp.tasks.BaseOptions(model_asset_path=str(MODEL_PATH)),
                        running_mode=mp.tasks.vision.RunningMode.VIDEO,
                        num_hands=2,
                        min_hand_detection_confidence=0.60,
                        min_hand_presence_confidence=0.50,
                        min_tracking_confidence=0.50,
                    )
                    hand_detector = mp.tasks.vision.HandLandmarker.create_from_options(options)
                    hand_frame_count = 0
                    cached_hands_result = None
                    last_detection_timestamp_ms = 0
                elif not self.hand_tracking.get() and hand_detector is not None:
                    hand_detector.close()
                    hand_detector = None
                    cached_hands_result = None
                    hand_frame_count = 0
                if self.frozen:
                    with self.lock:
                        frame = None if self.frozen_frame is None else self.frozen_frame.copy()
                    if frame is not None:
                        preview_frame = self._process(frame)
                        self._queue_preview_frame(preview_frame)
                        if self.virtual_cam is not None:
                            self.virtual_cam.send(cv2.cvtColor(preview_frame, cv2.COLOR_BGR2RGB))
                            self.virtual_cam.sleep_until_next_frame()
                        else:
                            time.sleep(1.0 / 30.0)
                    else:
                        time.sleep(0.01)
                    continue

                ok, frame = self.cap.read()
                if not ok:
                    time.sleep(0.01)
                    continue
                with self.lock:
                    self.latest_frame = frame.copy()

                if hand_detector is not None:
                    # Run the neural detector on a smaller image only every third frame.
                    # Landmarks are normalized, so they still map onto the full-size frame.
                    hand_frame_count += 1
                    if hand_frame_count % 3 == 1:
                        h, w = frame.shape[:2]
                        scale = min(1.0, 480.0 / float(w))
                        detect_w = max(1, int(w * scale))
                        detect_h = max(1, int(h * scale))
                        detect_frame = cv2.resize(frame, (detect_w, detect_h), interpolation=cv2.INTER_AREA) if scale < 1.0 else frame
                        rgb = cv2.cvtColor(detect_frame, cv2.COLOR_BGR2RGB)
                        mp_image = mp.Image(
                            image_format=mp.ImageFormat.SRGB,
                            data=rgb,
                        )
                        timestamp_ms = max(int(time.monotonic() * 1000), last_detection_timestamp_ms + 1)
                        last_detection_timestamp_ms = timestamp_ms
                        cached_hands_result = hand_detector.detect_for_video(mp_image, timestamp_ms)
                    if cached_hands_result is not None:
                        self._handle_hands(frame, cached_hands_result.hand_landmarks)

                processed = self._process(frame)
                self._queue_preview_frame(processed)
                if self.virtual_cam is not None:
                    self.virtual_cam.send(cv2.cvtColor(processed, cv2.COLOR_BGR2RGB))
                    self.virtual_cam.sleep_until_next_frame()
                else:
                    time.sleep(1.0 / 30.0)
        except Exception as exc:
            self.worker_error = str(exc)
        finally:
            if hand_detector is not None:
                hand_detector.close()

    def freeze(self):
        with self.lock:
            source = self.latest_frame
            if source is not None:
                self.frozen_frame = source.copy()
                self.frozen = True
        self.status.set("Frozen. Press F or Step 1 frame to advance one frame.")

    def unfreeze(self):
        self.frozen = False
        self.status.set("Live video resumed." if self.running else "Not running")

    def step_frame(self):
        if not self.running or not self.frozen:
            self.status.set("Start the camera and freeze it before stepping frames.")
            return
        ok, frame = self.cap.read()
        if ok:
            with self.lock:
                self.frozen_frame = frame.copy()
                self.latest_frame = frame.copy()
            self.status.set("Advanced exactly one frame. Still frozen.")

    def toggle_freeze(self):
        self.unfreeze() if self.frozen else self.freeze()

    def toggle_mouse(self):
        if not PYNPUT_AVAILABLE:
            self.global_mouse.set(False)
            return
        if self.global_mouse.get():
            if self.mouse_listener is None:
                self.mouse_listener = mouse.Listener(on_click=self._on_mouse_click)
                self.mouse_listener.start()
            self.status.set("Global mouse controls on: left freezes, right resumes.")
        else:
            if self.mouse_listener is not None:
                self.mouse_listener.stop()
                self.mouse_listener = None
            self.status.set("Global mouse controls off.")

    def _on_mouse_click(self, x, y, button, pressed):
        if not pressed:
            return
        if button == mouse.Button.left:
            self.ui_actions.put(("freeze", None))
        elif button == mouse.Button.right:
            self.ui_actions.put(("unfreeze", None))

    def stop(self):
        self.running = False
        if self.music_mode:
            self._set_music_mode(False)
        if self.worker and self.worker.is_alive():
            self.worker.join(timeout=1.5)
        if self.cap is not None:
            self.cap.release()
            self.cap = None
        if self.virtual_cam is not None:
            self.virtual_cam.close()
            self.virtual_cam = None
        self.frozen = False
        self.status.set("Stopped")

    def close(self):
        if self.mouse_listener is not None:
            self.mouse_listener.stop()
            self.mouse_listener = None
        self.stop()
        self.synth.stop()
        self._close_preview()
        self.root.destroy()


if __name__ == "__main__":
    root = tk.Tk()
    app = CameraCommands(root)
    root.mainloop()
