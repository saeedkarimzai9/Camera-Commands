# Camera Commands

A Windows desktop webcam effects app that sends processed video to a virtual camera for Discord, Zoom, browsers, and other apps.

## Features

- Pixelate effect with adjustable block size
- Invert colors
- Freeze / unfreeze controls and single-frame stepping
- Camera device selection
- **Built-in live preview window:** opens automatically when the camera starts and shows the processed feed, including effects and hand landmarks; no Discord or other app is needed to check it
- **Preview-only fallback:** if Windows Application Control blocks the optional `pyvirtualcam` native DLL, the webcam preview, effects, hand tracking, and local music can still run; virtual-camera output is disabled until Windows permits the DLL
- Optional global mouse controls: left click freezes; right click resumes
- **Hand tracking:** MediaPipe Tasks detects up to two hands and draws all 21 landmarks on each hand
- **Performance-friendly tracking:** detection uses a reduced-size image and runs once every three camera frames to reduce CPU load and help prevent camera freezes
- **Clap gesture:** bring your hands together quickly to toggle Music Mode on or off
- **Multi-string instrument:** pinch thumb and index finger on both hands, stretch to any on-screen length, then release to save a curved string. Repeat to add as many strings as you want
- **Independent string pitches:** each string keeps its own pitch based on the length you choose; longer strings sound lower and shorter strings sound higher
- **Hover-to-play:** move an index fingertip over any saved string to play it; move away and return to trigger it again
- **One-hand radial editor:** pinch with one hand while the other is relaxed to open a hand-following radial menu. Move the pinch toward an option and release to select it.
- **String editing:** undo, redo, remove the string nearest the menu hand, or clear all saved strings. New strings are undoable.
- **Sound controls:** open the radial Sound submenu to mute/unmute or adjust volume in small steps.
- Local synthesized audio; no paid API or internet connection is used by the hand-music feature

## Requirements

- Windows 10/11
- Python 3.10 or newer (a Python version with compatible MediaPipe wheels)
- OBS Studio with OBS Virtual Camera

## Install (Windows)

1. Install Python from https://www.python.org/downloads/ and enable **Add Python to PATH**.
2. Install OBS Studio from https://obsproject.com/ and start **OBS Virtual Camera**.
3. Download or clone this repository.
4. Double-click `run_windows.bat`. It creates a virtual environment, installs the packages, and downloads the hand-tracking model. The first setup needs an internet connection.
5. In Camera Commands, choose your camera and press **Start camera**.

## Use hand tracking and Music Mode

1. Turn on **Track hands (21 landmarks per hand)**.
2. Start the camera. Your hand skeletons should appear in the preview and virtual-camera feed.
3. Clap by bringing both hands together quickly to turn Music Mode on. Clap again to turn it off.
4. Pinch your thumb and index finger together on both hands. Stretch to the length you want, then release both pinches to save the string.
5. Repeat the pinch-and-release gesture to add more strings. Each saved string stays in place until Music Mode is turned off.
6. Longer strings have a deeper pitch; shorter strings have a higher pitch. Hover an index fingertip over any string to play it. Move away and hover again to play it again. Adjust Music volume in the app.
7. To edit strings, pinch with just one hand while the other hand is relaxed. Move the pinched hand toward UNDO, REDO, REMOVE, CLEAR, or SOUND, then release. REMOVE deletes the string closest to where the menu opened. The Sound submenu has MUTE, VOL-, VOL+, and BACK.

The first time you enable Music Mode, Windows may ask you to allow microphone/audio-device related access depending on your audio drivers. The app plays synthesized sound through the PC's normal audio output.

## Virtual camera setup

Start OBS Virtual Camera before pressing **Start camera** in Camera Commands. This app uses `pyvirtualcam` to send frames to an existing virtual-camera driver; it does not install a camera driver itself. In Discord, Zoom, or another app, select **OBS Virtual Camera**.

## Troubleshooting

- **Virtual camera unavailable / Windows blocks `_native_windows_obs`:** Camera Commands now falls back to preview-only mode instead of crashing. The live preview and local features still work, but Discord/OBS output will not be available. Windows Application Control is blocking the native `pyvirtualcam` DLL; do not disable Windows security globally. Check Windows Security > App & browser control > Smart App Control or your organization's App Control policy, and only allow a file if you can verify its source and trust it. Start OBS Virtual Camera in OBS after the DLL is permitted.
- **No hand skeleton:** Enable hand tracking before or while the camera is running, make sure your hands are visible, and improve the lighting.
- **Hand tracking slows or freezes video:** The detector now runs on a smaller image every third frame. If it still struggles, disable hand tracking or reduce your webcam resolution in Windows camera settings.
- **Music Mode has no sound:** Check the Windows output device and app volume. Confirm that `sounddevice` installed successfully.
- **Hand tracking says the model is missing:** Close the app and run `run_windows.bat` with an internet connection so it can download the model.
- **MediaPipe installation fails:** Use 64-bit Python 3.11, 3.12, or 3.13, then run `run_windows.bat` again.
- **Black preview:** Check the selected camera index and close other apps that may be using the webcam.
- **Camera permission error:** Allow desktop apps to use the camera in Windows Settings > Privacy & security > Camera.

## Controls

- **Freeze / Unfreeze:** use the buttons or press Space to toggle.
- **Step frame:** press F while frozen.
- **Quit:** press Esc.
- **Global mouse controls:** optional; left click freezes and right click resumes. Turn this off if it interferes with other apps.
