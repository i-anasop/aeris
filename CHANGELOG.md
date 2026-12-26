# Changelog

## 1.2.2 (27 December 2026)

- Quiet state shows still dots with a wave travelling from the ESP32 to the router.
- The floor under the moving figure is level, on Simulation and Live.
- Compact movement menu without empty space.

## 1.2.1 (25 December 2026) - security and consistency

- The local server now listens on this computer only and rejects requests from other websites.
- Request size limit and browser security headers.
- Public dataset summary shows current results and placeholder names instead of real filenames.

## 1.2.0 (25 December 2026) - final submission

- Live and Simulation share one movement animation (`dashboard/movement.js`).
- Simpler How it works pictures and a clearer clapping motion.
- Added this changelog, reproducibility notes and the fifth team member.
- Added the GenZTech feature and project poster to the README.

## 1.1.0 (24 December 2026)

- Trained the movement model on our own recordings only.
- Compared a 1D-CNN, a NumPy MLP, a CNN-LSTM and a Transformer (`research/`).

## 1.0.0 (23 December 2026)

- New model input: about 6 seconds of 52 subcarriers, normalised per window.
- Fixed the Live page always showing Quiet (label names did not match).
- Added live model scores, per-movement precision and recall, and a room trainer.
- Redesigned landing, guide, Simulation and Live pages.
- Added CI, MIT license and documentation.

## Before 1.0.0

- ESP32 firmware, Python host and signal processing.
- Data collection, calibration and first 1D-CNN.
- First web dashboard and cloud deployment.
