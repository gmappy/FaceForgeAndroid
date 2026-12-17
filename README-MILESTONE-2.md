# FaceForge Android — Milestone 2 patch

This patch enables ML Kit facial landmark detection and adds a camera overlay.

Included:
- ML Kit landmark mode and face tracking.
- Face bounding boxes over the CameraX preview.
- Eye, nose-base and mouth landmark points where ML Kit detects them.
- Eye-line guide when both eyes are visible.
- Center-crop scaling, rotation-aware image dimensions and front-camera mirroring.

Apply by copying the three source files in this ZIP over the matching repository paths. No dependency changes are required.

Build with the existing GitHub Actions workflow or JDK 17 + Android SDK 35:
`gradle --no-daemon :app:assembleDebug`

Test on the HONOR X6b in good lighting. Move your head slowly left/right, tilt slightly, then try a second face. ML Kit can omit landmarks at some angles.

This milestone does not perform face swapping. Next: use the eye/nose points to calculate source-face alignment, then prepare crops for a validated, licensed ONNX model.
