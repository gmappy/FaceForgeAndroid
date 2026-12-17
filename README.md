# FaceForge Android

Android-native starter for a local face-processing app. Initial milestone:
CameraX preview + on-device face detection + source-image selection.

## Current state
- CameraX front-camera preview.
- ML Kit on-device face detection.
- Source image picker.
- ONNX Runtime Android dependency included for the next inference milestone.
- No face-swap model is included yet; no face-swap output is produced by this scaffold.

## Build
Requires JDK 17 and Android SDK 35.

```bash
gradle assembleDebug
```

Open this folder in Android Studio, or generate a Gradle wrapper from a machine with Gradle installed.

## Device notes
The HONOR X6b is the target device. Start with low-resolution frames and detection-only profiling.
Real-time face swapping may be too demanding for this class of phone; provide a reduced-resolution mode and an offline video mode.

## Planned milestones
1. Camera preview and face detection (this scaffold).
2. Face landmarks, alignment, crop/resize and image preprocessing.
3. Select and validate a compatible ONNX face-swap model and its license.
4. ONNX inference with CPU baseline; evaluate Android NNAPI only after correctness tests.
5. GPU/NNAPI profiling, frame pacing, thermal throttling and memory limits.
6. Offline video import/export with progress and cancellation.

## Responsible use
Use source images only with permission. Clearly disclose synthetic or manipulated media.


## Cloud APK build

The repository includes `.github/workflows/android-debug.yml`.
Push the project to a GitHub repository, then open **Actions → Android debug APK → Run workflow**.
When the workflow succeeds, download the `faceforge-debug-apk` artifact from that run.
The workflow also runs on pushes to `main` when app/build files change.
