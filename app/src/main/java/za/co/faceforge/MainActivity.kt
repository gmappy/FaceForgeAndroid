package za.co.faceforge

import android.Manifest
import android.content.Intent
import android.content.pm.PackageManager
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.net.Uri
import android.os.Build
import android.os.Bundle
import android.provider.Settings
import android.view.View
import android.widget.Button
import android.widget.ImageView
import android.widget.ProgressBar
import android.widget.TextView
import android.widget.Toast
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.Preview
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.view.PreviewView
import androidx.core.content.ContextCompat
import com.google.mlkit.vision.common.InputImage
import com.google.mlkit.vision.face.Face
import com.google.mlkit.vision.face.FaceDetection
import com.google.mlkit.vision.face.FaceDetector
import com.google.mlkit.vision.face.FaceDetectorOptions
import java.util.concurrent.Executors
import kotlin.concurrent.thread

class MainActivity : AppCompatActivity() {
    private lateinit var previewView: PreviewView
    private lateinit var faceOverlay: FaceOverlayView
    private lateinit var statusText: TextView
    private lateinit var downloadProgress: ProgressBar
    private lateinit var swapButton: Button
    private val cameraExecutor = Executors.newSingleThreadExecutor()
    private val ioExecutor = Executors.newSingleThreadExecutor()
    private var sourceFaceUri: Uri? = null
    private var sourceBitmap: Bitmap? = null
    private var sourceFace: Face? = null
    private var cameraStarted = false
    private var faceDetector: FaceDetector? = null
    private var lastFaceCount = -1
    private var lastSourceLoaded = false
    private var lastFaces: List<Face> = emptyList()
    private var lastFrameBitmap: Bitmap? = null
    private val swapEngine by lazy { SwapEngine(applicationContext) }

    private val sourcePicker = registerForActivityResult(ActivityResultContracts.GetContent()) { uri ->
        sourceFaceUri = uri
        sourceBitmap = null
        sourceFace = null
        if (uri == null) {
            statusText.text = "No source image selected."
            return@registerForActivityResult
        }
        statusText.text = "Loading source image…"
        thread {
            try {
                val bmp = contentResolver.openInputStream(uri)?.use { BitmapFactory.decodeStream(it) }
                if (bmp == null) {
                    runOnUiThread { statusText.text = "Could not read source image." }
                    return@thread
                }
                val scaled = scaleDown(bmp, 1280)
                if (scaled !== bmp) bmp.recycle()
                val faces = detectFacesSync(scaled)
                val face = faces.maxByOrNull { it.boundingBox.width() * it.boundingBox.height() }
                runOnUiThread {
                    sourceBitmap = scaled
                    sourceFace = face
                    if (face != null) {
                        getSharedPreferences("faceforge", MODE_PRIVATE).edit().putString("source_uri", uri.toString()).apply()
                    }
                    statusText.text = if (face != null) {
                        "Source face ready (${faces.size} face(s) found). Start camera, then tap Swap still image."
                    } else {
                        "No face found in source image. Pick a clearer face photo."
                    }
                }
            } catch (e: Exception) {
                runOnUiThread { statusText.text = "Source load failed: ${e.localizedMessage}" }
            }
        }
    }

    private val permissionRequest = registerForActivityResult(ActivityResultContracts.RequestPermission()) { granted ->
        if (granted) startCamera() else statusText.text = "Camera permission denied."
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_main)
        previewView = findViewById(R.id.previewView)
        faceOverlay = findViewById(R.id.faceOverlay)
        statusText = findViewById(R.id.statusText)
        downloadProgress = findViewById(R.id.downloadProgress)
        swapButton = findViewById(R.id.swapButton)

        findViewById<Button>(R.id.sourceButton).setOnClickListener { sourcePicker.launch("image/*") }
        swapButton.setOnClickListener { onSwapStillClicked() }
        findViewById<Button>(R.id.liveSwapButton).setOnClickListener { startLiveOverlay() }
        findViewById<Button>(R.id.stopLiveButton).setOnClickListener { stopLiveOverlay() }
        findViewById<Button>(R.id.cameraButton).setOnClickListener {
            if (cameraStarted) {
                statusText.text = "Camera is running. Close and reopen the app to reset."
            } else if (ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED) {
                startCamera()
            } else {
                permissionRequest.launch(Manifest.permission.CAMERA)
            }
        }
    }

    private fun startCamera() {
        if (cameraStarted) return
        val options = FaceDetectorOptions.Builder()
            .setPerformanceMode(FaceDetectorOptions.PERFORMANCE_MODE_FAST)
            .setLandmarkMode(FaceDetectorOptions.LANDMARK_MODE_ALL)
            .setContourMode(FaceDetectorOptions.CONTOUR_MODE_NONE)
            .enableTracking()
            .build()
        faceDetector = FaceDetection.getClient(options)

        val providerFuture = ProcessCameraProvider.getInstance(this)
        providerFuture.addListener({
            val provider = providerFuture.get()
            val preview = Preview.Builder().build().also {
                it.setSurfaceProvider(previewView.surfaceProvider)
            }
            val analysis = ImageAnalysis.Builder()
                .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                .build()

            analysis.setAnalyzer(cameraExecutor) { proxy ->
                val mediaImage = proxy.image
                if (mediaImage == null) {
                    proxy.close()
                    return@setAnalyzer
                }
                val imageWidth = proxy.width
                val imageHeight = proxy.height
                val rotation = proxy.imageInfo.rotationDegrees
                val input = InputImage.fromMediaImage(mediaImage, rotation)

                faceDetector?.process(input)
                    ?.addOnSuccessListener { faces ->
                        faceOverlay.setFaces(faces, imageWidth, imageHeight, rotation, true)
                        lastFaces = faces
                        // Keep a small upright bitmap for optional still-swap capture.
                        try {
                            val raw = previewView.bitmap
                            if (raw != null) {
                                lastFrameBitmap = raw.copy(Bitmap.Config.ARGB_8888, false)
                            }
                        } catch (_: Exception) { /* ignore */ }
                        val sourceLoaded = sourceBitmap != null && sourceFace != null
                        if (faces.size != lastFaceCount || sourceLoaded != lastSourceLoaded) {
                            lastFaceCount = faces.size
                            lastSourceLoaded = sourceLoaded
                            runOnUiThread {
                                val noun = if (faces.size == 1) "face" else "faces"
                                statusText.text = "Camera active • ${faces.size} $noun detected" +
                                    if (sourceLoaded) " • source loaded" else " • choose source image"
                            }
                        }
                    }
                    ?.addOnFailureListener { error ->
                        runOnUiThread { statusText.text = "Face detection error: ${error.localizedMessage}" }
                    }
                    ?.addOnCompleteListener { proxy.close() }
                    ?: proxy.close()
            }

            try {
                provider.unbindAll()
                provider.bindToLifecycle(this, CameraSelector.DEFAULT_FRONT_CAMERA, preview, analysis)
                cameraStarted = true
                statusText.text = "Camera active • looking for facial landmarks"
            } catch (error: Exception) {
                statusText.text = "Could not start camera: ${error.localizedMessage}"
                faceDetector?.close()
                faceDetector = null
            }
        }, ContextCompat.getMainExecutor(this))
    }

    private fun startLiveOverlay() {
        val uri = sourceFaceUri
        if (uri == null || sourceFace == null) {
            statusText.text = "Pick a source image with a clear face first."
            return
        }
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.M && !Settings.canDrawOverlays(this)) {
            Toast.makeText(this, "Grant overlay permission, then tap Start live overlay again.", Toast.LENGTH_LONG).show()
            startActivity(Intent(Settings.ACTION_MANAGE_OVERLAY_PERMISSION, Uri.parse("package:$packageName")))
            return
        }
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU &&
            ContextCompat.checkSelfPermission(this, Manifest.permission.POST_NOTIFICATIONS) != PackageManager.PERMISSION_GRANTED) {
            permissionRequest.launch(Manifest.permission.POST_NOTIFICATIONS)
            return
        }
        getSharedPreferences("faceforge", MODE_PRIVATE).edit().putString("source_uri", uri.toString()).apply()
        val i = Intent(this, OverlaySwapService::class.java)
        ContextCompat.startForegroundService(this, i)
        statusText.text = "Live overlay started. Open another app; the swapped face overlay should appear."
    }

    private fun stopLiveOverlay() {
        stopService(Intent(this, OverlaySwapService::class.java))
        statusText.text = "Live overlay stopped."
    }

    private fun onSwapStillClicked() {
        val srcBmp = sourceBitmap
        val srcFace = sourceFace
        if (srcBmp == null || srcFace == null) {
            statusText.text = "Pick a source image with a clear face first."
            return
        }
        val frame = try { previewView.bitmap?.copy(Bitmap.Config.ARGB_8888, false) } catch (_: Exception) { null }
        if (frame == null) {
            statusText.text = "Start camera and point at a target face first."
            return
        }
        swapButton.isEnabled = false
        downloadProgress.visibility = View.VISIBLE
        downloadProgress.isIndeterminate = true
        statusText.text = "Detecting target face…"
        ioExecutor.execute {
            try {
                val targetFaces = detectFacesSync(frame)
                val targetFace = targetFaces.maxByOrNull { it.boundingBox.width() * it.boundingBox.height() }
                if (targetFace == null) {
                    runOnUiThread {
                        downloadProgress.visibility = View.GONE
                        swapButton.isEnabled = true
                        statusText.text = "No target face found in camera frame."
                    }
                    return@execute
                }
                val t0 = System.currentTimeMillis()
                swapEngine.ensureLoaded { msg ->
                    runOnUiThread {
                        statusText.text = msg
                        downloadProgress.isIndeterminate = msg.contains("Loading")
                    }
                }
                runOnUiThread { statusText.text = "Swapping face (still image)…"; downloadProgress.isIndeterminate = true }
                val result = doSwap(srcBmp, srcFace, frame, targetFace)
                val ms = System.currentTimeMillis() - t0
                runOnUiThread {
                    downloadProgress.visibility = View.GONE
                    swapButton.isEnabled = true
                    showSwapResult(result, ms)
                }
            } catch (e: Exception) {
                runOnUiThread {
                    downloadProgress.visibility = View.GONE
                    swapButton.isEnabled = true
                    statusText.text = "Swap failed: ${e.localizedMessage}"
                }
            }
        }
    }

    private fun doSwap(srcBmp: Bitmap, srcFace: Face, targetBmp: Bitmap, targetFace: Face): Bitmap {
        val srcCrop = FaceUtils.cropAligned(srcBmp, srcFace, 112) ?: throw IllegalStateException("Could not align source face")
        val tgtCrop = FaceUtils.cropAligned(targetBmp, targetFace, 224) ?: throw IllegalStateException("Could not align target face")
        val swap = swapEngine.swapSourceToTarget(srcCrop.first, tgtCrop.first)
        val out = FaceUtils.pasteBack(targetBmp, swap.bitmap, swap.mask, tgtCrop.second)
        srcCrop.first.recycle(); tgtCrop.first.recycle(); swap.bitmap.recycle(); swap.mask.recycle()
        return out
    }

    private fun showSwapResult(bitmap: Bitmap, ms: Long) {
        // Save to cache and show in a simple dialog-like overlay via ImageView replacement.
        val iv = ImageView(this)
        iv.adjustViewBounds = true
        iv.setImageBitmap(bitmap)
        val dialog = android.app.AlertDialog.Builder(this)
            .setTitle("Face swap result (${ms} ms)")
            .setView(iv)
            .setPositiveButton("Close", null)
            .setNegativeButton("Save") { _, _ ->
                try {
                    val out = java.io.File(getExternalFilesDir(null), "faceswap-${System.currentTimeMillis()}.jpg")
                    java.io.FileOutputStream(out).use { bitmap.compress(Bitmap.CompressFormat.JPEG, 95, it) }
                    Toast.makeText(this, "Saved: ${out.absolutePath}", Toast.LENGTH_LONG).show()
                } catch (e: Exception) {
                    Toast.makeText(this, "Save failed: ${e.localizedMessage}", Toast.LENGTH_LONG).show()
                }
            }
            .create()
        dialog.show()
        statusText.text = "Swap complete in ${ms} ms. (still image)"
    }

    private fun detectFacesSync(bitmap: Bitmap): List<Face> {
        val opts = FaceDetectorOptions.Builder()
            .setPerformanceMode(FaceDetectorOptions.PERFORMANCE_MODE_ACCURATE)
            .setLandmarkMode(FaceDetectorOptions.LANDMARK_MODE_ALL)
            .setClassificationMode(FaceDetectorOptions.CLASSIFICATION_MODE_NONE)
            .build()
        val detector = FaceDetection.getClient(opts)
        val latch = java.util.concurrent.CountDownLatch(1)
        var result: List<Face> = emptyList()
        var err: Exception? = null
        detector.process(InputImage.fromBitmap(bitmap, 0))
            .addOnSuccessListener { result = it }
            .addOnFailureListener { err = it }
            .addOnCompleteListener { latch.countDown() }
        latch.await()
        detector.close()
        if (err != null) throw err!!
        return result
    }

    private fun scaleDown(src: Bitmap, maxDim: Int): Bitmap {
        val w = src.width; val h = src.height
        val m = maxOf(w, h)
        if (m <= maxDim) return src
        val scale = maxDim.toFloat() / m.toFloat()
        return Bitmap.createScaledBitmap(src, (w * scale).toInt(), (h * scale).toInt(), true)
    }

    private fun rotateBitmap(src: Bitmap, rotationDegrees: Int): Bitmap {
        if (rotationDegrees == 0) return src
        val m = android.graphics.Matrix()
        m.postRotate(rotationDegrees.toFloat())
        return Bitmap.createBitmap(src, 0, 0, src.width, src.height, m, true)
    }

    override fun onDestroy() {
        super.onDestroy()
        faceDetector?.close()
        faceDetector = null
        cameraExecutor.shutdown()
        ioExecutor.shutdown()
        swapEngine.close()
    }
}
