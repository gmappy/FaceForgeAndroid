package za.co.faceforge

import android.Manifest
import android.content.pm.PackageManager
import android.net.Uri
import android.os.Bundle
import android.widget.Button
import android.widget.TextView
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.Preview
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.view.PreviewView
import androidx.core.content.ContextCompat
import com.google.mlkit.vision.common.InputImage
import com.google.mlkit.vision.face.FaceDetection
import com.google.mlkit.vision.face.FaceDetector
import com.google.mlkit.vision.face.FaceDetectorOptions
import java.util.concurrent.Executors

class MainActivity : AppCompatActivity() {
    private lateinit var previewView: PreviewView
    private lateinit var faceOverlay: FaceOverlayView
    private lateinit var statusText: TextView
    private val cameraExecutor = Executors.newSingleThreadExecutor()
    private var sourceFaceUri: Uri? = null
    private var cameraStarted = false
    private var faceDetector: FaceDetector? = null
    private var lastFaceCount = -1
    private var lastSourceLoaded = false

    private val sourcePicker = registerForActivityResult(ActivityResultContracts.GetContent()) { uri ->
        sourceFaceUri = uri
        statusText.text = if (uri != null) {
            "Source image selected. Face alignment is the next stage."
        } else {
            "No source image selected."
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

        findViewById<Button>(R.id.sourceButton).setOnClickListener { sourcePicker.launch("image/*") }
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
                        val sourceLoaded = sourceFaceUri != null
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

    override fun onDestroy() {
        super.onDestroy()
        faceDetector?.close()
        faceDetector = null
        cameraExecutor.shutdown()
    }
}
