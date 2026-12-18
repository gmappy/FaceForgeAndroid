package za.co.faceforge

import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.Service
import android.content.Context
import android.content.Intent
import android.graphics.Bitmap
import android.graphics.PixelFormat
import android.os.Build
import android.os.IBinder
import android.view.Gravity
import android.view.WindowManager
import android.widget.ImageView
import android.widget.TextView
import android.view.View
import android.graphics.Color
import android.widget.LinearLayout
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageAnalysis
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.core.app.NotificationCompat
import androidx.core.content.ContextCompat
import androidx.lifecycle.Lifecycle
import androidx.lifecycle.LifecycleOwner
import androidx.lifecycle.LifecycleRegistry
import com.google.mlkit.vision.common.InputImage
import com.google.mlkit.vision.face.Face
import com.google.mlkit.vision.face.FaceDetection
import com.google.mlkit.vision.face.FaceDetector
import com.google.mlkit.vision.face.FaceDetectorOptions
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicBoolean
import kotlin.math.max

class OverlaySwapService : Service(), LifecycleOwner {
    private val lifecycleRegistry = LifecycleRegistry(this)
    override val lifecycle: Lifecycle get() = lifecycleRegistry

    private var wm: WindowManager? = null
    private var overlayView: LinearLayout? = null
    private var imageView: ImageView? = null
    private var statusView: TextView? = null
    private val cameraExecutor = Executors.newSingleThreadExecutor()
    private val swapExecutor = Executors.newSingleThreadExecutor()
    private var faceDetector: FaceDetector? = null
    private var swapEngine: SwapEngine? = null
    private var sourceIdentity: SwapEngine.SourceIdentity? = null
    private val busy = AtomicBoolean(false)
    private var lastSwapMs = 0L

    override fun onCreate() {
        super.onCreate()
        lifecycleRegistry.currentState = Lifecycle.State.CREATED
        startForegroundCompat()
        createOverlay()
        initDetector()
        swapEngine = SwapEngine(applicationContext)
        loadSourceIdentity()
        startCamera()
        lifecycleRegistry.currentState = Lifecycle.State.STARTED
        lifecycleRegistry.currentState = Lifecycle.State.RESUMED
    }

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int = START_STICKY

    override fun onDestroy() {
        lifecycleRegistry.currentState = Lifecycle.State.DESTROYED
        try { wm?.removeView(overlayView) } catch (_: Exception) {}
        faceDetector?.close()
        cameraExecutor.shutdown()
        swapExecutor.shutdown()
        super.onDestroy()
    }

    override fun onBind(intent: Intent?): IBinder? = null

    private fun startForegroundCompat() {
        val channelId = "faceswap_overlay"
        val nm = getSystemService(Context.NOTIFICATION_SERVICE) as NotificationManager
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
            nm.createNotificationChannel(NotificationChannel(channelId, "FaceForge overlay", NotificationManager.IMPORTANCE_LOW))
        }
        val notif: Notification = NotificationCompat.Builder(this, channelId)
            .setContentTitle("FaceForge live swap")
            .setContentText("Overlay face swap running")
            .setSmallIcon(android.R.drawable.ic_menu_camera)
            .setOngoing(true)
            .build()
        startForeground(1001, notif)
    }

    private fun createOverlay() {
        wm = getSystemService(Context.WINDOW_SERVICE) as WindowManager
        val type = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) WindowManager.LayoutParams.TYPE_APPLICATION_OVERLAY
        else WindowManager.LayoutParams.TYPE_PHONE

        val container = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setBackgroundColor(0xAA000000.toInt())
            setPadding(8, 8, 8, 8)
        }
        statusView = TextView(this).apply {
            setTextColor(Color.WHITE)
            textSize = 11f
            text = "Starting live swap…"
        }
        imageView = ImageView(this).apply {
            adjustViewBounds = true
            scaleType = ImageView.ScaleType.FIT_CENTER
        }
        val close = TextView(this).apply {
            setTextColor(Color.YELLOW)
            textSize = 12f
            text = "[ close ]"
            setOnClickListener { stopSelf() }
        }
        container.addView(statusView)
        container.addView(imageView, LinearLayout.LayoutParams(360, 480))
        container.addView(close)
        overlayView = container

        val params = WindowManager.LayoutParams(
            WindowManager.LayoutParams.WRAP_CONTENT,
            WindowManager.LayoutParams.WRAP_CONTENT,
            type,
            WindowManager.LayoutParams.FLAG_NOT_FOCUSABLE or WindowManager.LayoutParams.FLAG_LAYOUT_IN_SCREEN,
            PixelFormat.TRANSLUCENT
        ).apply {
            gravity = Gravity.TOP or Gravity.END
            x = 16
            y = 100
        }
        wm?.addView(container, params)
    }

    private fun initDetector() {
        val options = FaceDetectorOptions.Builder()
            .setPerformanceMode(FaceDetectorOptions.PERFORMANCE_MODE_FAST)
            .setLandmarkMode(FaceDetectorOptions.LANDMARK_MODE_ALL)
            .setClassificationMode(FaceDetectorOptions.CLASSIFICATION_MODE_NONE)
            .setMinFaceSize(0.2f)
            .build()
        faceDetector = FaceDetection.getClient(options)
    }

    private fun loadSourceIdentity() {
        swapExecutor.execute {
            try {
                val prefs = getSharedPreferences("faceforge", Context.MODE_PRIVATE)
                val uriStr = prefs.getString("source_uri", null)
                if (uriStr.isNullOrBlank()) {
                    postStatus("No source selected. Open FaceForge and pick a source face.")
                    return@execute
                }
                val uri = android.net.Uri.parse(uriStr)
                val bmp = contentResolver.openInputStream(uri)?.use { android.graphics.BitmapFactory.decodeStream(it) }
                    ?: throw IllegalStateException("Cannot read source image")
                val scaled = scaleDown(bmp, 1280)
                if (scaled !== bmp) bmp.recycle()
                val faces = detectFacesSync(scaled)
                val face = faces.maxByOrNull { it.boundingBox.width() * it.boundingBox.height() }
                    ?: throw IllegalStateException("No face in source image")
                val crop = FaceUtils.cropAligned(scaled, face, 112) ?: throw IllegalStateException("Could not align source")
                postStatus("Loading models…")
                swapEngine?.ensureLoaded { msg -> postStatus(msg) }
                postStatus("Preparing source identity…")
                sourceIdentity = swapEngine?.prepareSource(crop.first)
                crop.first.recycle()
                scaled.recycle()
                postStatus("Live swap ready")
            } catch (e: Exception) {
                postStatus("Error: ${e.localizedMessage}")
            }
        }
    }

    private fun startCamera() {
        val providerFuture = ProcessCameraProvider.getInstance(this)
        providerFuture.addListener({
            try {
                val provider = providerFuture.get()
                val analysis = ImageAnalysis.Builder()
                    .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                    .build()
                analysis.setAnalyzer(cameraExecutor) { proxy ->
                    handleFrame(proxy)
                }
                provider.unbindAll()
                provider.bindToLifecycle(this, CameraSelector.DEFAULT_FRONT_CAMERA, analysis)
            } catch (e: Exception) {
                postStatus("Camera error: ${e.localizedMessage}")
            }
        }, ContextCompat.getMainExecutor(this))
    }

    private fun handleFrame(proxy: androidx.camera.core.ImageProxy) {
        val sid = sourceIdentity
        val engine = swapEngine
        if (sid == null || engine == null || !engine.ready) {
            proxy.close(); return
        }
        if (!busy.compareAndSet(false, true)) {
            proxy.close(); return
        }
        val media = proxy.image
        if (media == null) { busy.set(false); proxy.close(); return }
        val rotation = proxy.imageInfo.rotationDegrees
        val image = InputImage.fromMediaImage(media, rotation)
        val frameBitmap = try { proxy.toBitmap() } catch (_: Exception) { null }
        faceDetector?.process(image)
            ?.addOnSuccessListener { faces ->
                val target = faces.maxByOrNull { it.boundingBox.width() * it.boundingBox.height() }
                if (target != null && frameBitmap != null) {
                    swapExecutor.execute {
                        try {
                            val t0 = System.currentTimeMillis()
                            val rotated = rotateBitmap(frameBitmap, rotation)
                            val tgtCrop = FaceUtils.cropAligned(rotated, target, 224)
                            if (tgtCrop != null) {
                                val swapped = engine.swapTargetOnly(tgtCrop.first, sid)
                                val out = FaceUtils.pasteBack(rotated, swapped.bitmap, swapped.mask, tgtCrop.second)
                                tgtCrop.first.recycle(); swapped.bitmap.recycle(); swapped.mask.recycle()
                                lastSwapMs = System.currentTimeMillis() - t0
                                val display = Bitmap.createScaledBitmap(out, 360, (out.height * 360f / out.width).toInt().coerceAtLeast(1), true)
                                if (display !== out) out.recycle()
                                postImage(display, lastSwapMs)
                            }
                            if (rotated !== frameBitmap) rotated.recycle()
                        } catch (e: Exception) {
                            postStatus("Swap err: ${e.localizedMessage}")
                        } finally {
                            busy.set(false)
                        }
                    }
                } else {
                    busy.set(false)
                }
            }
            ?.addOnFailureListener { busy.set(false) }
            ?.addOnCompleteListener { proxy.close() }
            ?: run { busy.set(false); proxy.close() }
    }

    private fun postImage(bitmap: Bitmap, ms: Long) {
        val iv = imageView ?: return
        iv.post {
            imageView?.setImageBitmap(bitmap)
            statusView?.text = "Live swap ${ms}ms/frame"
        }
    }

    private fun postStatus(msg: String) {
        statusView?.post { statusView?.text = msg }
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
}
