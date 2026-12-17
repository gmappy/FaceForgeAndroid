package za.co.faceforge

import android.content.Context
import android.graphics.Canvas
import android.graphics.Paint
import android.graphics.PointF
import android.graphics.RectF
import android.util.AttributeSet
import android.view.View
import com.google.mlkit.vision.face.Face
import com.google.mlkit.vision.face.FaceLandmark
import kotlin.math.max

/** Draws ML Kit face boxes and landmarks over the CameraX preview. */
class FaceOverlayView @JvmOverloads constructor(
    context: Context,
    attrs: AttributeSet? = null
) : View(context, attrs) {
    private var faces: List<Face> = emptyList()
    private var imageWidth = 0
    private var imageHeight = 0
    private var mirrored = true

    private val boxPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = 0xFF36E7B5.toInt()
        style = Paint.Style.STROKE
        strokeWidth = 3.5f
    }
    private val pointPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = 0xFFFFD166.toInt()
        style = Paint.Style.FILL
    }
    private val guidePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = 0xFF58A6FF.toInt()
        style = Paint.Style.STROKE
        strokeWidth = 3f
    }
    private val labelPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = 0xFFFFFFFF.toInt()
        textSize = 30f
    }

    fun setFaces(
        faces: List<Face>,
        sourceWidth: Int,
        sourceHeight: Int,
        rotationDegrees: Int,
        mirrorHorizontally: Boolean
    ) {
        this.faces = faces.toList()
        val rotated = rotationDegrees == 90 || rotationDegrees == 270
        imageWidth = if (rotated) sourceHeight else sourceWidth
        imageHeight = if (rotated) sourceWidth else sourceHeight
        mirrored = mirrorHorizontally
        postInvalidateOnAnimation()
    }

    override fun onDraw(canvas: Canvas) {
        super.onDraw(canvas)
        if (width == 0 || height == 0 || imageWidth == 0 || imageHeight == 0) return

        // Match PreviewView's default FILL_CENTER crop.
        val scale = max(width.toFloat() / imageWidth, height.toFloat() / imageHeight)
        val dx = (width - imageWidth * scale) / 2f
        val dy = (height - imageHeight * scale) / 2f

        fun map(p: PointF): PointF {
            val x = if (mirrored) imageWidth - p.x else p.x
            return PointF(x * scale + dx, p.y * scale + dy)
        }

        faces.forEachIndexed { index, face ->
            val b = face.boundingBox
            val corners = listOf(
                map(PointF(b.left.toFloat(), b.top.toFloat())),
                map(PointF(b.right.toFloat(), b.top.toFloat())),
                map(PointF(b.right.toFloat(), b.bottom.toFloat())),
                map(PointF(b.left.toFloat(), b.bottom.toFloat()))
            )
            val rect = RectF(
                corners.minOf { it.x }, corners.minOf { it.y },
                corners.maxOf { it.x }, corners.maxOf { it.y }
            )
            canvas.drawRoundRect(rect, 16f, 16f, boxPaint)
            canvas.drawText("FACE ${index + 1}", rect.left, (rect.top - 12f).coerceAtLeast(28f), labelPaint)

            val leftEye = point(face, FaceLandmark.LEFT_EYE)?.let(::map)
            val rightEye = point(face, FaceLandmark.RIGHT_EYE)?.let(::map)
            val nose = point(face, FaceLandmark.NOSE_BASE)?.let(::map)
            val mouthLeft = point(face, FaceLandmark.MOUTH_LEFT)?.let(::map)
            val mouthRight = point(face, FaceLandmark.MOUTH_RIGHT)?.let(::map)
            val mouthBottom = point(face, FaceLandmark.MOUTH_BOTTOM)?.let(::map)

            if (leftEye != null && rightEye != null) {
                canvas.drawLine(leftEye.x, leftEye.y, rightEye.x, rightEye.y, guidePaint)
            }
            listOfNotNull(leftEye, rightEye, nose, mouthLeft, mouthRight, mouthBottom)
                .forEach { canvas.drawCircle(it.x, it.y, 7f, pointPaint) }
        }
    }

    private fun point(face: Face, type: Int): PointF? = face.getLandmark(type)?.position
}
