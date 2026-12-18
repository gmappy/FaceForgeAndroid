package za.co.faceforge

import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Matrix
import android.graphics.Paint
import android.graphics.PointF
import android.graphics.Rect
import com.google.mlkit.vision.face.Face
import com.google.mlkit.vision.face.FaceLandmark
import kotlin.math.max
import kotlin.math.min

object FaceUtils {
    // 5-point template for arcface-style alignment (112x112 reference), scaled to target size.
    // Points order: left eye, right eye, nose, left mouth, right mouth.
    private val ARC_FACE_112_V2 = floatArrayOf(
        38.2946f, 51.6963f,
        73.5318f, 51.5014f,
        56.0252f, 71.7366f,
        41.5493f, 92.3655f,
        70.7299f, 92.2041f
    )

    fun landmarkPoint(face: Face, type: Int): PointF? = face.getLandmark(type)?.position

    fun fivePoints(face: Face): FloatArray? {
        val le = landmarkPoint(face, FaceLandmark.LEFT_EYE) ?: return null
        val re = landmarkPoint(face, FaceLandmark.RIGHT_EYE) ?: return null
        val nose = landmarkPoint(face, FaceLandmark.NOSE_BASE) ?: return null
        val ml = landmarkPoint(face, FaceLandmark.MOUTH_LEFT) ?: return null
        val mr = landmarkPoint(face, FaceLandmark.MOUTH_RIGHT) ?: return null
        return floatArrayOf(le.x, le.y, re.x, re.y, nose.x, nose.y, ml.x, ml.y, mr.x, mr.y)
    }

    fun estimateAffine5(src5: FloatArray, dstSize: Int): Matrix? {
        // Scale template from 112 reference to dstSize.
        val scale = dstSize / 112f
        val dst = FloatArray(10)
        for (i in 0 until 10) dst[i] = ARC_FACE_112_V2[i] * scale
        // Use 3 points (eyes + nose) for affine estimation.
        val src3 = floatArrayOf(src5[0], src5[1], src5[2], src5[3], src5[4], src5[5])
        val dst3 = floatArrayOf(dst[0], dst[1], dst[2], dst[3], dst[4], dst[5])
        val m = Matrix()
        return if (m.setPolyToPoly(src3, 0, dst3, 0, 3)) m else null
    }

    fun cropAligned(src: Bitmap, face: Face, dstSize: Int): Pair<Bitmap, Matrix>? {
        val pts = fivePoints(face) ?: return null
        val m = estimateAffine5(pts, dstSize) ?: return null
        val out = Bitmap.createBitmap(dstSize, dstSize, Bitmap.Config.ARGB_8888)
        val canvas = Canvas(out)
        val paint = Paint(Paint.ANTI_ALIAS_FLAG or Paint.FILTER_BITMAP_FLAG)
        canvas.drawBitmap(src, m, paint)
        return out to m
    }

    fun pasteBack(target: Bitmap, swappedCrop: Bitmap, maskCrop: Bitmap, affineToCrop: Matrix): Bitmap {
        val result = target.copy(Bitmap.Config.ARGB_8888, true)
        val inverse = Matrix()
        if (!affineToCrop.invert(inverse)) return result

        // Map swapped crop and mask back to target coordinates.
        val w = target.width
        val h = target.height
        val mapped = Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888)
        val mappedMask = Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888)
        val c1 = Canvas(mapped)
        val c2 = Canvas(mappedMask)
        val p = Paint(Paint.ANTI_ALIAS_FLAG or Paint.FILTER_BITMAP_FLAG)
        c1.drawBitmap(swappedCrop, inverse, p)
        c2.drawBitmap(maskCrop, inverse, p)

        val outPixels = IntArray(w * h)
        val srcPixels = IntArray(w * h)
        val maskPixels = IntArray(w * h)
        result.getPixels(outPixels, 0, w, 0, 0, w, h)
        mapped.getPixels(srcPixels, 0, w, 0, 0, w, h)
        mappedMask.getPixels(maskPixels, 0, w, 0, 0, w, h)

        for (i in outPixels.indices) {
            val a = Color.alpha(maskPixels[i]) / 255f
            if (a <= 0f) continue
            val m = min(1f, max(0f, a))
            val sr = Color.red(srcPixels[i]); val sg = Color.green(srcPixels[i]); val sb = Color.blue(srcPixels[i])
            val dr = Color.red(outPixels[i]); val dg = Color.green(outPixels[i]); val db = Color.blue(outPixels[i])
            val r = (sr * m + dr * (1 - m)).toInt().coerceIn(0, 255)
            val g = (sg * m + dg * (1 - m)).toInt().coerceIn(0, 255)
            val b = (sb * m + db * (1 - m)).toInt().coerceIn(0, 255)
            outPixels[i] = Color.argb(255, r, g, b)
        }
        result.setPixels(outPixels, 0, w, 0, 0, w, h)
        mapped.recycle(); mappedMask.recycle()
        return result
    }

    fun bitmapToFloatNchwRgb(bitmap: Bitmap, size: Int, mean: FloatArray, std: FloatArray): FloatArray {
        val scaled = if (bitmap.width == size && bitmap.height == size) bitmap else Bitmap.createScaledBitmap(bitmap, size, size, true)
        val pixels = IntArray(size * size)
        scaled.getPixels(pixels, 0, size, 0, 0, size, size)
        if (scaled !== bitmap) scaled.recycle()
        val out = FloatArray(3 * size * size)
        val plane = size * size
        for (y in 0 until size) {
            for (x in 0 until size) {
                val c = pixels[y * size + x]
                val r = Color.red(c) / 255f
                val g = Color.green(c) / 255f
                val b = Color.blue(c) / 255f
                val idx = y * size + x
                out[idx] = (r - mean[0]) / std[0]
                out[plane + idx] = (g - mean[1]) / std[1]
                out[2 * plane + idx] = (b - mean[2]) / std[2]
            }
        }
        return out
    }

    fun floatNchwRgbToBitmap(data: FloatArray, size: Int, mean: FloatArray, std: FloatArray): Bitmap {
        val out = Bitmap.createBitmap(size, size, Bitmap.Config.ARGB_8888)
        val pixels = IntArray(size * size)
        val plane = size * size
        for (y in 0 until size) {
            for (x in 0 until size) {
                val idx = y * size + x
                val r = ((data[idx] * std[0] + mean[0]) * 255f).toInt().coerceIn(0, 255)
                val g = ((data[plane + idx] * std[1] + mean[1]) * 255f).toInt().coerceIn(0, 255)
                val b = ((data[2 * plane + idx] * std[2] + mean[2]) * 255f).toInt().coerceIn(0, 255)
                pixels[idx] = Color.argb(255, r, g, b)
            }
        }
        out.setPixels(pixels, 0, size, 0, 0, size, size)
        return out
    }

    fun maskToBitmap(data: FloatArray, size: Int): Bitmap {
        val out = Bitmap.createBitmap(size, size, Bitmap.Config.ARGB_8888)
        val pixels = IntArray(size * size)
        for (i in 0 until size * size) {
            val v = (data[i].coerceIn(0f, 1f) * 255f).toInt()
            pixels[i] = Color.argb(v, 255, 255, 255)
        }
        out.setPixels(pixels, 0, size, 0, 0, size, size)
        return out
    }

    fun l2Normalize(v: FloatArray): FloatArray {
        var sum = 0f
        for (x in v) sum += x * x
        val norm = kotlin.math.sqrt(sum.toDouble()).toFloat().coerceAtLeast(1e-12f)
        return FloatArray(v.size) { v[it] / norm }
    }
}
