package za.co.faceforge

import android.content.Context
import java.io.File
import java.io.FileOutputStream
import java.net.HttpURLConnection
import java.net.URL

object ModelManager {
    // MobileFaceSwap ONNX exports (MIT, victorisgeek/MobileFaceSwap / ZZZHHHHW/mobilefaceswap).
    // Kept out of the APK; downloaded on demand to app files dir.
    private const val BASE = "https://huggingface.co/ZZZHHHHW/mobilefaceswap/resolve/main/"
    const val ARCFACE = "arcface.onnx"
    const val BUILD = "BuildFaceSwap.onnx"
    const val UNET = "MobileFaceSwapUNetRuntime.onnx"

    data class ModelSpec(val name: String, val url: String, val minBytes: Long)

    val MODELS = listOf(
        ModelSpec(ARCFACE, BASE + ARCFACE + "?download=true", 10_000_000L),
        ModelSpec(UNET, BASE + UNET + "?download=true", 100_000L),
        ModelSpec(BUILD, BASE + BUILD + "?download=true", 10_000_000L),
    )

    fun modelFile(context: Context, name: String): File = File(File(context.filesDir, "models"), name)

    fun hasAllModels(context: Context): Boolean = MODELS.all { modelFile(context, it.name).length() >= it.minBytes }

    fun missingModels(context: Context): List<ModelSpec> = MODELS.filter { modelFile(context, it.name).length() < it.minBytes }

    fun ensureModels(context: Context, onProgress: (String) -> Unit): List<File> {
        val dir = File(context.filesDir, "models")
        if (!dir.exists()) dir.mkdirs()
        val out = mutableListOf<File>()
        for ((idx, spec) in MODELS.withIndex()) {
            val f = modelFile(context, spec.name)
            if (f.length() >= spec.minBytes) {
                out += f
                continue
            }
            onProgress("Downloading model ${idx + 1}/${MODELS.size}: ${spec.name}…")
            downloadTo(spec.url, f, spec.minBytes) { pct ->
                onProgress("Downloading ${spec.name} (${idx + 1}/${MODELS.size})… $pct%")
            }
            if (f.length() < spec.minBytes) throw IllegalStateException("Downloaded ${spec.name} looks incomplete (${f.length()} bytes)")
            out += f
        }
        return out
    }

    private fun downloadTo(urlStr: String, dest: File, minBytes: Long, onPct: (Int) -> Unit) {
        val tmp = File(dest.parentFile, dest.name + ".part")
        if (tmp.exists()) tmp.delete()
        val conn = (URL(urlStr).openConnection() as HttpURLConnection).apply {
            connectTimeout = 30000
            readTimeout = 60000
            instanceFollowRedirects = true
            setRequestProperty("User-Agent", "FaceForge/0.3")
        }
        conn.connect()
        val code = conn.responseCode
        if (code !in 200..299) {
            conn.disconnect()
            throw IllegalStateException("HTTP $code downloading ${dest.name}")
        }
        val total = conn.contentLengthLong
        conn.inputStream.use { input ->
            FileOutputStream(tmp).use { output ->
                val buf = ByteArray(64 * 1024)
                var read: Int
                var copied = 0L
                var lastPct = -1
                while (input.read(buf).also { read = it } >= 0) {
                    if (read == 0) continue
                    output.write(buf, 0, read)
                    copied += read
                    val pct = if (total > 0) ((copied * 100) / total).toInt().coerceIn(0, 100) else -1
                    if (pct != lastPct && pct >= 0) { lastPct = pct; onPct(pct) }
                }
                output.fd.sync()
            }
        }
        conn.disconnect()
        if (tmp.length() < minBytes) throw IllegalStateException("Incomplete download ${dest.name} (${tmp.length()} bytes)")
        if (dest.exists()) dest.delete()
        if (!tmp.renameTo(dest)) throw IllegalStateException("Could not move ${tmp.name}")
    }
}
