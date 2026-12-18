package za.co.faceforge

import android.content.Context
import android.graphics.Bitmap
import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import java.nio.FloatBuffer
import java.util.Collections

class SwapEngine(private val context: Context) {
    private val env: OrtEnvironment = OrtEnvironment.getEnvironment()
    private var arcSession: OrtSession? = null
    private var buildSession: OrtSession? = null
    private var unetSession: OrtSession? = null

    @Volatile var ready: Boolean = false
        private set

    data class SwapResult(val bitmap: Bitmap, val mask: Bitmap)

    data class SourceIdentity(val buildOuts: List<FloatArray>, val buildOutNames: List<String>)

    @Volatile var cachedSourceIdentity: SourceIdentity? = null
        private set

    fun close() {
        synchronized(this) {
            arcSession?.close(); arcSession = null
            buildSession?.close(); buildSession = null
            unetSession?.close(); unetSession = null
            ready = false
        }
    }

    fun ensureLoaded(onProgress: (String) -> Unit) {
        synchronized(this) {
            if (ready) return
            val files = ModelManager.ensureModels(context, onProgress)
            onProgress("Loading face-swap models…")
            val opts = OrtSession.SessionOptions().apply {
                setIntraOpNumThreads(2)
                setInterOpNumThreads(1)
            }
            val arcFile = files.first { it.name == ModelManager.ARCFACE }
            val unetFile = files.first { it.name == ModelManager.UNET }
            val buildFile = files.first { it.name == ModelManager.BUILD }
            arcSession = env.createSession(arcFile.absolutePath, opts)
            unetSession = env.createSession(unetFile.absolutePath, opts)
            buildSession = env.createSession(buildFile.absolutePath, opts)
            ready = true
        }
    }

    fun prepareSource(sourceAligned112: Bitmap): SourceIdentity {
        val arc = arcSession ?: throw IllegalStateException("Models not loaded")
        val build = buildSession ?: throw IllegalStateException("Models not loaded")
        val srcInput = FaceUtils.bitmapToFloatNchwRgb(
            sourceAligned112, 112,
            floatArrayOf(0.485f, 0.456f, 0.406f),
            floatArrayOf(0.229f, 0.224f, 0.225f)
        )
        val idEmb: FloatArray
        val idFeat: FloatArray
        OnnxTensor.createTensor(env, FloatBuffer.wrap(srcInput), longArrayOf(1, 3, 112, 112)).use { srcTensor ->
            val arcInputs = Collections.singletonMap(arc.inputNames.iterator().next(), srcTensor)
            arc.run(arcInputs).use { arcOut ->
                val results = arcOut.map { (it.value as OnnxTensor).value }
                var emb: FloatArray? = null
                var feat: FloatArray? = null
                for (raw in results) {
                    val flat = flattenToFloatArray(raw)
                    when (flat.size) {
                        512 -> emb = flat
                        512 * 7 * 7 -> feat = flat
                    }
                }
                if (emb == null || feat == null) {
                    val v0 = flattenToFloatArray(results[0])
                    val v1 = flattenToFloatArray(results[1])
                    emb = if (v0.size <= v1.size) v0 else v1
                    feat = if (v0.size <= v1.size) v1 else v0
                    if (emb.size != 512) emb = emb.copyOf(512)
                }
                idEmb = FaceUtils.l2Normalize(emb!!)
                idFeat = feat!!
            }
        }
        val buildInputs = mutableMapOf<String, OnnxTensor>()
        val inputNames = buildSessionInputNames(build)
        val embTensor = OnnxTensor.createTensor(env, FloatBuffer.wrap(idEmb), longArrayOf(1, 512))
        val featTensor = OnnxTensor.createTensor(env, FloatBuffer.wrap(idFeat), longArrayOf(1, 512, 7, 7))
        val embName = inputNames.firstOrNull { it.contains("id_emb") || it == "id_emb" } ?: inputNames[0]
        val featName = inputNames.firstOrNull { it.contains("id_feature") || it == "id_feature" } ?: inputNames[1]
        buildInputs[embName] = embTensor
        buildInputs[featName] = featTensor
        return try {
            val buildOutNames = buildSessionOutputNames(build)
            val buildOuts = build.run(buildInputs).use { buildRes ->
                buildOutNames.map { n -> flattenToFloatArray((buildRes.get(n).get() as OnnxTensor).value) }
            }
            SourceIdentity(buildOuts, buildOutNames).also { cachedSourceIdentity = it }
        } finally {
            embTensor.close(); featTensor.close()
        }
    }

    fun swapTargetOnly(targetAligned224: Bitmap, source: SourceIdentity): SwapResult {
        val unet = unetSession ?: throw IllegalStateException("Models not loaded")
        val targetInput = FaceUtils.bitmapToFloatNchwRgb(
            targetAligned224, 224,
            floatArrayOf(0f, 0f, 0f),
            floatArrayOf(1f, 1f, 1f)
        )
        val unetInputNames = unetSessionInputNames(unet)
        val unetInputs = mutableMapOf<String, OnnxTensor>()
        val tensorsToClose = mutableListOf<OnnxTensor>()
        try {
            val attName = unetInputNames.firstOrNull { it.contains("att_img") } ?: unetInputNames.first()
            val attTensor = OnnxTensor.createTensor(env, FloatBuffer.wrap(targetInput), longArrayOf(1, 3, 224, 224))
            unetInputs[attName] = attTensor; tensorsToClose += attTensor
            val buildNameToArray = source.buildOutNames.zip(source.buildOuts).toMap()
            for (name in unetInputNames) {
                if (name == attName) continue
                val arr = findMatchingBuildOutput(name, buildNameToArray, source.buildOuts, unetInputNames.filter { it != attName }.indexOf(name))
                val shape = shapeForUnetInput(name, arr.size)
                val t = OnnxTensor.createTensor(env, FloatBuffer.wrap(arr), shape)
                unetInputs[name] = t; tensorsToClose += t
            }
            unet.run(unetInputs).use { unetRes ->
                val outNames = unetSessionOutputNames(unet)
                var imgArr: FloatArray? = null
                var maskArr: FloatArray? = null
                for (n in outNames) {
                    val arr = flattenToFloatArray((unetRes.get(n).get() as OnnxTensor).value)
                    if (arr.size == 3 * 224 * 224) imgArr = arr
                    else if (arr.size == 1 * 224 * 224) maskArr = arr
                }
                if (imgArr == null || maskArr == null) {
                    val vals = outNames.map { flattenToFloatArray((unetRes.get(it).get() as OnnxTensor).value) }
                    imgArr = vals.firstOrNull { it.size == 3 * 224 * 224 } ?: vals[0]
                    maskArr = vals.firstOrNull { it.size == 1 * 224 * 224 } ?: vals.getOrElse(1) { FloatArray(224 * 224) { 1f } }
                }
                val outBitmap = FaceUtils.floatNchwRgbToBitmap(imgArr!!, 224, floatArrayOf(0f, 0f, 0f), floatArrayOf(1f, 1f, 1f))
                val maskBitmap = FaceUtils.maskToBitmap(maskArr!!, 224)
                return SwapResult(outBitmap, maskBitmap)
            }
        } finally {
            tensorsToClose.forEach { it.close() }
        }
    }

    fun swapSourceToTarget(sourceAligned112: Bitmap, targetAligned224: Bitmap): SwapResult {
        val arc = arcSession ?: throw IllegalStateException("Models not loaded")
        val build = buildSession ?: throw IllegalStateException("Models not loaded")
        val unet = unetSession ?: throw IllegalStateException("Models not loaded")

        // 1) ArcFace embedding + feature map from source (112x112 RGB, normalized with ImageNet mean/std).
        val srcInput = FaceUtils.bitmapToFloatNchwRgb(
            sourceAligned112, 112,
            floatArrayOf(0.485f, 0.456f, 0.406f),
            floatArrayOf(0.229f, 0.224f, 0.225f)
        )
        val idEmb: FloatArray
        val idFeat: FloatArray
        OnnxTensor.createTensor(env, FloatBuffer.wrap(srcInput), longArrayOf(1, 3, 112, 112)).use { srcTensor ->
            val arcInputs = Collections.singletonMap(arc.inputNames.iterator().next(), srcTensor)
            arc.run(arcInputs).use { arcOut ->
                // Expected outputs: embedding [1,512], feature [1,512,7,7] (order may vary; detect by shape).
                val results = arcOut.map { it.key to (it.value as OnnxTensor).value }
                var emb: FloatArray? = null
                var feat: FloatArray? = null
                for ((_, raw) in results) {
                    val flat = flattenToFloatArray(raw)
                    when (flat.size) {
                        512 -> emb = flat
                        512 * 7 * 7 -> feat = flat
                    }
                }
                // Fallback by position if sizes were unexpected.
                if (emb == null || feat == null) {
                    val v0 = flattenToFloatArray(results[0].second)
                    val v1 = flattenToFloatArray(results[1].second)
                    emb = if (v0.size <= v1.size) v0 else v1
                    feat = if (v0.size <= v1.size) v1 else v0
                    if (emb.size != 512) emb = emb.copyOf(512)
                }
                idEmb = FaceUtils.l2Normalize(emb!!)
                idFeat = feat!!
            }
        }

        // 2) BuildFaceSwap generates modulation/weights for this identity.
        val buildInputs = mutableMapOf<String, OnnxTensor>()
        val inputNames = buildSessionInputNames(build)
        // Map by expected names/shapes.
        val embTensor = OnnxTensor.createTensor(env, FloatBuffer.wrap(idEmb), longArrayOf(1, 512))
        val featTensor = OnnxTensor.createTensor(env, FloatBuffer.wrap(idFeat), longArrayOf(1, 512, 7, 7))
        val embName = inputNames.firstOrNull { it.contains("id_emb") || it == "id_emb" } ?: inputNames[0]
        val featName = inputNames.firstOrNull { it.contains("id_feature") || it == "id_feature" } ?: inputNames[1]
        buildInputs[embName] = embTensor
        buildInputs[featName] = featTensor
        val buildOuts: List<FloatArray>
        val buildOutNames = buildSessionOutputNames(build)
        try {
            build.run(buildInputs).use { buildRes ->
                // Collect in model output order.
                buildOuts = buildOutNames.map { n -> flattenToFloatArray((buildRes.get(n).get() as OnnxTensor).value) }
            }
        } finally {
            embTensor.close(); featTensor.close()
        }

        // 3) UNet runtime does the actual swap on target crop (224x224 RGB, [0,1]).
        val targetInput = FaceUtils.bitmapToFloatNchwRgb(
            targetAligned224, 224,
            floatArrayOf(0f, 0f, 0f),
            floatArrayOf(1f, 1f, 1f)
        )
        val unetInputNames = unetSessionInputNames(unet)
        val unetInputs = mutableMapOf<String, OnnxTensor>()
        val tensorsToClose = mutableListOf<OnnxTensor>()
        try {
            // att_img
            val attName = unetInputNames.firstOrNull { it.contains("att_img") } ?: unetInputNames.first()
            val attTensor = OnnxTensor.createTensor(env, FloatBuffer.wrap(targetInput), longArrayOf(1, 3, 224, 224))
            unetInputs[attName] = attTensor; tensorsToClose += attTensor

            // Remaining inputs: build outputs in order. Match by name prefix when possible.
            // Build outputs order (from inspected model): w_enc_0..4, w_dec_0..3, mod_enc_0..4, mod_dec_0..3 (18 tensors)
            // UNet expects: att_img, w_enc_0..4, w_dec_0..3, mod_enc_0..4, mod_dec_0..3
            val buildNameToArray = buildOutNames.zip(buildOuts).toMap()
            for (name in unetInputNames) {
                if (name == attName) continue
                // find matching build output by suffix similarity
                val arr = findMatchingBuildOutput(name, buildNameToArray, buildOuts, unetInputNames.filter { it != attName }.indexOf(name))
                val shape = shapeForUnetInput(name, arr.size)
                val t = OnnxTensor.createTensor(env, FloatBuffer.wrap(arr), shape)
                unetInputs[name] = t; tensorsToClose += t
            }

            unet.run(unetInputs).use { unetRes ->
                val outNames = unetSessionOutputNames(unet)
                var imgArr: FloatArray? = null
                var maskArr: FloatArray? = null
                for (n in outNames) {
                    val arr = flattenToFloatArray((unetRes.get(n).get() as OnnxTensor).value)
                    if (arr.size == 3 * 224 * 224) imgArr = arr
                    else if (arr.size == 1 * 224 * 224) maskArr = arr
                }
                if (imgArr == null || maskArr == null) {
                    // positional fallback
                    val vals = outNames.map { flattenToFloatArray((unetRes.get(it).get() as OnnxTensor).value) }
                    imgArr = vals.firstOrNull { it.size == 3 * 224 * 224 } ?: vals[0]
                    maskArr = vals.firstOrNull { it.size == 1 * 224 * 224 } ?: vals.getOrElse(1) { FloatArray(224 * 224) { 1f } }
                }
                val outBitmap = FaceUtils.floatNchwRgbToBitmap(imgArr!!, 224, floatArrayOf(0f, 0f, 0f), floatArrayOf(1f, 1f, 1f))
                val maskBitmap = FaceUtils.maskToBitmap(maskArr!!, 224)
                return SwapResult(outBitmap, maskBitmap)
            }
        } finally {
            tensorsToClose.forEach { it.close() }
        }
    }

    private fun findMatchingBuildOutput(
        unetInputName: String,
        byName: Map<String, FloatArray>,
        ordered: List<FloatArray>,
        fallbackIndex: Int
    ): FloatArray {
        // Direct name match
        byName[unetInputName]?.let { return it }
        // Match by common suffix patterns (w_enc_0 etc.)
        val key = unetInputName.lowercase()
        for ((k, v) in byName) {
            val lk = k.lowercase()
            if (lk.contains(key) || key.contains(lk.substringAfterLast('/').substringAfterLast('.'))) return v
        }
        // Heuristic: match by token like w_enc_0 / mod_dec_3
        val token = Regex("""(w_(enc|dec)_\d+|mod_(enc|dec)_\d+)""").find(key)?.value
        if (token != null) {
            for ((k, v) in byName) {
                if (k.lowercase().contains(token)) return v
            }
        }
        return ordered.getOrElse(fallbackIndex) { ordered.last() }
    }

    private fun shapeForUnetInput(name: String, size: Int): LongArray {
        val n = name.lowercase()
        return when {
            n.contains("w_enc_0") -> longArrayOf(1, 3, 4, 4)
            n.contains("w_enc_1") -> longArrayOf(1, 32, 4, 4)
            n.contains("w_enc_2") -> longArrayOf(1, 64, 4, 4)
            n.contains("w_enc_3") -> longArrayOf(1, 128, 4, 4)
            n.contains("w_enc_4") -> longArrayOf(1, 256, 4, 4)
            n.contains("w_dec_0") -> longArrayOf(1, 512, 3, 3)
            n.contains("w_dec_1") -> longArrayOf(1, 512, 3, 3)
            n.contains("w_dec_2") -> longArrayOf(1, 256, 3, 3)
            n.contains("w_dec_3") -> longArrayOf(1, 128, 3, 3)
            n.contains("mod_enc_0") -> longArrayOf(32, 3, 1, 1)
            n.contains("mod_enc_1") -> longArrayOf(64, 32, 1, 1)
            n.contains("mod_enc_2") -> longArrayOf(128, 64, 1, 1)
            n.contains("mod_enc_3") -> longArrayOf(256, 128, 1, 1)
            n.contains("mod_enc_4") -> longArrayOf(512, 256, 1, 1)
            n.contains("mod_dec_0") -> longArrayOf(256, 512, 1, 1)
            n.contains("mod_dec_1") -> longArrayOf(128, 512, 1, 1)
            n.contains("mod_dec_2") -> longArrayOf(64, 256, 1, 1)
            n.contains("mod_dec_3") -> longArrayOf(32, 128, 1, 1)
            else -> guessShape(size)
        }
    }

    private fun guessShape(size: Int): LongArray = when (size) {
        3 * 224 * 224 -> longArrayOf(1, 3, 224, 224)
        224 * 224 -> longArrayOf(1, 1, 224, 224)
        512 -> longArrayOf(1, 512)
        512 * 7 * 7 -> longArrayOf(1, 512, 7, 7)
        else -> longArrayOf(1, size.toLong())
    }

    private fun flattenToFloatArray(value: Any): FloatArray {
        return when (value) {
            is FloatArray -> value
            is Array<*> -> {
                val list = ArrayList<Float>()
                flattenInto(value, list)
                FloatArray(list.size) { list[it] }
            }
            is Float -> floatArrayOf(value)
            else -> throw IllegalArgumentException("Unsupported ONNX output type: ${value.javaClass}")
        }
    }

    private fun flattenInto(arr: Array<*>, out: MutableList<Float>) {
        for (el in arr) {
            when (el) {
                is FloatArray -> for (f in el) out.add(f)
                is Array<*> -> flattenInto(el, out)
                is Float -> out.add(el)
                else -> throw IllegalArgumentException("Unexpected nested type: ${el?.javaClass}")
            }
        }
    }

    private fun buildSessionInputNames(s: OrtSession): List<String> = s.inputNames.toList()
    private fun buildSessionOutputNames(s: OrtSession): List<String> = s.outputNames.toList()
    private fun unetSessionInputNames(s: OrtSession): List<String> = s.inputNames.toList()
    private fun unetSessionOutputNames(s: OrtSession): List<String> = s.outputNames.toList()
}
