package dev.cortexedge.core.common

interface CortexLogger {
    fun d(tag: String, message: String)
    fun i(tag: String, message: String)
    fun w(tag: String, message: String, throwable: Throwable? = null)
    fun e(tag: String, message: String, throwable: Throwable? = null)
}

object StdoutCortexLogger : CortexLogger {
    override fun d(tag: String, message: String) = println("D/$tag: $message")
    override fun i(tag: String, message: String) = println("I/$tag: $message")
    override fun w(tag: String, message: String, throwable: Throwable?) {
        println("W/$tag: $message${throwable?.let { " (${it.message})" }.orEmpty()}")
    }

    override fun e(tag: String, message: String, throwable: Throwable?) {
        System.err.println("E/$tag: $message${throwable?.let { " (${it.message})" }.orEmpty()}")
    }
}
