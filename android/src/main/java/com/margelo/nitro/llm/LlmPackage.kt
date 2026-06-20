package com.margelo.nitro.llm

import com.facebook.react.BaseReactPackage
import com.facebook.react.bridge.NativeModule
import com.facebook.react.bridge.ReactApplicationContext
import com.facebook.react.module.model.ReactModuleInfoProvider

/**
 * Nitro modules use C++ autolinking for HybridObjects, so this package does
 * not need to instantiate Llm here. It only ensures the native library is
 * loaded before any HybridObject method is invoked.
 */
class LlmPackage : BaseReactPackage() {
    override fun getModule(name: String, reactContext: ReactApplicationContext): NativeModule? {
        return null
    }

    override fun getReactModuleInfoProvider(): ReactModuleInfoProvider {
        return ReactModuleInfoProvider { HashMap() }
    }

    companion object {
        init {
            System.loadLibrary("llm")
        }
    }
}
