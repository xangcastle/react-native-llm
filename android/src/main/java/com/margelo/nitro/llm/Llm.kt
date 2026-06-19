package com.margelo.nitro.llm
  
import com.facebook.proguard.annotations.DoNotStrip

@DoNotStrip
class Llm : HybridLlmSpec() {
  override fun multiply(a: Double, b: Double): Double {
    return a * b
  }
}
