# Kernel Efficiency Learning + Production Suite

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Author](https://img.shields.io/badge/Author-Sudheer%20Ibrahim%20Daniel%20Devu-blue)](https://github.com/SID-Devu)

**Copyright (c) 2026 Sudheer Ibrahim Daniel Devu**

## Complete Guide to ONNX Runtime Kernel Efficiency Validation

A comprehensive learning and production suite for validating and optimizing ONNX model kernel efficiency across different hardware execution providers.

---

## 📚 What's in This Suite?

### 1. **Interactive Jupyter Notebook** 🎓
- **File:** `tutorials/01_interactive_learning.ipynb`
- **Content:** Step-by-step learning with real code examples
- **Time:** 30-45 minutes to complete
- **Best for:** Understanding concepts hands-on

**Covers:**
- ✓ Step 1: Verify execution provider usage
- ✓ Step 2: Enable ORT profiling
- ✓ Step 3: Analyze operator distribution
- ✓ Step 5: Compare graph optimization levels
- ✓ Step 6: Detect kernel fusion patterns
- ✓ Step 7: Benchmark throughput & latency
- ✓ Step 9: Identify efficiency red flags
- ✓ Step 10: Validate provider configuration
- ✓ Calculate overall efficiency score

### 2. **Deep Analysis Walkthroughs** 📖
- **File:** `tutorials/02_deep_analysis_walkthroughs.md`
- **Content:** Real-world model profiling guides
- **Models:** SqueezeNet, BERT, CLIP (with code examples)
- **Best for:** Learning how to profile specific architectures

**Includes:**
- Real profiling JSON interpretation
- Transformer bottleneck analysis
- Vision-language model dual-encoder patterns
- GPU profiler integration (RocProf, NSight)
- Performance metrics deep-dive

### 3. **Production Diagnostic Tool** 🛠️
- **File:** `tools/kernel_efficiency_validator.py`
- **Usage:** `python kernel_efficiency_validator.py --model model.onnx --provider cuda`
- **Best for:** Integration into CI/CD pipelines and automated testing

**Features:**
- ✓ Automated 10-step validation
- ✓ Supports all execution providers
- ✓ JSON/CSV/HTML report export
- ✓ Red flag detection
- ✓ Efficiency scoring
- ✓ Command-line interface

---

## 🚀 Quick Start

### Option A: Learn Interactive (Recommended for Learning)

```bash
# 1. Navigate to workspace
cd c:\workspace\kernel-efficiency-learning

# 2. Start Jupyter
jupyter notebook tutorials/01_interactive_learning.ipynb

# 3. Run cells sequentially
# Each cell includes explanations and visualizations
```

### Option B: Deep Dive Reading (Recommended for Depth)

```bash
# Open in your editor
code tutorials/02_deep_analysis_walkthroughs.md

# Follow walkthroughs for:
# - SqueezeNet image classification
# - BERT text embedding (Transformer)
# - CLIP vision-language model
# - GPU profiler integration
```

### Option C: Use Production Tool (Recommended for CI/CD)

```bash
# Test single model
python tools/kernel_efficiency_validator.py \
    --model path/to/model.onnx \
    --provider cuda

# Generate report
python tools/kernel_efficiency_validator.py \
    --model path/to/model.onnx \
    --provider cuda \
    --output report.json

# Full analysis mode
python tools/kernel_efficiency_validator.py \
    --model path/to/model.onnx \
    --provider rocm \
    --full-analysis
```

---

## 📋 Learning Path

### For Beginners (2-3 hours)

1. **Read** this README
2. **Run** `01_interactive_learning.ipynb` (start to Step 7)
3. **Understand** efficiency score calculation
4. **Apply** to your own model

### For Intermediate (4-5 hours)

1. Complete full `01_interactive_learning.ipynb`
2. Read `02_deep_analysis_walkthroughs.md` for your model type
3. Profile your model with notebook patterns
4. Interpret results and identify bottlenecks

### For Advanced (1 full day)

1. Complete all interactive learning
2. Read all walkthroughs
3. Integrate GPU profilers (rocprof/NSight)
4. Use `kernel_efficiency_validator.py` for CI/CD
5. Create custom analysis scripts

---

## 🎯 Key Concepts Explained

### What is Kernel Efficiency?

**Answer:** Are your model operators running on the correct hardware with optimized kernels, high utilization, and minimal fallback?

```
Efficient kernel execution = Zero CPU fallback + High GPU utilization + Fused operators + Minimal memory copy
```

### The 10-Step Validation Workflow

| Step | What | Why | Tools |
|------|------|-----|-------|
| **1** | Verify EP usage | Detect CPU fallback | `session.get_providers()` |
| **2** | Enable profiling | Measure operator timing | `SessionOptions.enable_profiling` |
| **3** | Analyze operators | Find bottlenecks | Parse profiling JSON |
| **4** | GPU profilers | Kernel-level metrics | rocprof, NSight |
| **5** | Graph optimization | Enable fusion | `GraphOptimizationLevel` |
| **6** | Fusion patterns | Verify kernel combination | ONNX graph analysis |
| **7** | Benchmark | Compare performance | Latency/throughput tests |
| **8** | Arithmetic intensity | Memory vs compute bound | Manual calculation |
| **9** | Red flags | Catch inefficiencies | Pattern detection |
| **10** | Provider validation | Configuration check | Provider priority order |

### Typical Bottlenecks by Model Type

| Model Type | Bottleneck | Solution |
|-----------|-----------|----------|
| **Image Classification** (ResNet, SqueezeNet) | Conv operations (45-60% time) | Enable Conv+BatchNorm fusion |
| **Transformers** (BERT) | Self-attention (50%+ time) | Enable Attention fusion, reduce sequence length |
| **Vision Transformers** (ViT, CLIP) | Attention + Conv | Fuse both, optimize patch embedding |
| **LLMs** (GPT, Llama) | Attention + Gemm | Use TensorRT/TunableOp optimization |
| **Multi-Modal** (CLIP) | Vision encoder (60%+) | Profile both encoders independently |

---

## 💡 Real-World Examples

### Example 1: SqueezeNet on AMD GPU

**Setup:**
```bash
python tools/kernel_efficiency_validator.py \
    --model Assets/SqueezeNet/SqueezeNet.onnx \
    --provider rocm
```

**Expected Results:**
- Provider: ROCmExecutionProvider ✓
- Top operators: Conv (45%), Gemm (30%), Pool (10%)
- Efficiency score: ~85/100
- Recommendation: Enable Conv fusion for 15% speedup

### Example 2: BERT on Windows GPU

**Setup:**
```bash
python tools/kernel_efficiency_validator.py \
    --model Assets/googlebert/model.onnx \
    --provider directml
```

**Expected Results:**
- Provider: DmlExecutionProvider ✓
- Top operators: MatMul (45%), LayerNorm (20%), Add (15%)
- Efficiency score: ~75/100 (lower due to attention not fused)
- Recommendation: Update ONNX Runtime for Attention fusion

### Example 3: CLIP on NVIDIA GPU

**Setup:**
```bash
python tools/kernel_efficiency_validator.py \
    --model Assets/openaiclip16/model.onnx \
    --provider cuda \
    --full-analysis
```

**Expected Results:**
- Provider: CUDAExecutionProvider ✓
- Image encoder: 65% of time
- Text encoder: 25% of time
- Efficiency score: ~88/100
- Recommendation: Batch inference for better throughput

---

## 📊 Understanding the Efficiency Score

The tool calculates a **0-100 efficiency score** based on:

| Component | Weight | Target |
|-----------|--------|--------|
| **Provider Usage** (no CPU fallback) | 40% | 90+ |
| **Optimization Level** (full optimization) | 25% | 80+ |
| **Operator Efficiency** (not too many small ops) | 25% | 70+ |
| **Red Flags** (no critical issues) | 10% | 80+ |

### Score Interpretation

- **90-100:** Excellent, production-ready
- **80-89:** Good, minor optimizations possible
- **70-79:** Acceptable, some improvements needed
- **60-69:** Needs work, clear bottlenecks
- **<60:** Poor, significant optimization opportunity

---

## 🔧 Integration Guide

### With EpTestSqueezeNet Project

The validator can be integrated into your existing EpTestSqueezeNet benchmarking pipeline:

```python
# Add to your benchmark script
import sys
sys.path.insert(0, r"c:\\workspace\\kernel-efficiency-learning\\tools")
from kernel_efficiency_validator import KernelEfficiencyValidator

validator = KernelEfficiencyValidator(
    model_path="Assets/SqueezeNet/SqueezeNet.onnx",
    provider="rocm"
)
results = validator.validate()
validator.print_report()
validator.export_json("results/efficiency_report.json")
```

### CI/CD Pipeline Integration

```powershell
# In your CI script (PowerShell)
Get-ChildItem -Path Assets -Filter *.onnx -Recurse | ForEach-Object {
    python kernel-efficiency-learning/tools/kernel_efficiency_validator.py `
        --model $_.FullName `
        --provider rocm `
        --output "reports/$($_.BaseName).json"
}

# Check if all scores > 80
python check_efficiency_threshold.py --threshold 80
```

### Continuous Monitoring

```python
# Track efficiency over time
import json
from pathlib import Path

results_dir = Path("reports/daily")

# Load latest report
latest = sorted(results_dir.glob("*.json"))[-1]
with open(latest) as f:
    current = json.load(f)

# Compare with baseline
with open("baseline.json") as f:
    baseline = json.load(f)

score_change = current['efficiency_score']['overall_score'] - baseline['efficiency_score']['overall_score']
print(f"Efficiency change: {score_change:+.1f} points")

if score_change < -5:
    raise RuntimeError("Efficiency regression detected!")
```

---

## 🎓 Learning Resources

### Inside This Suite

- **Interactive Notebook:** `tutorials/01_interactive_learning.ipynb`
  - Hands-on step-by-step learning
  - Real code examples you can run
  - Visualizations and charts

- **Walkthroughs:** `tutorials/02_deep_analysis_walkthroughs.md`
  - SqueezeNet image classification analysis
  - BERT Transformer bottleneck profiling
  - CLIP vision-language model optimization
  - GPU profiler (rocprof/NSight) integration

### External Resources

- **ONNX Runtime Docs:** https://onnxruntime.ai/docs/performance/
- **ROCm Profiling:** https://rocmdocs.amd.com/
- **NVIDIA Nsight:** https://docs.nvidia.com/nsight-systems/
- **Roofline Model:** Performance analysis methodology

---

## 🔍 Troubleshooting

### "GPU execution provider not available"

**Diagnosis:**
```python
import onnxruntime as ort
print(ort.get_available_providers())
```

**Solutions:**
1. Install GPU drivers (NVIDIA/AMD)
2. Install CUDA/ROCm software stack
3. Reinstall ONNX Runtime: `pip install -U onnxruntime-gpu`

### "Operators falling back to CPU"

**Diagnosis:** Run profiling, check execution provider in trace
```python
with open(profile_file) as f:
    events = json.load(f)
    cpu_ops = [e for e in events if 'CPUExecutionProvider' in str(e)]
```

**Solutions:**
1. Check operator support for your EP (rocm/cuda kernels exist)
2. Verify input types match EP requirements (float32 vs float16)
3. Update to latest ONNX Runtime version

### "Profiling generates empty JSON"

**Diagnosis:** Make sure you're calling `end_profiling()`
```python
# Wrong:
session.enable_profiling = True
session.run(...)
# Profile file not saved!

# Correct:
session.enable_profiling = True
session.run(...)
profile_file = session.end_profiling()  # Returns filename
```

---

## 📦 File Structure

```
kernel-efficiency-learning/
├── README.md                              # This file
├── QUICKSTART.md                          # 5-minute setup guide
├── QUICK_REFERENCE.md                     # Cheat sheet & reference card
├── requirements.txt                       # Python dependencies
├── tutorials/
│   ├── 01_interactive_learning.ipynb      # ← Start here!
│   └── 02_deep_analysis_walkthroughs.md
├── tools/
│   └── kernel_efficiency_validator.py     # Production tool
└── examples/
    └── validation_config.json             # Configuration template
```

---

## 🤝 Contributing

Found an improvement? Have a better example? Pull requests welcome!

Suggestions:
- Add profiling guide for new model types
- Improve validation heuristics
- Add support for more execution providers
- Create optimized ONNX model examples

---

## 📝 License

MIT License — Copyright (c) 2026 Sudheer Ibrahim Daniel Devu.  
See [LICENSE](LICENSE) for full terms. See [AUTHORS.md](AUTHORS.md) for attribution.

---

## 🎯 Next Steps

1. **Beginners:** Open `01_interactive_learning.ipynb` and start from the top
2. **Intermediate:** Choose your model type in `02_deep_analysis_walkthroughs.md`
3. **Advanced:** Integrate `kernel_efficiency_validator.py` into your pipeline

**Expected timeline:**
- Basic understanding: 1 hour
- Profiling your first model: 2 hours
- Full integration: 1 day

---

## ❓ FAQ

**Q: Do I need a GPU to learn this?**
A: No, all examples work on CPU. GPU is recommended for real-world deployment.

**Q: Can I use this with my own models?**
A: Yes! Just point the tool to your ONNX model path.

**Q: What's the difference between the 3 components?**
A: Notebook = learning, Walkthroughs = understanding, Tool = production use.

**Q: How often should I profile?**
A: After changes to model, provider, or ONNX Runtime version.

**Q: What's a "good" efficiency score?**
A: 80+ is production-ready. <70 means clear optimization opportunity.

---

**Happy optimizing! 🚀**
