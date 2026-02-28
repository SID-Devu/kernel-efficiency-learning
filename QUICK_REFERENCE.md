# Quick Reference Card

## 📚 The 3 Components at a Glance

### 1. **Interactive Jupyter Notebook** 🎓
**File:** `tutorials/01_interactive_learning.ipynb`
- **Time:** 45 minutes
- **Best for:** Hands-on learning
- **Start here:** Run cell by cell, see results immediately

```bash
jupyter notebook tutorials/01_interactive_learning.ipynb
```

**Covers:** All 10 validation steps + visualizations + efficiency scoring

---

### 2. **Deep Analysis Walkthroughs** 📖
**File:** `tutorials/02_deep_analysis_walkthroughs.md`
- **Time:** 15-30 min per model type
- **Best for:** Understanding specific architecture
- **Models covered:**
  - SqueezeNet (Image Classification)
  - BERT (Text/Transformers)
  - CLIP (Vision-Language)
  - GPU profilers (rocprof, NSight)

```bash
# Just read it
code tutorials/02_deep_analysis_walkthroughs.md
```

---

### 3. **Production Diagnostic Tool** 🛠️
**File:** `tools/kernel_efficiency_validator.py`
- **Time:** 2-5 minutes per model
- **Best for:** Automated validation, CI/CD
- **Output:** JSON/HTML reports + efficiency scores

```bash
python tools/kernel_efficiency_validator.py --model model.onnx --provider cuda
```

---

## 🚀 Choose Your Path

### Learning (3 hours total)
```
1. Read README.md (15 min)
   ↓
2. Run QUICKSTART.md (5 min)
   ↓
3. Open interactive notebook (45 min)
   ↓
4. Read relevant walkthrough (30 min)
   ↓
5. Profile your own model (45 min)
```

### Production (1 hour setup)
```
1. Install dependencies: pip install -r requirements.txt
   ↓
2. Test tool: python tools/kernel_efficiency_validator.py --help
   ↓
3. Validate model: python tools/kernel_efficiency_validator.py --model model.onnx
   ↓
4. Add to CI/CD pipeline
   ↓
5. Set up continuous monitoring
```

### Advanced (Full day)
```
1. Complete all learning paths
   ↓
2. Integrate GPU profilers (rocprof/nsight)
   ↓
3. Read all walkthroughs
   ↓
4. Create custom optimization scripts
   ↓
5. Set up trend tracking dashboard
```

---

## 🎯 The 10-Step Validation in 60 Seconds

| Step | What | Takes | Tool |
|------|------|-------|------|
| 1 | Check EP (no CPU fallback?) | 5s | `session.get_providers()` |
| 2 | Profile operations | 20s | SessionOptions.enable_profiling |
| 3 | Find bottlenecks | 10s | Parse profiling JSON |
| 4 | GPU-level metrics | 30s | rocprof / NSight (optional) |
| 5 | Try optimization levels | 20s | GraphOptimizationLevel |
| 6 | Detect fusion | 5s | Check ONNX graph |
| 7 | Benchmark latency | 30s | Throughput test |
| 8 | Arithmetic intensity | 10s | Manual calculation |
| 9 | Find red flags | 5s | Pattern detection |
| 10 | Validate config | 5s | Check provider order |

**Total:** ~2 minutes automated

---

## 🔥 Top Optimizations (in order of impact)

| Action | Time | Impact | Example |
|--------|------|--------|---------|
| **Enable GPU** | 1 hour | **100x speedup** | CPU→CUDA |
| **Fix CPU fallback** | 1 hour | **10x speedup** | Check operator support |
| **Full graph opt** | 5 min | **20-40%** | ORT_ENABLE_ALL |
| **Kernel fusion** | 1 day | **10-20%** | MatMul+Add, Conv+BatchNorm |
| **Batch optimization** | 1 hour | **5-15%** | Test batch sizes |
| **Quantization** | 1 day | **2-4x speedup** | Int8 conversion |

---

## 📊 Understanding Your Efficiency Score

```
Score 90-100: ✓ EXCELLENT       (Production ready)
Score 80-89:  ✓ GOOD             (Minor optimization possible)
Score 70-79:  ⚠️  ACCEPTABLE     (Some work needed)
Score 60-69:  ⚠️  NEEDS WORK      (Clear bottlenecks)
Score <60:    ❌ POOR             (Significant issues)
```

### What Affects Your Score?

```
Provider Usage (40%)      → No CPU fallback
GPU Utilization (30%)     → Not too many small ops
Kernel Fusion (20%)       → MatMul+Add, Conv+BatchNorm fused
Memory Efficiency (10%)   → Minimal data movement
```

---

## 💡 Common Bottlenecks by Model Type

### Image Class (ResNet, SqueezeNet, EfficientNet)
- **Bottleneck:** Conv operations (45-60%)
- **Fix:** Enable Conv+BatchNorm fusion
- **Expected:** 85+ efficiency score

### Transformers (BERT, GPT, RoBERTa)
- **Bottleneck:** Self-attention (50%+)
- **Fix:** Use fused attention, reduce seq_len
- **Expected:** 75-85 efficiency score

### Vision Transformers (ViT, CLIP)
- **Bottleneck:** Attention + patches (60%+)
- **Fix:** Fuse attention, optimize embeddings
- **Expected:** 80-90 efficiency score

### LLMs (Llama, Mistral, GPT-style)
- **Bottleneck:** Attention + Gemm (90%+)
- **Fix:** TensorRT, flashAttention, KV cache
- **Expected:** 70-85 efficiency score

### Recommendation (CLIP, Multimodal)
- **Bottleneck:** Vision encoder (60%+)
- **Fix:** Optimize vision path independently
- **Expected:** 80-88 efficiency score

---

## 🔧 Validation Commands Cheat Sheet

```bash
# Quick validation
python tools/kernel_efficiency_validator.py --model model.onnx

# With specific provider
python tools/kernel_efficiency_validator.py --model model.onnx --provider cuda
python tools/kernel_efficiency_validator.py --model model.onnx --provider rocm
python tools/kernel_efficiency_validator.py --model model.onnx --provider directml

# Export report
python tools/kernel_efficiency_validator.py --model model.onnx --output report.json

# Full analysis
python tools/kernel_efficiency_validator.py --model model.onnx --full-analysis

# All options
python tools/kernel_efficiency_validator.py \
    --model model.onnx \
    --provider cuda \
    --output report.json \
    --full-analysis
```

---

## 📈 Tracking Progress

```python
# After each optimization, save metrics:
{
    "timestamp": "2026-02-28T10:30:00",
    "model": "model.onnx",
    "provider": "cuda",
    "efficiency_score": 85.3,
    "bottleneck": "Conv (45%)",
    "action_taken": "Enabled Conv fusion",
    "improvement_percent": 15.0
}

# Track over time:
# Baseline: 70.0
# After fusion: 80.5  (+15%)
# After batch opt: 85.3  (+6%)
```

---

## ⚡ Red Flags Checklist

### Critical (Fix immediately)
- [ ] CPU fallback detected
- [ ] All ops on CPU

### High (Fix soon)
- [ ] >50 operators
- [ ] No fusion detected
- [ ] <40% GPU utilization

### Medium (Consider)
- [ ] Highly dispersed workload
- [ ] Large optimization gap
- [ ] Non-optimal batch size

### Low (Monitor)
- [ ] Memory copy overhead
- [ ] Kernel launch overhead

---

## 🎓 Learning Timeline

| Phase | Time | Deliverable |
|-------|------|-------------|
| **Phase 1: Setup** | 15 min | Environment ready, tool working |
| **Phase 2: Basics** | 1 hour | Understand 10-step process |
| **Phase 3: Hands-on** | 1 hour | Profile first model |
| **Phase 4: Deep Dive** | 2-4 hours | Understand architecture-specific issues |
| **Phase 5: Integration** | 4-8 hours | Integrate into CI/CD |
| **Phase 6: Optimization** | 1-5 days | Implement improvements |

**Total for basic competency:** 2-3 hours
**Total for production deployment:** 1-2 days

---

## 📞 Quick Help

**"I don't know where to start"**
→ Run: `jupyter notebook tutorials/01_interactive_learning.ipynb`

**"I have a specific model"**
→ Read: `tutorials/02_deep_analysis_walkthroughs.md`

**"I need quick validation"**
→ Run: `python tools/kernel_efficiency_validator.py --model model.onnx`

**"Something's not working"**
→ Check: `QUICKSTART.md` → Troubleshooting section

**"I want to integrate this"**
→ Read: `README.md` → Integration Guide section

---

## 🎯 Success Metrics

### Good Validation
- ✓ Efficiency score > 80
- ✓ No CPU fallback
- ✓ Identified bottleneck
- ✓ Clear optimization path

### Successful Optimization
- ✓ Efficiency score improved by 5+ points
- ✓ Specific action taken
- ✓ Improvements measured
- ✓ Changes documented

### Production Ready
- ✓ Efficiency score > 85
- ✓ Integrated into CI/CD
- ✓ Regular profiling enabled
- ✓ Regression detection active

---

## 🚀 Launch Checklist

Before deploying optimized model:

- [ ] Efficiency score > 80
- [ ] No P0/P1 red flags
- [ ] Accuracy verified (post-optimization)
- [ ] Benchmarked on target hardware
- [ ] Batch size optimal for use case
- [ ] Monitoring dashboard set up
- [ ] Regression tests in place
- [ ] Team trained on profiling

---

**Need more detail? Open README.md or one of the tutorials!**

*Last updated: 2026-02-28*
