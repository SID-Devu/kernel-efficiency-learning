# Quick Start Guide

## 5-Minute Setup

### Installation

```bash
# Clone or navigate to the suite
cd c:\workspace\kernel-efficiency-learning

# Install dependencies
pip install -r requirements.txt
```

### Test Your Installation

```bash
# Test Python tool
python tools/kernel_efficiency_validator.py --help

# Expected output:
# usage: kernel_efficiency_validator.py [-h] --model MODEL [--provider {cuda,rocm,directml,cpu,openvino,tensorrt}] [--output OUTPUT] [--full-analysis]
# ONNX Runtime Kernel Efficiency Validator
```

---

## Run Your First Validation

### Option 1: Command Line (Fastest - 2 minutes)

```powershell
# Validate an ONNX model
python tools/kernel_efficiency_validator.py `
    --model /path/to/your/model.onnx `
    --provider directml `
    --output results.json

# You'll see:
# ✓ Step 1: Provider verification
# ✓ Step 2: ORT profiling
# ✓ Step 3: Operator analysis
# ... (all 10 steps)
# ✓ Final efficiency score: 85.3/100
```

### Option 2: Interactive Notebook (Best for Learning - 20 minutes)

```bash
# Start Jupyter
jupyter notebook tutorials/01_interactive_learning.ipynb

# Then:
# 1. Run Setup cell (installs dependencies)
# 2. Follow Step 1-10 sequentially
# 3. See visualizations and charts
# 4. Create your own analysis
```

### Option 3: Read Walkthroughs (Best for Understanding - 15 minutes per model)

```bash
# Open in your editor
code tutorials/02_deep_analysis_walkthroughs.md

# Read sections for your model type:
# - SqueezeNet (image classification)
# - BERT (text embeddings)
# - CLIP (vision-language)
```

---

## Common Commands

### Validate with Different Providers

```bash
# AMD GPU (ROCm)
python tools/kernel_efficiency_validator.py --model model.onnx --provider rocm

# NVIDIA GPU (CUDA)
python tools/kernel_efficiency_validator.py --model model.onnx --provider cuda

# Windows GPU (DirectML)
python tools/kernel_efficiency_validator.py --model model.onnx --provider directml

# Intel GPU/CPU (OpenVINO)
python tools/kernel_efficiency_validator.py --model model.onnx --provider openvino

# CPU only (baseline)
python tools/kernel_efficiency_validator.py --model model.onnx --provider cpu
```

### Export Results

```bash
# JSON report
python tools/kernel_efficiency_validator.py --model model.onnx --provider cuda --output report.json

# Then analyze:
python << 'EOF'
import json

with open('report.json') as f:
    results = json.load(f)
    
score = results['efficiency_score']['overall_score']
print(f"Efficiency Score: {score:.1f}/100")

# Show red flags
for flag in results.get('step9_red_flags', []):
    print(f"  ⚠️  {flag}")
EOF
```

### Run Full Analysis

```powershell
# Detailed profiling and analysis
python tools/kernel_efficiency_validator.py `
    --model model.onnx `
    --provider cuda `
    --full-analysis `
    --output full_report.json
```

---

## Expected Output

### Console Output

```
Starting kernel efficiency validation...
Model: squeezenet.onnx
Provider: rocm

[Step 1] Verifying execution provider usage... ✓
[Step 2&3] Running ORT profiling and analyzing operators... ✓
[Step 5] Testing graph optimization levels... ✓
[Step 6] Detecting kernel fusion patterns... ✓
[Step 7] Benchmarking latency... ✓
[Step 9] Detecting red flags... ✓
[Step 10] Validating provider mapping... ✓
[Scoring] Calculating efficiency score... ✓

Validation complete!

================================================================================
ONNX RUNTIME KERNEL EFFICIENCY VALIDATION REPORT
================================================================================
Model: squeezenet.onnx
Timestamp: 2026-02-28T10:30:45.123456

📋 STEP 1: EXECUTION PROVIDER VERIFICATION
────────────────────────────────────────────────────────────────────────────────
  Requested: ROCmExecutionProvider
  Actual: ROCmExecutionProvider
  Fallback Risk: No ✓

📊 STEP 3: TOP 5 OPERATORS BY EXECUTION TIME
────────────────────────────────────────────────────────────────────────────────
  1. Conv
     Provider: ROCmExecutionProvider
     Time: 45.23ms (50.2% of total)
     Count: 26 ops, Avg: 1.74ms

  2. Gemm
     Provider: ROCmExecutionProvider
     Time: 30.45ms (33.8% of total)
     Count: 1 ops, Avg: 30.45ms

... (more operators)

📈 OVERALL EFFICIENCY SCORE
────────────────────────────────────────────────────────────────────────────────
  Provider Usage: 90.0/100
  GPU Utilization: 82.5/100
  Kernel Fusion: 75.0/100
  Memory Efficiency: 85.0/100
  OVERALL: 85.3/100

================================================================================
```

### JSON Output

```json
{
  "step1_provider": {
    "requested": "ROCmExecutionProvider",
    "actual": "ROCmExecutionProvider",
    "has_fallback": false,
    "fallback_risk": false,
    "all_providers": ["ROCmExecutionProvider", "CPUExecutionProvider"]
  },
  "step3_operators": [
    {
      "operator_type": "Conv",
      "execution_time_ms": 45.23,
      "execution_provider": "ROCmExecutionProvider",
      "count": 26,
      "avg_duration_ms": 1.74,
      "percent_of_total": 50.2
    },
    ...
  ],
  "efficiency_score": {
    "provider_usage": 90.0,
    "gpu_utilization": 82.5,
    "fusion_ratio": 75.0,
    "memory_efficiency": 85.0,
    "overall_score": 85.3
  },
  "step9_red_flags": []
}
```

---

## Next Steps After Validation

### If Score > 80: Production Ready ✓

```python
# Your model is well-optimized!
# Continue monitoring with regular profiling
# Consider deploying
```

### If Score 70-80: Good but Improvable

```python
# Recommendations from report:
# 1. Enable full graph optimization
# 2. Check for kernel fusion opportunities
# 3. Test different batch sizes

```powershell\npython tools/kernel_efficiency_validator.py `\n    --model model.onnx `\n    --provider cuda `\n    --full-analysis\n```

### If Score < 70: Significant Improvements Possible

```python
# High-impact actions:
# 1. Check for CPU fallback (step 1)
# 2. Profile with GPU tools (rocprof/nsight)
# 3. Consider operator optimization
# 4. Review red flags (step 9)

# Read walkthroughs for your model type:
# tutorials/02_deep_analysis_walkthroughs.md
```

---

## Troubleshooting

### "Module not found: onnxruntime"

```bash
pip install onnxruntime
```

### "Execution provider not available"

```python
import onnxruntime as ort
print(ort.get_available_providers())

# If GPU not listed:
# - Install GPU drivers
# - Install CUDA/ROCm
# - Reinstall ONNX Runtime: pip install -U onnxruntime-gpu
```

### "Model file not found"

```bash
# Check path exists:
ls -la /path/to/model.onnx

# Use absolute path:
python tools/kernel_efficiency_validator.py --model /full/path/model.onnx --provider cuda
```

### "Profiling produces empty results"

```python
# Make sure profiling is enabled BEFORE creating session
so = ort.SessionOptions()
so.enable_profiling = True  # ← Before session creation

session = ort.InferenceSession(model_path, sess_options=so, ...)
session.run(None, input_feed)
profile_file = session.end_profiling()  # ← Get the file
```

---

## Getting Help

1. **For basic questions:** Check the main README.md
2. **For learning:** Start with `01_interactive_learning.ipynb`
3. **For specific models:** See `02_deep_analysis_walkthroughs.md`
4. **For errors:** Check troubleshooting section above
5. **For advanced usage:** Review tool source code

---

## Key Metrics to Track

Save these metrics after each validation:

```python
import json
from datetime import datetime

results = {...}  # From validator output

metrics = {
    'timestamp': datetime.now().isoformat(),
    'model': 'your_model.onnx',
    'provider': 'cuda',
    'efficiency_score': results['efficiency_score']['overall_score'],
    'cpu_fallback_risk': results['step1_provider']['fallback_risk'],
    'red_flags_count': len(results['step9_red_flags']),
    'top_bottleneck': results['step3_operators'][0]['operator_type'],
}

print(json.dumps(metrics, indent=2))
```

---

## Estimated Time Investment

| Activity | Time | What You Get |
|----------|------|--------------|
| Run tool once | 2 min | Efficiency score & report |
| Complete interactive notebook | 45 min | Deep understanding |
| Profile your model + read walkthroughs | 1-2 hrs | Specific optimizations |
| Full integration into CI/CD | 1 day | Continuous monitoring |

---

**Ready to dive in? Start with the command above or open the interactive notebook! 🚀**
