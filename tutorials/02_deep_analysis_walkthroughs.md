# Deep Analysis Walkthroughs: Kernel Efficiency in ONNX Runtime

## Real-World Model Profiling Guides

This document provides **step-by-step walkthroughs** for profiling real ONNX models and interpreting results.

---

## Table of Contents

1. [Walkthrough 1: SqueezeNet Image Classification](#walkthrough-1-squeezenet-image-classification)
2. [Walkthrough 2: BERT Text Embedding (Transformer Model)](#walkthrough-2-bert-text-embedding)
3. [Walkthrough 3: CLIP Vision-Language Model](#walkthrough-3-clip-vision-language-model)
4. [Walkthrough 4: Interpreting ORT Profiling JSON](#walkthrough-4-interpreting-ort-profiling-json)
5. [Walkthrough 5: GPU Profiler Integration (ROCm/CUDA)](#walkthrough-5-gpu-profiler-integration)

---

## Walkthrough 1: SqueezeNet Image Classification

**Model:** SqueezeNet v1.1 (1.2MB, ~<50M parameters)  
**Input:** Image batch [N, 3, 224, 224]  
**Output:** Classification logits [N, 1000]  
**Task:** Identify which operations are bottlenecks

### Step 1.1: Enable Profiling

```python
import onnxruntime as ort
import numpy as np
import json

# Create session OPTIONS with profiling enabled
so = ort.SessionOptions()
so.enable_profiling = True
so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL  # Critical!

# Load model
session = ort.InferenceSession(
    "Assets/SqueezeNet/SqueezeNet.onnx",
    sess_options=so,
    providers=["DmlExecutionProvider", "CPUExecutionProvider"]  # Windows GPU
)

# Prepare input
input_name = session.get_inputs()[0].name  # "data"
input_shape = session.get_inputs()[0].shape  # (1, 3, 224, 224)

input_data = np.random.randn(1, 3, 224, 224).astype(np.float32)
input_feed = {input_name: input_data}

# Warmup runs
for _ in range(3):
    session.run(None, input_feed)

# Production runs (capture these in profile)
for i in range(10):
    output = session.run(None, input_feed)
    print(f"Run {i+1}: Output shape = {output[0].shape}")

# Get profiling file
profile_file = session.end_profiling()
print(f"Profile saved to: {profile_file}")
```

### Step 1.2: Parse and Analyze Profile

```python
# Load profiling JSON
with open(profile_file, 'r') as f:
    events = json.load(f)

print(f"Total events: {len(events)}")

# Extract operator metrics
op_metrics = {}
for event in events:
    if 'name' in event and 'dur' in event:
        op = event['name']
        duration_us = float(event['dur'])  # Microseconds
        
        if op not in op_metrics:
            op_metrics[op] = {'time': 0, 'count': 0}
        
        op_metrics[op]['time'] += duration_us
        op_metrics[op]['count'] += 1

# Sort by time
sorted_ops = sorted(op_metrics.items(), key=lambda x: x[1]['time'], reverse=True)

print("\nTop 10 operators by execution time:")
print("="*70)
print(f"{'Operator':<30} {'Time (ms)':<12} {'Count':<8} {'Avg (ms)':<10}")
print("-"*70)

total_time = sum(m['time'] for m in op_metrics.values())

for i, (op, m) in enumerate(sorted_ops[:10], 1):
    time_ms = m['time'] / 1000
    avg_ms = time_ms / m['count']
    percent = (m['time'] / total_time * 100) if total_time > 0 else 0
    print(f"{i}. {op:<27} {time_ms:>10.2f}ms {m['count']:>7} {avg_ms:>9.3f}ms ({percent:.1f}%)")
```

### Analysis: SqueezeNet Bottlenecks

**Expected Results:**

| Operator | Time | Count | Impact |
|----------|------|-------|--------|
| Conv | 45ms | 26 | ~50% - Convolutions dominate |
| Relu | 15ms | 37 | ~17% - Activation functions |
| MaxPool | 8ms | 13 | ~9% - Pooling operations |
| Gemm/MatMul | 30ms | 1 | ~33% - Final classification layer |
| Add | 2ms | 26 | ~2% - Skip connections |

**Key Insight:** Conv (45ms) + Gemm (30ms) = 83% of time!

### Optimization Strategy for SqueezeNet

1. **Profile conv kernels** with rocprof/NSight to check occupancy
2. **Check if Conv+Add fusion** is happening (skip connections)
3. **Profile with different batch sizes** - SqueezeNet scales well with batching
4. **Consider Int8 quantization** - SqueezeNet is robust to quantization

---

## Walkthrough 2: BERT Text Embedding (Transformer Model)

**Model:** Google BERT base-multilingual (110M parameters)  
**Input:** Token IDs [batch_size, seq_length=512]  
**Output:** Embeddings [batch_size, 512, 768]  
**Task:** Identify Transformer bottleneck (likely self-attention)

### Step 2.1: BERT-Specific Profiling Setup

```python
import onnxruntime as ort
import numpy as np
from transformers import AutoTokenizer

# Get tokenizer
tokenizer = AutoTokenizer.from_pretrained("google-bert/bert-base-multilingual-cased")

so = ort.SessionOptions()
so.enable_profiling = True
so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
so.intra_op_num_threads = 4  # Control thread count for comparison

session = ort.InferenceSession(
    "Assets/googlebert/model.onnx",
    sess_options=so,
    providers=["DmlExecutionProvider"]
)

# Get input shape from session
input_ids_shape = session.get_inputs()[0].shape
print(f"Input shape: {input_ids_shape}")

# Tokenize sample text
text = "This is a sample sentence for testing BERT model inference performance."
tokens = tokenizer(text, return_tensors="np", padding=True)

input_ids = tokens['input_ids'].astype(np.int64)
attention_mask = tokens['attention_mask'].astype(np.int64)
token_type_ids = tokens['token_type_ids'].astype(np.int64)

input_feed = {
    session.get_inputs()[0].name: input_ids,
    session.get_inputs()[1].name: attention_mask,
    session.get_inputs()[2].name: token_type_ids,
}

print(f"Input IDs shape: {input_ids.shape}")

# Run with profiling
for i in range(5):
    output = session.run(None, input_feed)

profile_file = session.end_profiling()
```

### Step 2.2: Transformer Block Analysis

```python
import json

with open(profile_file, 'r') as f:
    events = json.load(f)

# Categorize operations
categories = {
    'Attention': [],
    'Embedding': [],
    'Linear': [],
    'Normalization': [],
    'Activation': [],
    'Other': []
}

for event in events:
    op = event.get('name', '')
    duration = float(event.get('dur', 0))
    
    if 'Attention' in op or 'MatMul' in op and 'QK' in op:
        categories['Attention'].append(duration)
    elif 'Embedding' in op:
        categories['Embedding'].append(duration)
    elif 'Gemm' in op or 'MatMul' in op:
        categories['Linear'].append(duration)
    elif 'LayerNormalization' in op or 'ReduceMean' in op or 'ReduceSum' in op:
        categories['Normalization'].append(duration)
    elif 'Relu' in op or 'Gelu' in op or 'Sigmoid' in op:
        categories['Activation'].append(duration)
    else:
        categories['Other'].append(duration)

print("\nTransformer Block Breakdown:")
print("="*50)
total_time = sum(sum(times) for times in categories.values())

for category, times in sorted(categories.items(), key=lambda x: sum(x[1]), reverse=True):
    total_cat = sum(times)
    percent = (total_cat / total_time * 100) if total_time > 0 else 0
    print(f"{category:<20} {total_cat/1000:>10.2f}ms ({percent:>5.1f}%)")
```

### Analysis: BERT Bottlenecks

**Expected Results:**

| Component | Time | Percent | Notes |
|-----------|------|---------|-------|
| **Attention** (Q·K^T, Softmax, V) | 45ms | ~50% | **Dominates! Quadratic in sequence length** |
| **Linear Layers** (Gemm) | 30ms | ~33% | Feed-forward networks |
| **Embedding** | 8ms | ~9% | Token + position embeddings |
| **Normalization** | 5ms | ~6% | LayerNorm |
| **Activation** | 2ms | ~2% | GELU, Relu |

**Critical Insight:** Self-attention is O(n²) in sequence length!

### BERT Optimization Strategies

1. **Attention Fusion** - Fuse Q·K^T + Softmax + V into single kernel
   - Check if "FusedMHA" or "Attention" nodes exist
   - With fusion: 40% speedup possible

2. **Length Reduction**
   - Use `max_seq_length < 512` when possible
   - Attention time = O(seq_length²)

3. **Quantization**
   - BERT works well with Int8 quantization
   - Typical speedup: 2-3x

4. **Multi-GPU**
   - Split sequence across GPUs
   - Linear speedup with # of GPUs

---

## Walkthrough 3: CLIP Vision-Language Model

**Model:** OpenAI CLIP ViT-B/32 (149M parameters)  
**Input:** Images [batch, 3, 224, 224] + Text [batch, 77]  
**Output:** Image embeddings [batch, 512] + Text embeddings [batch, 512]  
**Task:** Identify dual-encoder bottlenecks

### Step 3.1: Dual-Encoder Profiling

```python
import onnxruntime as ort
import numpy as np

so = ort.SessionOptions()
so.enable_profiling = True
so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

session = ort.InferenceSession(
    "Assets/openaiclip32/model.onnx",
    sess_options=so,
    providers=["ROCmExecutionProvider", "CPUExecutionProvider"]  # AMD GPU
)

# Prepare inputs
batch_size = 32

# Image input
image_input = np.random.randn(batch_size, 3, 224, 224).astype(np.float32)

# Text input (token IDs, max 77 tokens for CLIP)
text_input = np.random.randint(0, 49408, (batch_size, 77)).astype(np.int64)

input_feed = {
    session.get_inputs()[0].name: image_input,
    session.get_inputs()[1].name: text_input,
}

# Run inference
for i in range(10):
    image_emb, text_emb = session.run(None, input_feed)

profile_file = session.end_profiling()
```

### Step 3.2: Image vs Text Encoder Comparison

```python
import json

with open(profile_file, 'r') as f:
    events = json.load(f)

# Separate image and text streams
image_ops = []
text_ops = []
combined_ops = []

for event in events:
    op_name = event.get('name', '')
    duration = float(event.get('dur', 0))
    
    if 'vision' in op_name.lower() or 'image' in op_name.lower():
        image_ops.append((op_name, duration))
    elif 'text' in op_name.lower() or 'token' in op_name.lower():
        text_ops.append((op_name, duration))
    else:
        # Shared layers (attention, pool)
        combined_ops.append((op_name, duration))

image_time = sum(d for _, d in image_ops) / 1000000
text_time = sum(d for _, d in text_ops) / 1000000
combined_time = sum(d for _, d in combined_ops) / 1000000

total = image_time + text_time + combined_time

print("CLIP Dual-Encoder Analysis:")
print("="*60)
print(f"Image Encoder:    {image_time:>7.2f}ms ({image_time/total*100:>5.1f}%)")
print(f"Text Encoder:     {text_time:>7.2f}ms ({text_time/total*100:>5.1f}%)")
print(f"Shared Layers:    {combined_time:>7.2f}ms ({combined_time/total*100:>5.1f}%)")
print(f"Total Time:       {total:>7.2f}ms")
print("="*60)
```

### Analysis: CLIP Bottlenecks

**Expected Results:**

| Component | Typical Time | Reason |
|-----------|--------------|--------|
| **Vision Transformer** | 60% | 12 transformer blocks + attention layers |
| **Text Transformer** | 30% | 12 transformer blocks, shorter sequence |
| **Projection Heads** | 10% | Final embeddings + normalization |

**Key Insight:** Vision encoder dominates (image = 224×224 = 50K pixels vs text = 77 tokens)

### CLIP Optimization Strategies

1. **Joint Optimization**
   - Profile both encoders simultaneously
   - Look for bottleneck encoder

2. **Batch Size Scaling**
   - Larger batches = better GPU utilization
   - Test batch_size = [1, 8, 16, 32, 64]

3. **Attention Optimization**
   - Vision Transformer has lots of attention
   - Fused attention can 2x speedup

4. **Quantization**
   - CLIP is robust to Int8
   - Typical speedup: 2-3x

---

## Walkthrough 4: Interpreting ORT Profiling JSON

### 4.1: Profile JSON Structure

```json
[
  {
    "name": "onnxruntime_test/Conv[conv1]",
    "ph": "X",  // "X" = complete event
    "ts": 1234567,  // Timestamp (microseconds)
    "dur": 5000,  // Duration (microseconds)
    "cat": "Node",
    "args": {
      "op_name": "Conv",
      "provider": "MIGraphXExecutionProvider",
      "graph_node": "conv1",
      "execution_provider": "MIGraphX",
      "graph_node_index": "0"
    }
  }
]
```

### 4.2: Key Metrics to Extract

```python
import json
from collections import defaultdict

def analyze_profile_detailed(profile_file):
    """Extract all important metrics from ORT profile JSON"""
    
    with open(profile_file, 'r') as f:
        events = json.load(f)
    
    metrics = {
        'total_events': len(events),
        'ops_by_type': defaultdict(lambda: {'count': 0, 'time': 0}),
        'ops_by_provider': defaultdict(lambda: {'count': 0, 'time': 0}),
        'graph_nodes': defaultdict(lambda: {'count': 0, 'time': 0}),
        'cpu_ops': [],
        'gpu_ops': [],
    }
    
    for event in events:
        if 'dur' not in event or 'args' not in event:
            continue
        
        op_name = event['args'].get('op_name', 'Unknown')
        provider = event['args'].get('provider', 'Unknown')
        duration = float(event['dur'])
        
        # Track by type
        metrics['ops_by_type'][op_name]['count'] += 1
        metrics['ops_by_type'][op_name]['time'] += duration
        
        # Track by provider
        metrics['ops_by_provider'][provider]['count'] += 1
        metrics['ops_by_provider'][provider]['time'] += duration
        
        # Track CPU vs GPU
        if 'CPU' in provider:
            metrics['cpu_ops'].append((op_name, duration))
        else:
            metrics['gpu_ops'].append((op_name, duration))
    
    # Calculate statistics
    total_time = sum(op['time'] for op in metrics['ops_by_type'].values())
    
    print("\nOP Type Distribution:")
    print("="*70)
    for op_type, data in sorted(metrics['ops_by_type'].items(), 
                                key=lambda x: x[1]['time'], reverse=True)[:10]:
        percent = (data['time'] / total_time * 100) if total_time > 0 else 0
        print(f"{op_type:<20} {data['time']/1000:>10.2f}ms ({percent:>5.1f}%)")
    
    print("\nExecution Provider Distribution:")
    print("="*70)
    for provider, data in sorted(metrics['ops_by_provider'].items(),
                                 key=lambda x: x[1]['time'], reverse=True):
        percent = (data['time'] / total_time * 100) if total_time > 0 else 0
        print(f"{provider:<20} {data['time']/1000:>10.2f}ms ({percent:>5.1f}%)")
    
    # Critical check: CPU fallback
    cpu_time = sum(d for _, d in metrics['cpu_ops'])
    gpu_time = sum(d for _, d in metrics['gpu_ops'])
    
    print(f"\nCPU vs GPU:")
    print("="*70)
    print(f"CPU Time: {cpu_time/1000:>10.2f}ms ({cpu_time/total_time*100 if total_time > 0 else 0:>5.1f}%)")
    print(f"GPU Time: {gpu_time/1000:>10.2f}ms ({gpu_time/total_time*100 if total_time > 0 else 0:>5.1f}%)")
    
    if cpu_time > total_time * 0.1:  # >10% CPU
        print("\n⚠️  WARNING: >10% of time on CPU - check for fallback!")
    
    return metrics

# Use it
metrics = analyze_profile_detailed(profile_file)
```

### 4.3: Red Flags to Look For

```python
def check_red_flags(metrics, total_time):
    """Identify inefficiencies from profile data"""
    
    flags = []
    
    # Flag 1: CPU fallback
    cpu_data = metrics['ops_by_provider'].get('CPUExecutionProvider', {'count': 0, 'time': 0})
    cpu_time = cpu_data['time'] if isinstance(cpu_data, dict) else 0
    if cpu_time > total_time * 0.1:
        flags.append("CRITICAL: >10% CPU fallback detected")
    
    # Flag 2: Many small kernels
    op_count = sum(op['count'] for op in metrics['ops_by_type'].values())
    if op_count > 100:
        flags.append(f"WARNING: {op_count} operations (many small kernels = overhead)")
    
    # Flag 3: Uneven distribution
    sorted_ops = sorted(metrics['ops_by_type'].values(), key=lambda x: x['time'], reverse=True)
    if sorted_ops:
        top_op_percent = sorted_ops[0]['time'] / total_time
        if top_op_percent < 0.15:
            flags.append("INFO: Workload is very dispersed (good for parallelism)")
    
    return flags

flags = check_red_flags(metrics, sum(op['time'] for op in metrics['ops_by_type'].values()))
for flag in flags:
    print(flag)
```

---

## Walkthrough 5: GPU Profiler Integration (ROCm/CUDA)

### 5.1: ROCm Profiling (AMD GPUs)

**Tools Required:**
- `rocprof` (ROCm profiler)
- `rocm-smi` (ROCm system monitor)

#### Step 1: Create inference script

```python
# infer_squeezenet.py
import onnxruntime as ort
import numpy as np
import time

def run_inference():
    session = ort.InferenceSession(
        "Assets/SqueezeNet/SqueezeNet.onnx",
        providers=["ROCmExecutionProvider", "CPUExecutionProvider"]
    )
    
    input_data = np.random.randn(1, 3, 224, 224).astype(np.float32)
    input_feed = {session.get_inputs()[0].name: input_data}
    
    # Warmup
    for _ in range(3):
        session.run(None, input_feed)
    
    # Profile runs
    for i in range(20):
        start = time.time()
        output = session.run(None, input_feed)
        elapsed = (time.time() - start) * 1000
        print(f"Run {i+1}: {elapsed:.2f}ms")

if __name__ == "__main__":
    run_inference()
```

#### Step 2: Run with rocprof

```bash
# Method 1: Basic profiling
rocprof --timestamp on python infer_squeezenet.py

# Method 2: Detailed kernel analysis
rocprof --kernel-stats python infer_squeezenet.py

# Method 3: Custom counter collection
rocprof --metrics SQ_WAVES,SQ_LDS_BANK_CONFLICT,SQ_ACTIVE_INST_FETCHES python infer_squeezenet.py
```

#### Step 3: Analyze rocprof output

```bash
# Opens results_0.csv with kernel statistics
cat results_0.csv

# Look for:
# - Kernel name (which Conv/Gemm is running)
# - Duration (execution time)
# - Grid/Block configuration
# - LDS usage
# - VGPR (registers) usage
```

#### Example rocprof output parsing:

```python
import pandas as pd

def analyze_rocprof_results(csv_file="results_0.csv"):
    """Parse rocprof CSV output"""
    
    df = pd.read_csv(csv_file)
    
    # Select important columns
    cols = ['Name', 'Avg_us', 'Count', 'Max_us', 'Min_us']
    df_filtered = df[cols].copy()
    
    # Sort by average duration
    df_sorted = df_filtered.sort_values('Avg_us', ascending=False)
    
    print("Top ROCm Kernels by Execution Time:")
    print("="*80)
    print(df_sorted.head(15).to_string(index=False))
    
    # Identify bottlenecks
    total_time = df['Avg_us'].sum()
    df_sorted['Percent'] = df_sorted['Avg_us'] / total_time * 100
    
    print("\n\nTop Kernels % of Total:")
    for idx, row in df_sorted.head(5).iterrows():
        print(f"{row['Name']:<40} {row['Avg_us']:>10.0f}us ({row['Percent']:>5.1f}%)")

analyze_rocprof_results()
```

### 5.2: NVIDIA CUDA Profiling

**Tools Required:**
- `nsight-systems` (system-level profiling)
- `nsys` (command-line tool)
- Or open output in Nsight Compute

#### Run with nsys

```bash
# Basic profiling
nsys profile -o profile python infer_squeezenet.py

#  Detailed GPU metrics
nsys profile -o profile --gpu-metrics-device 0 python infer_squeezenet.py

# Open results in GUI
nsys-ui profile.nsys-rep
```

#### Analyze with Nsight Compute

```bash
# Profile specific CUDA kernels
ncu --set full python infer_squeezenet.py

# Summary metrics
ncu --metrics=sm_efficiency,memory_throughput,dram_throughput python infer_squeezenet.py
```

### 5.3: Key GPU Metrics to Check

| Metric | Target | Meaning |
|--------|--------|---------|
| **Wave Occupancy** | >80% | % of GPU waves active |
| **VGPR Usage** | <200 | Registers per thread (lower = more occupancy) |
| **LDS Usage** | <50KB | Shared memory usage |
| **Memory Bandwidth** | >90% | Utilization of memory bus |
| **Compute Efficiency** | >70% | % cycles doing actual compute |
| **Cache Hit Rate** | >85% | L1/L2 cache effectiveness |

---

## Summary: Profiling Checklist

### Before Profiling

- [ ] Model is built and ready
- [ ] Execution provider is correctly configured
- [ ] Input data is prepared
- [ ] Graph optimization level is set

### During Profiling

- [ ] Enable `SessionOptions.enable_profiling = True`
- [ ] Run 10+ iterations (not just 1)
- [ ] Let warmup finish before measuring
- [ ] Save profile JSON file
- [ ] Take note of provider being used

### After Profiling

- [ ] Parse profile JSON
- [ ] Identify top 3 bottleneck operators
- [ ] Check for CPU fallback
- [ ] Verify operator fusion
- [ ] Run GPU profiler (rocprof/nsys)
- [ ] Calculate efficiency score

### Optimization Actions

- [ ] Enable full graph optimization
- [ ] Batch operations for better throughput
- [ ] Consider operator quantization
- [ ] Profile again to measure improvement

---

## References

- [ONNX Runtime Profiling Docs](https://onnxruntime.ai/docs/performance/profiling)
- [ROCm Profiling Guide](https://rocmdocs.amd.com/en/latest/deploy/linux/index.html)
- [NVIDIA Nsight Documentation](https://docs.nvidia.com/nsight-systems/)
- [Roofline Model for Performance Analysis](https://www.eecs.berkeley.edu/~demmel/papers/RooflineVSCode.pdf)
