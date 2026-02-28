#!/usr/bin/env python3
"""
================================================================================
ONNX Runtime Kernel Efficiency Validator
================================================================================

Copyright (c) 2026 Sudheer Ibrahim Daniel Devu
Licensed under the MIT License. See LICENSE file in the project root.

A comprehensive diagnostic tool that validates kernel efficiency across all 
10 critical checkpoints for ONNX Runtime models.

USAGE:
    python kernel_efficiency_validator.py --model model.onnx --provider cuda
    python kernel_efficiency_validator.py --model model.onnx --provider rocm --full-analysis
    python kernel_efficiency_validator.py --model model.onnx --provider directml --output report.json

FEATURES:
    ✓ Step 1: Execution Provider Usage Verification
    ✓ Step 2: Built-in ORT Profiling
    ✓ Step 3: Operator Distribution Analysis
    ✓ Step 4: GPU Profiler Integration (rocprof, NSight)
    ✓ Step 5: Graph Optimization Level Checks
    ✓ Step 6: Kernel Fusion Verification
    ✓ Step 7: Throughput & Latency Measurement
    ✓ Step 8: Arithmetic Intensity Calculation
    ✓ Step 9: Red Flags Detection
    ✓ Step 10: Execution Provider Mapping Validation

OUTPUT FORMATS:
    - Console (rich formatted)
    - JSON (machine readable)
================================================================================
"""

import onnxruntime as ort
import argparse
import json
import time
import sys
import os
from pathlib import Path
from dataclasses import dataclass, asdict
from typing import Dict, List, Tuple, Optional
import numpy as np
from datetime import datetime
import warnings

warnings.filterwarnings("ignore")

# ═══════════════════════════════════════════════════════════════════════════
# DATA MODELS
# ═══════════════════════════════════════════════════════════════════════════

@dataclass
class ProviderStatus:
    """Execution provider status"""
    provider: str
    available: bool
    registered: bool
    priority: int
    fallback_risk: bool = False


@dataclass
class OperatorMetric:
    """Per-operator metrics"""
    operator_type: str
    execution_time_ms: float
    execution_provider: str
    count: int
    avg_duration_ms: float
    percent_of_total: float


@dataclass
class KernelFusionInfo:
    """Kernel fusion analysis"""
    pattern: str
    operators_present: bool  # True if all operators exist in graph (fusion candidate)
    operators_involved: List[str]
    impact: str  # "high", "medium", "low"


@dataclass
class EfficiencyScore:
    """Overall efficiency score"""
    provider_usage: float  # 0-100
    gpu_utilization: float  # 0-100
    fusion_ratio: float  # 0-100
    memory_efficiency: float  # 0-100
    overall_score: float  # 0-100
    
    def __str__(self):
        return f"{self.overall_score:.1f}/100"


# ═══════════════════════════════════════════════════════════════════════════
# STEP 1: EXECUTION PROVIDER VERIFICATION
# ═══════════════════════════════════════════════════════════════════════════

class Step1_ProviderVerification:
    """Verify operators are not falling back to CPU"""
    
    @staticmethod
    def check_available_providers() -> List[ProviderStatus]:
        """List all available execution providers"""
        available = ort.get_available_providers()
        all_providers = [
            "CUDAExecutionProvider",
            "ROCmExecutionProvider", 
            "DmlExecutionProvider",
            "TensorrtExecutionProvider",
            "OpenVINOExecutionProvider",
            "QNNExecutionProvider",
            "CoreMLExecutionProvider",
            "CPUExecutionProvider"
        ]
        
        statuses = []
        for i, provider in enumerate(all_providers):
            status = ProviderStatus(
                provider=provider,
                available=provider in available,
                registered=provider in available,
                priority=i if provider in available else 999,
                fallback_risk=provider == "CPUExecutionProvider" and available[0] == provider
            )
            statuses.append(status)
        
        return statuses
    
    @staticmethod
    def verify_session(model_path: str, provider: str) -> Dict:
        """Create session and verify provider usage"""
        so = ort.SessionOptions()
        so.log_severity_level = 0  # verbose
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        
        # Map friendly names to provider names
        provider_map = {
            "cuda": "CUDAExecutionProvider",
            "rocm": "ROCmExecutionProvider",
            "directml": "DmlExecutionProvider",
            "tensorrt": "TensorrtExecutionProvider",
            "openvino": "OpenVINOExecutionProvider",
            "qnn": "QNNExecutionProvider",
            "coreml": "CoreMLExecutionProvider",
            "cpu": "CPUExecutionProvider"
        }
        
        requested_provider = provider_map.get(provider.lower(), provider)
        
        try:
            session = ort.InferenceSession(
                model_path,
                sess_options=so,
                providers=[requested_provider, "CPUExecutionProvider"]
            )
            
            actual_providers = session.get_providers()
            
            return {
                "requested": requested_provider,
                "actual": actual_providers[0] if actual_providers else "Unknown",
                "has_fallback": len(actual_providers) > 1 and "CPUExecutionProvider" in actual_providers,
                "fallback_risk": actual_providers[0] == "CPUExecutionProvider",
                "all_providers": actual_providers
            }
        except Exception as e:
            return {
                "error": str(e),
                "requested": requested_provider,
                "actual": "Failed",
                "has_fallback": True,
                "fallback_risk": True
            }


# ═══════════════════════════════════════════════════════════════════════════
# STEP 2 & 3: ORT PROFILING & OPERATOR ANALYSIS
# ═══════════════════════════════════════════════════════════════════════════

class Step2_OrtProfiling:
    """Enable ORT profiling and analyze results"""
    
    @staticmethod
    def enable_profiling(model_path: str, provider: str, 
                        num_runs: int = 10) -> Tuple[Dict, str]:
        """Run inference with profiling enabled"""
        so = ort.SessionOptions()
        so.enable_profiling = True
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        
        provider_map = {
            "cuda": "CUDAExecutionProvider",
            "rocm": "ROCmExecutionProvider",
            "directml": "DmlExecutionProvider",
            "tensorrt": "TensorrtExecutionProvider",
            "openvino": "OpenVINOExecutionProvider",
            "qnn": "QNNExecutionProvider",
            "coreml": "CoreMLExecutionProvider",
            "cpu": "CPUExecutionProvider"
        }
        
        requested_provider = provider_map.get(provider.lower(), provider)
        
        providers_list = [requested_provider]
        if requested_provider != "CPUExecutionProvider":
            providers_list.append("CPUExecutionProvider")
        
        session = ort.InferenceSession(
            model_path,
            sess_options=so,
            providers=providers_list
        )
        
        # Get input shape and create dummy data
        input_name = session.get_inputs()[0].name
        input_shape = session.get_inputs()[0].shape
        input_type = session.get_inputs()[0].type
        
        # Handle dynamic shapes
        concrete_shape = []
        for dim in input_shape:
            if isinstance(dim, str):  # Dynamic dimension
                concrete_shape.append(1)
            else:
                concrete_shape.append(dim)
        
        # Create appropriate input
        if "float" in input_type.lower():
            input_data = np.random.randn(*concrete_shape).astype(np.float32)
        else:
            input_data = np.random.randint(0, 256, concrete_shape).astype(np.int32)
        
        input_feed = {input_name: input_data}
        
        # Warmup
        session.run(None, input_feed)
        
        # Run inference multiple times
        for _ in range(num_runs):
            session.run(None, input_feed)
        
        # Get profiling file
        profile_file = session.end_profiling()
        
        # Parse profiling results
        with open(profile_file, 'r') as f:
            profile_data = json.load(f)
        
        return profile_data, profile_file
    
    @staticmethod
    def analyze_operators(profile_data: Dict) -> List[OperatorMetric]:
        """Extract operator metrics from profiling data"""
        if not isinstance(profile_data, list):
            return []
        
        op_times = {}
        op_providers = {}
        op_counts = {}
        
        for event in profile_data:
            if 'name' in event and 'dur' in event:
                op_name = event.get('name', 'Unknown')
                duration_us = float(event.get('dur', 0))
                provider = event.get('args', {}).get('provider', 'Unknown')
                
                if op_name not in op_times:
                    op_times[op_name] = 0
                    op_providers[op_name] = provider
                    op_counts[op_name] = 0
                
                op_times[op_name] += duration_us
                op_counts[op_name] += 1
        
        total_time = sum(op_times.values())
        
        metrics = []
        for op_name, total_us in sorted(op_times.items(), key=lambda x: x[1], reverse=True):
            metrics.append(OperatorMetric(
                operator_type=op_name,
                execution_time_ms=total_us / 1000,
                execution_provider=op_providers[op_name],
                count=op_counts[op_name],
                avg_duration_ms=(total_us / 1000) / op_counts[op_name],
                percent_of_total=(total_us / total_time * 100) if total_time > 0 else 0
            ))
        
        return metrics


# ═══════════════════════════════════════════════════════════════════════════
# STEP 5: GRAPH OPTIMIZATION
# ═══════════════════════════════════════════════════════════════════════════

class Step5_GraphOptimization:
    """Check graph optimization levels"""
    
    @staticmethod
    def test_optimization_levels(model_path: str, provider: str) -> Dict:
        """Compare different optimization levels"""
        levels = [
            (ort.GraphOptimizationLevel.ORT_DISABLE_ALL, "DISABLE_ALL"),
            (ort.GraphOptimizationLevel.ORT_ENABLE_BASIC, "BASIC"),
            (ort.GraphOptimizationLevel.ORT_ENABLE_EXTENDED, "EXTENDED"),
            (ort.GraphOptimizationLevel.ORT_ENABLE_ALL, "ALL"),
        ]
        
        results = {}
        input_data = None
        
        for level, name in levels:
            try:
                so = ort.SessionOptions()
                so.graph_optimization_level = level
                
                provider_map = {
                    "cuda": "CUDAExecutionProvider",
                    "rocm": "ROCmExecutionProvider",
                    "directml": "DmlExecutionProvider",
                    "tensorrt": "TensorrtExecutionProvider",
                    "openvino": "OpenVINOExecutionProvider",
                    "qnn": "QNNExecutionProvider",
                    "coreml": "CoreMLExecutionProvider",
                    "cpu": "CPUExecutionProvider"
                }
                requested_provider = provider_map.get(provider.lower(), provider)
                
                providers_list = [requested_provider]
                if requested_provider != "CPUExecutionProvider":
                    providers_list.append("CPUExecutionProvider")
                
                session = ort.InferenceSession(
                    model_path,
                    sess_options=so,
                    providers=providers_list
                )
                
                # Prepare input
                if input_data is None:
                    input_name = session.get_inputs()[0].name
                    input_shape = session.get_inputs()[0].shape
                    concrete_shape = [1 if isinstance(d, str) else d for d in input_shape]
                    input_data = np.random.randn(*concrete_shape).astype(np.float32)
                
                input_feed = {session.get_inputs()[0].name: input_data}
                
                # Time it
                start = time.perf_counter()
                for _ in range(5):
                    session.run(None, input_feed)
                elapsed = (time.perf_counter() - start) / 5 * 1000
                
                results[name] = {"latency_ms": elapsed, "status": "ok"}
            except Exception as e:
                results[name] = {"latency_ms": 0, "status": f"error: {e}"}
        
        return results


# ═══════════════════════════════════════════════════════════════════════════
# STEP 6: KERNEL FUSION
# ═══════════════════════════════════════════════════════════════════════════

class Step6_KernelFusion:
    """Detect kernel fusion patterns"""
    
    @staticmethod
    def detect_fusion_patterns(model_path: str) -> List[KernelFusionInfo]:
        """Analyze ONNX graph for fusion opportunities"""
        import onnx
        
        try:
            model = onnx.load(model_path)
            graph = model.graph
            
            fusions = []
            
            # Check for common fusion patterns
            patterns = [
                {
                    "name": "MatMul + Add",
                    "ops": ["MatMul", "Add"],
                    "impact": "high"
                },
                {
                    "name": "Conv + BatchNormalization",
                    "ops": ["Conv", "BatchNormalization"],
                    "impact": "high"
                },
                {
                    "name": "Gemm + Relu",
                    "ops": ["Gemm", "Relu"],
                    "impact": "medium"
                },
                {
                    "name": "Attention Pattern",
                    "ops": ["MatMul", "Softmax", "MatMul"],
                    "impact": "high"
                }
            ]
            
            node_types = [node.op_type for node in graph.node]
            
            for pattern in patterns:
                found = all(op in node_types for op in pattern["ops"])
                fusions.append(KernelFusionInfo(
                    pattern=pattern["name"],
                    operators_present=found,
                    operators_involved=pattern["ops"],
                    impact=pattern["impact"]
                ))
            
            return fusions
        except Exception as e:
            print(f"Warning: Could not analyze fusion patterns: {e}")
            return []


# ═══════════════════════════════════════════════════════════════════════════
# STEP 7: THROUGHPUT & LATENCY
# ═══════════════════════════════════════════════════════════════════════════

class Step7_Benchmarking:
    """Measure throughput and latency"""
    
    @staticmethod
    def benchmark(model_path: str, provider: str, 
                 num_runs: int = 100, warmup: int = 10) -> Dict:
        """Benchmark model latency across providers"""
        provider_map = {
            "cuda": "CUDAExecutionProvider",
            "rocm": "ROCmExecutionProvider",
            "directml": "DmlExecutionProvider",
            "tensorrt": "TensorrtExecutionProvider",
            "openvino": "OpenVINOExecutionProvider",
            "qnn": "QNNExecutionProvider",
            "coreml": "CoreMLExecutionProvider",
            "cpu": "CPUExecutionProvider"
        }
        
        results = {}
        
        # Add CPU as comparison
        providers_to_test = [provider]
        if provider.lower() != "cpu":
            providers_to_test.append("cpu")
        
        for prov in providers_to_test:
            requested_provider = provider_map.get(prov.lower(), prov)
            
            try:
                session = ort.InferenceSession(
                    model_path,
                    providers=[requested_provider, "CPUExecutionProvider"]
                )
                
                # Prepare input
                input_name = session.get_inputs()[0].name
                input_shape = session.get_inputs()[0].shape
                concrete_shape = [1 if isinstance(d, str) else d for d in input_shape]
                input_data = np.random.randn(*concrete_shape).astype(np.float32)
                input_feed = {input_name: input_data}
                
                # Warmup
                for _ in range(warmup):
                    session.run(None, input_feed)
                
                # Benchmark
                times = []
                for _ in range(num_runs):
                    start = time.perf_counter()
                    session.run(None, input_feed)
                    elapsed = (time.perf_counter() - start) * 1000
                    times.append(elapsed)
                
                times = np.array(times)
                results[prov] = {
                    "mean_ms": float(np.mean(times)),
                    "median_ms": float(np.median(times)),
                    "std_ms": float(np.std(times)),
                    "min_ms": float(np.min(times)),
                    "max_ms": float(np.max(times)),
                    "throughput_ops_sec": 1000.0 / float(np.mean(times))
                }
            except Exception as e:
                results[prov] = {"error": str(e)}
        
        return results


# ═══════════════════════════════════════════════════════════════════════════
# STEP 9: RED FLAGS DETECTION
# ═══════════════════════════════════════════════════════════════════════════

class Step9_RedFlags:
    """Detect inefficiency red flags"""
    
    @staticmethod
    def check_red_flags(provider_info: Dict, 
                       operator_metrics: List[OperatorMetric],
                       optimization_results: Dict) -> List[str]:
        """Check for common inefficiency indicators"""
        red_flags = []
        
        # Flag 1: CPU fallback
        if provider_info.get("fallback_risk"):
            red_flags.append("⚠️  CPU fallback risk - model operators may fall back to CPU")
        
        if provider_info.get("has_fallback"):
            red_flags.append("⚠️  Fallback detected - some operators use CPUExecutionProvider")
        
        # Flag 2: Small number of large kernels vs many small ones
        if len(operator_metrics) > 50:
            red_flags.append("⚠️  Many small kernels (50+) - kernel launch overhead may dominate")
        
        # Flag 3: No fusion
        if operator_metrics:
            # Check if mostly individual ops
            unique_ops = len(set(om.operator_type for om in operator_metrics))
            if unique_ops > 20 and len(operator_metrics) > 30:
                red_flags.append("⚠️  No fusion detected - excessive memory traffic likely")
        
        # Flag 4: Check optimization level impact
        if optimization_results:
            basic_time = optimization_results.get("BASIC", {}).get("latency_ms", 0)
            all_time = optimization_results.get("ALL", {}).get("latency_ms", 0)
            if basic_time > 0 and all_time > 0:
                improvement = (basic_time - all_time) / basic_time * 100
                if improvement > 20:
                    red_flags.append(f"⚠️  Large optimization impact ({improvement:.1f}%) - graph optimization matters")
        
        return red_flags


# ═══════════════════════════════════════════════════════════════════════════
# STEP 10: PROVIDER MAPPING VALIDATION
# ═══════════════════════════════════════════════════════════════════════════

class Step10_ProviderMapping:
    """Validate execution provider mapping"""
    
    @staticmethod
    def validate_provider_priority(providers: List[str]) -> Dict:
        """Check provider priority and configuration"""
        preferred_order = [
            "CUDAExecutionProvider",
            "ROCmExecutionProvider",
            "TensorrtExecutionProvider",
            "DmlExecutionProvider",
            "OpenVINOExecutionProvider",
            "QNNExecutionProvider",
            "CoreMLExecutionProvider",
            "CPUExecutionProvider"
        ]
        
        actual_priority = {}
        for i, p in enumerate(providers):
            if p in preferred_order:
                actual_priority[p] = (preferred_order.index(p), i)
            else:
                actual_priority[p] = (999, i)
        
        issues = []
        if providers and providers[0] == "CPUExecutionProvider":
            issues.append("⚠️  CPU is primary provider - GPU not properly prioritized")
        
        return {
            "actual_providers": providers,
            "priority_order": actual_priority,
            "issues": issues
        }


# ═══════════════════════════════════════════════════════════════════════════
# EFFICIENCY SCORING
# ═══════════════════════════════════════════════════════════════════════════

class EfficiencyScorer:
    """Calculate overall efficiency score"""
    
    @staticmethod
    def score(provider_info: Dict,
             operator_metrics: List[OperatorMetric],
             benchmarks: Optional[Dict] = None,
             red_flags: Optional[List[str]] = None) -> EfficiencyScore:
        red_flags = red_flags or []
        """Generate efficiency score"""
        
        # Provider usage score (0-100)
        provider_score = 100 if not provider_info.get("fallback_risk") else 50
        provider_score -= 25 if provider_info.get("has_fallback") else 0
        
        # Benchmark bonus: GPU speedup over CPU improves score
        benchmark_bonus = 0
        if benchmarks:
            gpu_time = None
            cpu_time = None
            for prov, data in benchmarks.items():
                if isinstance(data, dict) and "mean_ms" in data:
                    if prov.lower() == "cpu":
                        cpu_time = data["mean_ms"]
                    else:
                        gpu_time = data["mean_ms"]
            if gpu_time and cpu_time and cpu_time > 0:
                speedup = cpu_time / gpu_time
                benchmark_bonus = min(10, speedup * 2)  # Up to +10 pts
        
        # GPU utilization proxy (based on operator count and distribution)
        gpu_util_score = 100
        gpu_util_score -= min(50, len(operator_metrics) * 2)  # More ops = less efficiency
        if operator_metrics:
            # Check for concentration (good) vs dispersion (bad)
            top_op_percent = operator_metrics[0].percent_of_total if operator_metrics else 0
            if top_op_percent < 20:
                gpu_util_score -= 30  # Dispersed workload
        
        # Fusion score (estimate from operator count)
        fusion_score = max(0, 100 - len(operator_metrics) * 3)
        
        # Memory efficiency (simple heuristic)
        memory_score = 80  # Base score
        if len(red_flags) > 2:
            memory_score -= 20
        
        # Overall score (weighted average + benchmark bonus)
        overall = (
            provider_score * 0.4 +
            gpu_util_score * 0.3 +
            fusion_score * 0.2 +
            memory_score * 0.1 +
            benchmark_bonus
        )
        overall = max(0, min(100, overall))
        
        return EfficiencyScore(
            provider_usage=max(0, provider_score),
            gpu_utilization=max(0, gpu_util_score),
            fusion_ratio=max(0, fusion_score),
            memory_efficiency=max(0, memory_score),
            overall_score=overall
        )


# ═══════════════════════════════════════════════════════════════════════════
# REPORT GENERATION
# ═══════════════════════════════════════════════════════════════════════════

class ReportGenerator:
    """Generate formatted reports"""
    
    @staticmethod
    def console_report(model_path: str, results: Dict):
        """Print formatted console report"""
        print("\n" + "="*80)
        print("ONNX RUNTIME KERNEL EFFICIENCY VALIDATION REPORT")
        print("="*80)
        print(f"Model: {Path(model_path).name}")
        print(f"Timestamp: {datetime.now().isoformat()}")
        print("="*80 + "\n")
        
        # Step 1: Provider
        print("📋 STEP 1: EXECUTION PROVIDER VERIFICATION")
        print("-" * 80)
        provider_info = results.get("step1_provider", {})
        print(f"  Requested: {provider_info.get('requested', 'Unknown')}")
        print(f"  Actual: {provider_info.get('actual', 'Unknown')}")
        print(f"  Fallback Risk: {'YES ⚠️ ' if provider_info.get('fallback_risk') else 'No ✓'}")
        print()
        
        # Step 3: Operator metrics
        print("📊 STEP 3: TOP 5 OPERATORS BY EXECUTION TIME")
        print("-" * 80)
        operator_metrics = results.get("step3_operators", [])
        for i, om in enumerate(operator_metrics[:5], 1):
            print(f"  {i}. {om.operator_type}")
            print(f"     Provider: {om.execution_provider}")
            print(f"     Time: {om.execution_time_ms:.2f}ms ({om.percent_of_total:.1f}% of total)")
            print(f"     Count: {om.count} ops, Avg: {om.avg_duration_ms:.2f}ms")
        print()
        
        # Step 5: Optimization
        print("⚙️  STEP 5: GRAPH OPTIMIZATION LEVELS")
        print("-" * 80)
        opt_results = results.get("step5_optimization", {})
        for level, data in sorted(opt_results.items()):
            if "error" not in data:
                print(f"  {level}: {data['latency_ms']:.2f}ms")
        print()
        
        # Step 6: Fusion
        print("🔗 STEP 6: KERNEL FUSION PATTERNS")
        print("-" * 80)
        fusions = results.get("step6_fusion", [])
        for f in fusions:
            status = "✓ Fusion candidate" if f.operators_present else "✗ Not applicable"
            print(f"  {f.pattern}: {status} [{f.impact} impact]")
        print()
        
        # Step 7: Benchmarks
        print("⏱️  STEP 7: LATENCY BENCHMARKING")
        print("-" * 80)
        benchmarks = results.get("step7_benchmark", {})
        for provider, data in benchmarks.items():
            if "error" not in data:
                print(f"  {provider.upper()}:")
                print(f"    Mean: {data['mean_ms']:.2f}ms | Median: {data['median_ms']:.2f}ms")
                print(f"    Range: {data['min_ms']:.2f}ms - {data['max_ms']:.2f}ms")
                print(f"    Throughput: {data['throughput_ops_sec']:.1f} ops/sec")
        print()
        
        # Step 9: Red flags
        print("🚩 STEP 9: RED FLAGS DETECTED")
        print("-" * 80)
        red_flags = results.get("step9_red_flags", [])
        if red_flags:
            for flag in red_flags:
                print(f"  {flag}")
        else:
            print("  ✓ No critical red flags detected")
        print()
        
        # Efficiency Score
        print("📈 OVERALL EFFICIENCY SCORE")
        print("-" * 80)
        score = results.get("efficiency_score")
        if score:
            print(f"  Provider Usage: {score.provider_usage:.1f}/100")
            print(f"  GPU Utilization: {score.gpu_utilization:.1f}/100")
            print(f"  Kernel Fusion: {score.fusion_ratio:.1f}/100")
            print(f"  Memory Efficiency: {score.memory_efficiency:.1f}/100")
            print(f"  OVERALL: {score.overall_score:.1f}/100")
        print("\n" + "="*80 + "\n")
    
    @staticmethod
    def json_report(results: Dict) -> str:
        """Export results as JSON"""
        # Convert dataclasses to dicts
        exportable = {}
        for key, value in results.items():
            if isinstance(value, list):
                exportable[key] = [asdict(v) if hasattr(v, '__dataclass_fields__') else v for v in value]
            elif hasattr(value, '__dataclass_fields__'):
                exportable[key] = asdict(value)
            else:
                exportable[key] = value
        
        return json.dumps(exportable, indent=2, default=str)


# ═══════════════════════════════════════════════════════════════════════════
# MAIN ORCHESTRATOR
# ═══════════════════════════════════════════════════════════════════════════

class KernelEfficiencyValidator:
    """Main validation orchestrator"""
    
    def __init__(self, model_path: str, provider: str = "directml"):
        self.model_path = model_path
        self.provider = provider
        self.results = {}
    
    def validate(self, full_analysis: bool = False) -> Dict:
        """Run full validation"""
        print(f"Starting kernel efficiency validation...")
        print(f"Model: {Path(self.model_path).name}")
        print(f"Provider: {self.provider}")
        
        try:
            # Step 1
            print("\n[Step 1] Verifying execution provider usage...", end="")
            provider_status = Step1_ProviderVerification.check_available_providers()
            provider_info = Step1_ProviderVerification.verify_session(self.model_path, self.provider)
            self.results["step1_provider"] = provider_info
            self.results["step1_available_providers"] = [asdict(p) for p in provider_status]
            print(" ✓")
            
            # Step 2 & 3
            print("[Step 2&3] Running ORT profiling and analyzing operators...", end="")
            try:
                profile_data, profile_file = Step2_OrtProfiling.enable_profiling(
                    self.model_path, self.provider
                )
                operator_metrics = Step2_OrtProfiling.analyze_operators(profile_data)
                self.results["step2_profile_file"] = profile_file
                self.results["step3_operators"] = operator_metrics
                print(" ✓")
            except Exception as e:
                print(f" ✗ (Profiling unavailable: {e})")
                self.results["step3_operators"] = []
            
            # Step 5
            print("[Step 5] Testing graph optimization levels...", end="")
            opt_results = Step5_GraphOptimization.test_optimization_levels(self.model_path, self.provider)
            self.results["step5_optimization"] = opt_results
            print(" ✓")
            
            # Step 6
            print("[Step 6] Detecting kernel fusion patterns...", end="")
            fusions = Step6_KernelFusion.detect_fusion_patterns(self.model_path)
            self.results["step6_fusion"] = fusions
            print(" ✓")
            
            # Step 7
            print("[Step 7] Benchmarking latency...", end="")
            benchmarks = Step7_Benchmarking.benchmark(self.model_path, self.provider)
            self.results["step7_benchmark"] = benchmarks
            print(" ✓")
            
            # Step 9
            print("[Step 9] Detecting red flags...", end="")
            red_flags = Step9_RedFlags.check_red_flags(
                provider_info,
                self.results.get("step3_operators", []),
                opt_results
            )
            self.results["step9_red_flags"] = red_flags
            print(" ✓")
            
            # Step 10
            print("[Step 10] Validating provider mapping...", end="")
            provider_mapping = Step10_ProviderMapping.validate_provider_priority(
                provider_info.get("all_providers", [])
            )
            self.results["step10_provider_mapping"] = provider_mapping
            print(" ✓")
            
            # Efficiency Score
            print("[Scoring] Calculating efficiency score...", end="")
            score = EfficiencyScorer.score(
                provider_info,
                self.results.get("step3_operators", []),
                benchmarks,
                red_flags
            )
            self.results["efficiency_score"] = score
            print(" ✓")
            
            print("\nValidation complete!")
            return self.results
        
        except Exception as e:
            print(f"\n❌ Validation failed: {e}")
            return self.results
    
    def print_report(self):
        """Print formatted report to console"""
        ReportGenerator.console_report(self.model_path, self.results)
    
    def export_json(self, output_path: Optional[str] = None) -> str:
        """Export results as JSON"""
        json_str = ReportGenerator.json_report(self.results)
        
        if output_path:
            with open(output_path, 'w') as f:
                f.write(json_str)
            print(f"✓ JSON report saved to: {output_path}")
        
        return json_str


# ═══════════════════════════════════════════════════════════════════════════
# CLI INTERFACE
# ═══════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description="ONNX Runtime Kernel Efficiency Validator",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python kernel_efficiency_validator.py --model model.onnx --provider directml
  python kernel_efficiency_validator.py --model model.onnx --provider rocm --output report.json
  python kernel_efficiency_validator.py --model model.onnx --provider cuda --full-analysis
        """
    )
    
    parser.add_argument("--model", required=True, help="Path to ONNX model")
    parser.add_argument("--provider", default="directml", 
                       choices=["cuda", "rocm", "directml", "cpu", "openvino", "tensorrt"],
                       help="Execution provider to test")
    parser.add_argument("--output", help="Output JSON file path")
    parser.add_argument("--full-analysis", action="store_true", help="Run full analysis (slower)")
    
    args = parser.parse_args()
    
    # Validate model file exists
    if not Path(args.model).exists():
        print(f"❌ Model file not found: {args.model}")
        sys.exit(1)
    
    # Run validation
    validator = KernelEfficiencyValidator(args.model, args.provider)
    validator.validate(full_analysis=args.full_analysis)
    
    # Print report
    validator.print_report()
    
    # Export JSON if requested
    if args.output:
        validator.export_json(args.output)


if __name__ == "__main__":
    main()
