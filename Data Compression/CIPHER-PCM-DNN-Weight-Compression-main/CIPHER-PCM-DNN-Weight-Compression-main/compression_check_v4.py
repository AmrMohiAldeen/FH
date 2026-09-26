import matplotlib.pyplot as plt
import os
import sys
import math
import argparse
import copy
import numpy as np
import torch
import torch.nn as nn

# Import previous compression functions from repository
from compression_methods import (
    preprocess_layer_fpc,
    weight_8_to_32,
    compress_layer_huffman,
    compress_layer_fpc,
    compress_layer_rfpc,
    compress_layer_arithmetic
)
from fpc import fpc_compress_vectorized_reduced
from huffman import build_huffman_tree, build_huffman_codes, calculate_tree_size
from arithmetic_coding import compress_layer_arithmetic_stats
import cifar10_models as cm

# Available model map
MODEL_MAP = {
    "resnet18": {
        "constructor": cm.resnet18,
        "checkpoint": "./checkpoint/resnet18.pt",
        "aliases": ["resnet18", "resnet"]
    },
    "googlenet": {
        "constructor": cm.googlenet,
        "checkpoint": "./checkpoint/googlenet.pt",
        "aliases": ["googlenet", "lenet", "LeNet"]
    },
    "inception": {
        "constructor": cm.Inception3,
        "checkpoint": "./checkpoint/inception_v3.pt",
        "aliases": ["inception", "Inception", "Inception3"]
    },
    "vgg16": {
        "constructor": cm.vgg16_bn,
        "checkpoint": "./checkpoint/vgg16_bn.pt",
        "aliases": ["vgg16", "vgg16_bn", "vgg"]
    },
    "densenet": {
        "constructor": cm.densenet121,
        "checkpoint": "./checkpoint/densenet121.pt",
        "aliases": ["densenet", "densenet121"]
    },
    "mobilenetv2": {
        "constructor": cm.mobilenet_v2,
        "checkpoint": "./checkpoint/mobilenet_v2.pt",
        "aliases": ["mobilenetv2", "mobilenet_v2", "mobilenet"]
    },
    "convnext_v2": {
        "constructor": cm.convnextv2_nano,
        "checkpoint": "./checkpoint/convnextv2_nano.pt",
        "aliases": ["convnext_v2", "convnextv2", "convnext"]
    },
    "cct": {
        "constructor": cm.cct_7_3x1,
        "checkpoint": "./checkpoint/cct_7_3x1.pt",
        "aliases": ["cct", "cct_7_3x1", "transformer"]
    },
    "mobilenet_v4": {
        "constructor": cm.mobilenet_v4,
        "checkpoint": "./checkpoint/mobilenet_v4.pt",
        "aliases": ["mobilenet_v4", "mobilenetv4"]
    }
}


def compute_integral_part(input_tensor, overflow_rate=0.0):
    """Computes integer bit scale factor for linear quantization."""
    abs_value = input_tensor.abs().view(-1)
    sorted_value = abs_value.sort(dim=0, descending=True)[0]
    split_idx = int(overflow_rate * len(sorted_value))
    v = sorted_value[split_idx].item()
    sf = math.ceil(math.log2(v + 1e-12))
    return sf


def linear_quantize(input_tensor, sf, bits=8):
    """Performs dynamic fixed-point quantization matching main.py."""
    assert bits >= 1, bits
    if bits == 1:
        return torch.sign(input_tensor) - 1
    delta = math.pow(2.0, -sf)
    bound = math.pow(2.0, bits - 1)
    min_val = -bound
    max_val = bound - 1
    rounded = torch.floor(input_tensor / delta + 0.5)
    clipped_value = torch.clamp(rounded, min_val, max_val)
    return clipped_value, delta


def format_size(bytes_val):
    """Formats bytes value into human readable Bytes, KB, and MB string."""
    kb_val = bytes_val / 1024.0
    mb_val = bytes_val / (1024.0 * 1024.0)
    if mb_val >= 1.0:
        return f"{mb_val:.4f} MB ({bytes_val:,.0f} Bytes)"
    elif kb_val >= 1.0:
        return f"{kb_val:.2f} KB ({bytes_val:,.0f} Bytes)"
    else:
        return f"{bytes_val:,.0f} Bytes"


def format_pct(pct_val):
    """Formats percentage change with appropriate sign."""
    prefix = "+" if pct_val > 0 else ""
    return f"{prefix}{pct_val:.2f}%"


def compress_layer_huffman(quant_weight_np, num_bits=8):
    """Calculates compressed bit size using Huffman coding."""
    tree = build_huffman_tree(quant_weight_np)
    codes = build_huffman_codes(tree)
    unique, counts = np.unique(quant_weight_np, return_counts=True)
    payload_bits = sum(cnt * len(codes[val]) for val, cnt in zip(unique, counts))
    tree_overhead_bits = calculate_tree_size(tree, size_per_symbol=num_bits, size_per_freq=32)
    metadata_bits = 32  # 32-bit scale factor (delta)
    total_bits = payload_bits + tree_overhead_bits + metadata_bits
    return {
        "payload_bits": payload_bits,
        "overhead_bits": tree_overhead_bits + metadata_bits,
        "total_bits": total_bits
    }


def compress_layer_fpc(quant_weight_np):
    """Calculates compressed bit size using standard FPC (3-bit tags)."""
    key, compressed_payload, padding_needed = preprocess_layer_fpc(quant_weight_np)
    payload_bits = len(compressed_payload)
    key_bits = key.shape[0] * 3
    padding_bits = padding_needed * 8
    metadata_bits = 32  # 32-bit scale factor
    total_bits = payload_bits + key_bits + padding_bits + metadata_bits
    return {
        "payload_bits": payload_bits,
        "overhead_bits": key_bits + padding_bits + metadata_bits,
        "total_bits": total_bits
    }


def compress_layer_rfpc(quant_weight_np):
    """Calculates compressed bit size using Reduced FPC (2-bit tags)."""
    weight_in32, padding_needed = weight_8_to_32(quant_weight_np)
    unpacked_word = np.unpackbits(weight_in32.byteswap(inplace=True).view(np.uint8)).reshape(-1, 32)
    key, compressed_payload = fpc_compress_vectorized_reduced(unpacked_word)
    payload_bits = len(compressed_payload)
    key_bits = key.shape[0] * 2
    padding_bits = padding_needed * 8
    metadata_bits = 32  # 32-bit scale factor
    total_bits = payload_bits + key_bits + padding_bits + metadata_bits
    return {
        "payload_bits": payload_bits,
        "overhead_bits": key_bits + padding_bits + metadata_bits,
        "total_bits": total_bits
    }


def resolve_model_name(name_query):
    """Resolves model string or alias to standard key in MODEL_MAP."""
    if not name_query:
        return "resnet18"
    query = name_query.strip().lower()
    query_norm = query.replace("-", "").replace("_", "")
    
    for key, spec in MODEL_MAP.items():
        key_norm = key.lower().replace("-", "").replace("_", "")
        aliases_norm = [a.lower().replace("-", "").replace("_", "") for a in spec["aliases"]]
        if query_norm == key_norm or query_norm in aliases_norm:
            return key
    return name_query


def load_neural_network(model_name="resnet18", checkpoint_path=None, device="cpu"):
    """Loads neural network instance by name, with checkpoint if present."""
    resolved_key = resolve_model_name(model_name)
    if resolved_key not in MODEL_MAP:
        raise ValueError(
            f"Unsupported model '{model_name}'. Available options: {list(MODEL_MAP.keys())}"
        )
    
    spec = MODEL_MAP[resolved_key]
    net = spec["constructor"]()
    
    # Determine checkpoint path
    ckpt_file = checkpoint_path if checkpoint_path else spec["checkpoint"]
    if os.path.exists(ckpt_file):
        try:
            net.load_state_dict(torch.load(ckpt_file, map_location=device))
            print(f"[INFO] Loaded checkpoint weights from: {ckpt_file}")
        except Exception as e:
            print(f"[WARNING] Could not load checkpoint {ckpt_file}: {e}. Using raw model weights.")
    else:
        print(f"[INFO] Checkpoint file '{ckpt_file}' not found. Using initialized model weights.")
        
    return net.to(device), resolved_key


def evaluate_compression_stats(
    model_or_name="resnet18",
    method="all",
    num_bits=8,
    per_layer=False,
    print_report=True,
    checkpoint_path=None
):
    """
    Main evaluation function for quantization and compression.
    
    Args:
        model_or_name: PyTorch nn.Module instance OR string model name (e.g. 'resnet18')
        method: 'huffman', 'fpc', 'rfpc', or 'all'
        num_bits: Number of quantization bits (default: 8)
        per_layer: Bool, whether to display per-layer table
        print_report: Bool, whether to print formatted summary report
        checkpoint_path: Optional custom path to model weights .pt file
        
    Returns:
        dict containing comprehensive compression metrics and breakdown
    """
    device = "cpu"
    if isinstance(model_or_name, str):
        net, resolved_name = load_neural_network(model_or_name, checkpoint_path, device)
    elif isinstance(model_or_name, nn.Module):
        net = model_or_name.to(device)
        resolved_name = model_or_name.__class__.__name__
    else:
        raise TypeError("model_or_name must be a PyTorch nn.Module or model name string.")

    valid_methods = ["huffman", "fpc", "rfpc", "arithmetic", "all"]
    method = method.lower().strip()
    if method not in valid_methods:
        raise ValueError(f"Invalid compression method '{method}'. Choose from: {valid_methods}")

    dtype = np.int8 if num_bits == 8 else np.int16

    total_params = 0
    total_fp32_bits = 0
    total_quant_bits = 0

    method_totals = {
        "huffman": {"payload_bits": 0, "overhead_bits": 0, "total_bits": 0},
        "fpc": {"payload_bits": 0, "overhead_bits": 0, "total_bits": 0},
        "rfpc": {"payload_bits": 0, "overhead_bits": 0, "total_bits": 0},
        "arithmetic": {"payload_bits": 0, "overhead_bits": 0, "total_bits": 0}
    }

    methods_to_run = ["huffman", "fpc", "rfpc", "arithmetic"] if method == "all" else [method]
    layer_results = []

    for name, weight in net.named_parameters():
        if ("weight" in name) and ("bn" not in name):
            num_el = weight.numel()
            fp32_b = num_el * 32
            quant_b = num_el * num_bits
            
            total_params += num_el
            total_fp32_bits += fp32_b
            total_quant_bits += quant_b

            # Dynamic fixed-point quantization matching main.py
            sf = num_bits - 1.0 - compute_integral_part(weight, overflow_rate=0.0)
            quantized_weight, delta = linear_quantize(weight, sf, bits=num_bits)
            quantized_weight_np = quantized_weight.view(-1).detach().cpu().numpy().astype(dtype)

            layer_info = {
                "name": name,
                "shape": tuple(weight.shape),
                "num_elements": num_el,
                "fp32_bits": fp32_b,
                "quant_bits": quant_b,
                "methods": {}
            }

            for m in methods_to_run:
                if m == "huffman":
                    res = compress_layer_huffman(quantized_weight_np, num_bits=num_bits)
                elif m == "fpc":
                    res = compress_layer_fpc(quantized_weight_np)
                elif m == "rfpc":
                    res = compress_layer_rfpc(quantized_weight_np)
                elif m == "arithmetic":
                    res = compress_layer_arithmetic(quantized_weight_np, num_bits=num_bits)
                
                layer_info["methods"][m] = res
                method_totals[m]["payload_bits"] += res["payload_bits"]
                method_totals[m]["overhead_bits"] += res["overhead_bits"]
                method_totals[m]["total_bits"] += res["total_bits"]

            layer_results.append(layer_info)

    # Base sizes in Bytes
    fp32_bytes = total_fp32_bits / 8.0
    quant_bytes = total_quant_bits / 8.0

    # Percent reduction for quantization vs original FP32
    quant_diff_orig_pct = ((quant_bytes - fp32_bytes) / fp32_bytes) * 100.0 if fp32_bytes > 0 else 0.0

    # Process metrics per method
    methods_summary = {}
    for m in methods_to_run:
        comp_bits = method_totals[m]["total_bits"]
        comp_bytes = comp_bits / 8.0
        
        diff_orig_pct = ((comp_bytes - fp32_bytes) / fp32_bytes) * 100.0 if fp32_bytes > 0 else 0.0
        diff_quant_pct = ((comp_bytes - quant_bytes) / quant_bytes) * 100.0 if quant_bytes > 0 else 0.0
        
        ratio_vs_fp32 = (total_fp32_bits / comp_bits) if comp_bits > 0 else 0.0
        ratio_vs_quant = (total_quant_bits / comp_bits) if comp_bits > 0 else 0.0
        bpp = (comp_bits / total_params) if total_params > 0 else 0.0

        methods_summary[m] = {
            "compressed_bits": comp_bits,
            "compressed_bytes": comp_bytes,
            "payload_bytes": method_totals[m]["payload_bits"] / 8.0,
            "overhead_bytes": method_totals[m]["overhead_bits"] / 8.0,
            "diff_vs_original_pct": diff_orig_pct,
            "diff_vs_quantized_pct": diff_quant_pct,
            "ratio_vs_fp32": ratio_vs_fp32,
            "ratio_vs_quantized": ratio_vs_quant,
            "bits_per_param": bpp
        }

    report_dict = {
        "model_name": resolved_name,
        "quantization_bits": num_bits,
        "total_parameters": total_params,
        "fp32_bits": total_fp32_bits,
        "fp32_bytes": fp32_bytes,
        "quantized_bits": total_quant_bits,
        "quantized_bytes": quant_bytes,
        "quantized_diff_vs_original_pct": quant_diff_orig_pct,
        "methods": methods_summary,
        "layer_results": layer_results
    }

    if print_report:
        _print_summary_report(report_dict, per_layer)

    return report_dict


def _print_summary_report(report_dict, per_layer=False):
    """Prints cleanly formatted report tables."""
    model_name = report_dict["model_name"]
    num_bits = report_dict["quantization_bits"]
    total_params = report_dict["total_parameters"]
    fp32_bytes = report_dict["fp32_bytes"]
    quant_bytes = report_dict["quantized_bytes"]
    quant_pct = report_dict["quantized_diff_vs_original_pct"]
    methods = report_dict["methods"]

    print("\n" + "=" * 78)
    print(f"       NEURAL NETWORK COMPRESSION REPORT : {model_name.upper()}")
    print("=" * 78)
    print(f"Total Compressible Parameters : {total_params:,}")
    print(f"Baseline FP32 Model Size     : {format_size(fp32_bytes)}")
    print(f"Quantized ({num_bits}-bit) Model Size  : {format_size(quant_bytes)} [{format_pct(quant_pct)} vs FP32]")
    print("-" * 78)

    if per_layer and report_dict.get("layer_results"):
        print("\n--- PER-LAYER COMPRESSION BREAKDOWN ---")
        header = f"{'Layer Name':<35} | {'Params':<9} | {'FP32 (KB)':<9} | {'INT'+str(num_bits)+' (KB)':<9}"
        for m in methods.keys():
            header += f" | {m.upper()+' (KB)':<15}"
        print(header)
        print("-" * len(header))
        for layer in report_dict["layer_results"]:
            l_name = layer["name"] if len(layer["name"]) <= 35 else "..." + layer["name"][-32:]
            l_params = f"{layer['num_elements']:,}"
            l_fp32_kb = layer['fp32_bits'] / 8.0 / 1024.0
            l_quant_kb = layer['quant_bits'] / 8.0 / 1024.0
            line = f"{l_name:<35} | {l_params:<9} | {l_fp32_kb:<9.2f} | {l_quant_kb:<9.2f}"
            for m in methods.keys():
                m_kb = layer["methods"][m]["total_bits"] / 8.0 / 1024.0
                line += f" | {m_kb:<15.2f}"
            print(line)
        print("-" * len(header) + "\n")

    print(f"{'Method':<14} | {'Compressed Size':<28} | {'vs Original':<12} | {'vs Quantized':<13} | {'Ratio(FP32)':<11}")
    print("-" * 78)

    for m_name, m_stats in methods.items():
        c_size_str = format_size(m_stats["compressed_bytes"])
        diff_orig_str = format_pct(m_stats["diff_vs_original_pct"])
        diff_quant_str = format_pct(m_stats["diff_vs_quantized_pct"])
        ratio_str = f"{m_stats['ratio_vs_fp32']:.2f}x"
        print(f"{m_name.upper():<14} | {c_size_str:<28} | {diff_orig_str:<12} | {diff_quant_str:<13} | {ratio_str:<11}")

    print("=" * 78)
    print(" SUMMARY METRICS EXPLANATION:")
    print("  - Size vs Original  : Percent change in file size compared to baseline FP32.")
    print("  - Size vs Quantized : Additional percent size reduction achieved beyond N-bit quantization.")
    print("  - Ratio (FP32)      : Total compression ratio compared to FP32 model (FP32_Size / Comp_Size).")
    print("=" * 78 + "\n")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Check compression savings (Quantization + Huffman / FPC / RFPC) on neural networks."
    )
    parser.add_argument(
        "--model",
        "-m",
        default=None,
        type=str,
        help=f"Model choice: {list(MODEL_MAP.keys())} or custom alias"
    )
    parser.add_argument(
        "--compression",
        "-c",
        default=None,
        type=str,
        choices=["huffman", "fpc", "rfpc", "arithmetic", "all"],
        help="Compression method to apply (huffman, fpc, rfpc, arithmetic, or all)"
    )
    parser.add_argument(
        "--num_bits",
        "-b",
        default=8,
        type=int,
        help="Number of quantization bits (default: 8)"
    )
    parser.add_argument(
        "--checkpoint",
        default=None,
        type=str,
        help="Path to custom model state dict (.pt file)"
    )
    parser.add_argument(
        "--per_layer",
        action="store_true",
        help="Display detailed layer-by-layer compression statistics table"
    )
    return parser.parse_args()


def interactive_prompt():
    """Interactive command-line wizard if no flags are passed."""
    print("\n" + "=" * 60)
    print("    NEURAL NETWORK COMPRESSION CHECKER - INTERACTIVE MODE")
    print("=" * 60)
    print("Available Neural Networks:")
    models_list = list(MODEL_MAP.keys())
    for idx, m_name in enumerate(models_list, 1):
        print(f"  [{idx}] {m_name}")
    
    m_choice = input(f"Select Model [1-{len(models_list)}] (default: 1 - resnet18): ").strip()
    if m_choice.isdigit() and 1 <= int(m_choice) <= len(models_list):
        model_selected = models_list[int(m_choice) - 1]
    elif m_choice in MODEL_MAP:
        model_selected = m_choice
    else:
        model_selected = "resnet18"

    print("\nAvailable Compression Methods:")
    methods_list = ["all", "huffman", "fpc", "rfpc", "arithmetic"]
    for idx, c_name in enumerate(methods_list, 1):
        print(f"  [{idx}] {c_name}")
    
    c_choice = input(f"Select Compression Method [1-{len(methods_list)}] (default: 1 - all): ").strip()
    if c_choice.isdigit() and 1 <= int(c_choice) <= len(methods_list):
        comp_selected = methods_list[int(c_choice) - 1]
    elif c_choice in methods_list:
        comp_selected = c_choice
    else:
        comp_selected = "all"

    b_choice = input("Enter quantization bits (default: 8): ").strip()
    num_bits_selected = int(b_choice) if b_choice.isdigit() else 8

    return model_selected, comp_selected, num_bits_selected

def show_three_model_graphs(num_bits=8, checkpoint_path=None):
    """Runs compression evaluation for resnet18, googlenet, and inception and plots results."""
    models = ["resnet18", "googlenet", "inception"]
    reports = []

    for model in models:
        report = evaluate_compression_stats(
            model_or_name=model,
            method="all",
            num_bits=num_bits,
            per_layer=False,
            print_report=False,
            checkpoint_path=checkpoint_path
        )
        reports.append(report)

    # Graph 1: compressed size for each model
    fig, axes = plt.subplots(1, len(reports), figsize=(20, 6))

    for ax, report in zip(axes, reports):
        method_names = list(report["methods"].keys())

        labels = ["FP32", f"INT{num_bits}"] + [m.upper() for m in method_names]

        sizes_mb = [
            report["fp32_bytes"] / (1024 * 1024),
            report["quantized_bytes"] / (1024 * 1024)
        ]
        sizes_mb += [
            report["methods"][m]["compressed_bytes"] / (1024 * 1024)
            for m in method_names
        ]

        bars = ax.bar(labels, sizes_mb)
        ax.set_title(report["model_name"])
        ax.set_ylabel("Size MB")
        ax.grid(axis="y", alpha=0.3)

        # Prevent x tick label overlap
        plt.setp(ax.get_xticklabels(), rotation=45, ha="right", fontsize=9)

        for bar in bars:
            height = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                height,
                f"{height:.2f}",
                ha="center",
                va="bottom",
                fontsize=8
            )

    # rect = [left, bottom, right, top]; left > 0 keeps the leftmost ylabel on screen
    fig.tight_layout(rect=[0.02, 0.05, 1.0, 1.0], w_pad=4.0, h_pad=2.0)

    # Graph 2: compression ratio vs FP32
    fig2, ax2 = plt.subplots(figsize=(9, 5))

    method_names = list(reports[0]["methods"].keys())
    x = np.arange(len(models))
    width = 0.8 / len(method_names)

    for i, method in enumerate(method_names):
        ratios = [report["methods"][method]["ratio_vs_fp32"] for report in reports]
        ax2.bar(x + i * width, ratios, width, label=method.upper())

    ax2.set_xticks(x + width * (len(method_names) - 1) / 2)
    ax2.set_xticklabels(models, fontsize=9)
    ax2.set_ylabel("Compression ratio vs FP32")
    ax2.set_title("Compression Ratio Comparison (vs FP32)")
    ax2.legend()
    ax2.grid(axis="y", alpha=0.3)

    fig2.tight_layout()

    # Graph 3: compression ratio vs quantized INT8
    fig3, ax3 = plt.subplots(figsize=(9, 5))

    for i, method in enumerate(method_names):
        ratios = [report["methods"][method]["ratio_vs_quantized"] for report in reports]
        ax3.bar(x + i * width, ratios, width, label=method.upper())

    ax3.set_xticks(x + width * (len(method_names) - 1) / 2)
    ax3.set_xticklabels(models, fontsize=9)
    ax3.set_ylabel(f"Compression ratio vs INT{num_bits}")
    ax3.set_title(f"Compression Ratio Comparison (vs Quantized INT{num_bits})")
    ax3.legend()
    ax3.grid(axis="y", alpha=0.3)

    fig3.tight_layout()

    plt.show(block=True)

if __name__ == "__main__":
    args = parse_args()

    # When launched from the VSCode Run button with no arguments,
    # automatically evaluate and plot resnet18, googlenet, and inception.
    if args.model is None and args.compression is None:
        show_three_model_graphs(
            num_bits=args.num_bits,
            checkpoint_path=args.checkpoint
        )
    else:
        model_name = args.model if args.model else "resnet18"
        compression_method = args.compression if args.compression else "all"

        evaluate_compression_stats(
            model_or_name=model_name,
            method=compression_method,
            num_bits=args.num_bits,
            per_layer=args.per_layer,
            print_report=True,
            checkpoint_path=args.checkpoint
        )
