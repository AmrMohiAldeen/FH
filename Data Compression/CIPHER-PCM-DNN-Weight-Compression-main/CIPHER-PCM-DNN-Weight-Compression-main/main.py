"""
main.py
=======
Main Execution Script for Neural Network Weight Quantization, Compression Footprint Analysis,
and Stochastic Bit-Error Fault Injection Evaluation.

IEEE Research Publication Framework.
"""

import os
import sys
import math
import copy
import logging
import argparse
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
import matplotlib.pyplot as plt
from tqdm import tqdm

from cifar10_models import (
    resnet18, googlenet, Inception3, vgg16_bn,
    densenet121, mobilenet_v2, convnextv2_nano, cct_7_3x1, mobilenet_v4
)
from compression_methods import (
    preprocess_layer_fpc,
    simulate_fpc_error,
    simulate_uncompressed_error,
    compress_layer_fpc,
    compress_layer_rfpc,
    compress_layer_huffman,
    compress_layer_arithmetic
)
from utils import progress_bar

STATE_NAMES = {
    0: "MLCOnly",
    1: "MLC_SLC",
    2: "SMARTSLC"
}

MODEL_CONSTRUCTORS = {
    "resnet18": (resnet18, "./checkpoint/resnet18.pt"),
    "googlenet": (googlenet, "./checkpoint/googlenet.pt"),
    "LeNet": (googlenet, "./checkpoint/googlenet.pt"),
    "Inception": (Inception3, "./checkpoint/inception_v3.pt"),
    "vgg16": (vgg16_bn, "./checkpoint/vgg16_bn.pt"),
    "densenet121": (densenet121, "./checkpoint/densenet121.pt"),
    "mobilenet_v2": (mobilenet_v2, "./checkpoint/mobilenet_v2.pt"),
    "convnext_v2": (convnextv2_nano, "./checkpoint/convnextv2_nano.pt"),
    "cct": (cct_7_3x1, "./checkpoint/cct_7_3x1.pt"),
    "mobilenet_v4": (mobilenet_v4, "./checkpoint/mobilenet_v4.pt"),
}


def linear_quantize(input_tensor, sf, bits=8):
    """
    Performs dynamic fixed-point quantization matching standard dynamic scale calculation.
    """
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


def compute_integral_part(input_tensor, overflow_rate=0.0):
    """
    Computes integer scale factor for dynamic quantization.
    """
    abs_value = input_tensor.abs().view(-1)
    sorted_value = abs_value.sort(dim=0, descending=True)[0]
    split_idx = int(overflow_rate * len(sorted_value))
    v = sorted_value[split_idx].item()
    sf = math.ceil(math.log2(v + 1e-12))
    return sf


def format_size(bytes_val):
    """Formats byte counts into Bytes, KB, or MB string."""
    kb_val = bytes_val / 1024.0
    mb_val = bytes_val / (1024.0 * 1024.0)
    if mb_val >= 1.0:
        return f"{mb_val:.4f} MB ({bytes_val:,.0f} Bytes)"
    elif kb_val >= 1.0:
        return f"{kb_val:.2f} KB ({bytes_val:,.0f} Bytes)"
    else:
        return f"{bytes_val:,.0f} Bytes"


def format_pct(pct_val):
    """Formats percentage change with sign."""
    prefix = "+" if pct_val > 0 else ""
    return f"{prefix}{pct_val:.2f}%"


def test_model(net, criterion, testloader, device, verbose=False, desc="Inference"):
    """
    Evaluates classification accuracy of model on CIFAR-10 test set.
    Uses a robust progress indicator for inference completion tracking.
    """
    net.eval()
    test_loss = 0.0
    correct = 0
    total = 0
    num_batches = len(testloader)

    # Try tqdm first; fall back to utils.progress_bar if disabled or failing
    use_tqdm = verbose
    pbar = None
    if use_tqdm:
        try:
            pbar = tqdm(total=num_batches, desc=desc, mininterval=1.0, dynamic_ncols=True, leave=False)
        except Exception:
            pbar = None

    with torch.no_grad():
        for batch_idx, (inputs, targets) in enumerate(testloader):
            inputs, targets = inputs.to(device), targets.to(device)

            outputs = net(inputs)
            loss = criterion(outputs, targets)

            test_loss += loss.item()
            _, predicted = outputs.max(1)
            total += targets.size(0)
            correct += predicted.eq(targets).sum().item()

            if pbar is not None:
                pbar.update(1)
                current_acc = 100.0 * correct / total if total > 0 else 0.0
                pbar.set_postfix(
                    loss=f"{test_loss / (batch_idx + 1):.3f}",
                    acc=f"{current_acc:.2f}%"
                )
                # Force flush to ensure visibility in buffered environments
                if hasattr(pbar.fp, 'flush'):
                    try:
                        pbar.fp.flush()
                    except Exception:
                        pass
            elif verbose:
                # Fallback to original progress_bar utility
                current_acc = 100.0 * correct / total if total > 0 else 0.0
                progress_bar(
                    batch_idx,
                    num_batches,
                    "Loss: %.3f | Acc: %.3f%% (%d/%d)"
                    % (
                        test_loss / (batch_idx + 1),
                        current_acc,
                        correct,
                        total,
                    ),
                )

    if pbar is not None:
        pbar.close()

    return 100.0 * correct / total if total > 0 else 0.0


def print_compression_report(net, num_bits=8, per_layer=False):
    """
    Computes exact hardware memory bit counts for FP32, Quantized INT8, FPC, RFPC, Huffman, and Arithmetic Coding.
    """
    dtype = np.int8 if num_bits == 8 else np.int16
    total_params = 0
    total_fp32_bits = 0
    total_quant_bits = 0

    fpc_total_bits = 0
    rfpc_total_bits = 0
    huffman_total_bits = 0
    arithmetic_total_bits = 0

    layer_rows = []

    for name, weight in net.named_parameters():
        if ("weight" in name) and ("bn" not in name):
            num_el = weight.numel()
            fp32_b = num_el * 32
            quant_b = num_el * num_bits

            total_params += num_el
            total_fp32_bits += fp32_b
            total_quant_bits += quant_b

            sf = num_bits - 1.0 - compute_integral_part(weight, overflow_rate=0.0)
            quantized_weight, delta = linear_quantize(weight, sf, bits=num_bits)
            quantized_weight_np = quantized_weight.view(-1).detach().cpu().numpy().astype(dtype)

            fpc_res = compress_layer_fpc(quantized_weight_np)
            rfpc_res = compress_layer_rfpc(quantized_weight_np)
            huff_res = compress_layer_huffman(quantized_weight_np, num_bits=num_bits)
            arith_res = compress_layer_arithmetic(quantized_weight_np, num_bits=num_bits)

            fpc_total_bits += fpc_res["total_bits"]
            rfpc_total_bits += rfpc_res["total_bits"]
            huffman_total_bits += huff_res["total_bits"]
            arithmetic_total_bits += arith_res["total_bits"]

            layer_rows.append({
                "name": name,
                "params": num_el,
                "fp32_kb": fp32_b / 8.0 / 1024.0,
                "quant_kb": quant_b / 8.0 / 1024.0,
                "fpc_kb": fpc_res["total_bits"] / 8.0 / 1024.0,
                "rfpc_kb": rfpc_res["total_bits"] / 8.0 / 1024.0,
                "huff_kb": huff_res["total_bits"] / 8.0 / 1024.0,
                "arith_kb": arith_res["total_bits"] / 8.0 / 1024.0,
            })

    fp32_bytes = total_fp32_bits / 8.0
    quant_bytes = total_quant_bits / 8.0

    methods_summary = {
        "FPC (3-bit)": fpc_total_bits / 8.0,
        "RFPC (2-bit)": rfpc_total_bits / 8.0,
        "Huffman": huffman_total_bits / 8.0,
        "Arithmetic": arithmetic_total_bits / 8.0,
    }

    print("\n" + "=" * 78)
    print("               MODEL COMPRESSION FOOTPRINT REPORT               ")
    print("=" * 78)
    print(f"Total Compressible Parameters : {total_params:,}")
    print(f"Baseline FP32 Model Size     : {format_size(fp32_bytes)}")
    quant_pct = ((quant_bytes - fp32_bytes) / fp32_bytes) * 100.0 if fp32_bytes > 0 else 0
    print(f"Quantized ({num_bits}-bit) Model Size  : {format_size(quant_bytes)} [{format_pct(quant_pct)} vs FP32]")
    print("-" * 78)

    if per_layer:
        print("\n--- PER-LAYER COMPRESSION BREAKDOWN ---")
        header = f"{'Layer Name':<35} | {'Params':<9} | {'FP32 (KB)':<9} | {'INT'+str(num_bits)+' (KB)':<9} | {'FPC (KB)':<9} | {'RFPC (KB)':<9} | {'HUFF (KB)':<9} | {'ARITH (KB)':<10}"
        print(header)
        print("-" * len(header))
        for row in layer_rows:
            l_name = row["name"] if len(row["name"]) <= 35 else "..." + row["name"][-32:]
            line = f"{l_name:<35} | {row['params']:<9,} | {row['fp32_kb']:<9.2f} | {row['quant_kb']:<9.2f} | {row['fpc_kb']:<9.2f} | {row['rfpc_kb']:<9.2f} | {row['huff_kb']:<9.2f} | {row['arith_kb']:<10.2f}"
            print(line)
        print("-" * len(header) + "\n")

    print(f"{'Method':<14} | {'Compressed Size':<28} | {'vs Original':<12} | {'vs Quantized':<13} | {'Ratio(FP32)':<11}")
    print("-" * 78)

    for m_name, comp_bytes in methods_summary.items():
        comp_bits = comp_bytes * 8.0
        diff_orig_pct = ((comp_bytes - fp32_bytes) / fp32_bytes) * 100.0 if fp32_bytes > 0 else 0
        diff_quant_pct = ((comp_bytes - quant_bytes) / quant_bytes) * 100.0 if quant_bytes > 0 else 0
        ratio_fp32 = (total_fp32_bits / comp_bits) if comp_bits > 0 else 0

        c_size_str = format_size(comp_bytes)
        diff_orig_str = format_pct(diff_orig_pct)
        diff_quant_str = format_pct(diff_quant_pct)
        ratio_str = f"{ratio_fp32:.2f}x"
        print(f"{m_name:<14} | {c_size_str:<28} | {diff_orig_str:<12} | {diff_quant_str:<13} | {ratio_str:<11}")

    print("=" * 78 + "\n")


def parse_args():
    parser = argparse.ArgumentParser(description="PyTorch CIFAR10 Quantization, Compression & Reliability Framework")
    parser.add_argument("--model", default="resnet18", type=str, choices=list(MODEL_CONSTRUCTORS.keys()), help="Model architecture")
    parser.add_argument("--num_bits", default=8, type=int, help="Number of quantization bits (default: 8)")
    parser.add_argument("--gpu", default="0", type=str, help="GPU id to use")
    parser.add_argument("--save_states", default="0,1,2", type=str, help="Comma-separated states to run (0: MLC Only, 1: MLC+SLC, 2: SMART SLC)")
    parser.add_argument("--use_compression", type=str, choices=["true", "false", "1", "0"], default="true", help="Enable or disable FPC compression (default: true)")
    parser.add_argument("--no_compression", action="store_true", help="Shortcut to disable FPC compression and run uncompressed fault injection.")
    parser.add_argument("--per_layer", action="store_true", help="Print per-layer detailed compression breakdown table")
    parser.add_argument("--lr", default=0.1, type=float, help="Learning rate")
    parser.add_argument("--no_fault_injection", action="store_true", 
                        help="Skip Phase 2 entirely. Only run clean quantized inference baseline.")
    return parser.parse_args()


def main():
    args = parse_args()

    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ["CUDA_VISIBLE_DEVICES"] = f"{args.gpu}"

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[INFO] Running on compute device: {device}")

    os.makedirs("Results", exist_ok=True)
    os.makedirs("checkpoint", exist_ok=True)

    use_compression = (args.use_compression.lower() in ["true", "1"]) and (not args.no_compression)
    print(f"[INFO] Compression Mode: {'ENABLED (FPC)' if use_compression else 'DISABLED (Uncompressed Quantized Weights)'}")

    print("==> Preparing CIFAR-10 data...")
    transform_test = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
    ])
    testset = torchvision.datasets.CIFAR10(
        root="./Datasets/cifar10/", train=False, download=True, transform=transform_test
    )
    testloader = torch.utils.data.DataLoader(testset, batch_size=100, shuffle=False, num_workers=2)

    print(f"==> Building model: {args.model}")
    if args.model not in MODEL_CONSTRUCTORS:
        raise ValueError(f"Unsupported model architecture: {args.model}")

    constructor, default_ckpt = MODEL_CONSTRUCTORS[args.model]
    net = constructor()

    if os.path.exists(default_ckpt):
        net.load_state_dict(torch.load(default_ckpt, map_location=device))
        print(f"[INFO] Loaded model weights from checkpoint: {default_ckpt}")
    else:
        print(f"[WARNING] Checkpoint {default_ckpt} not found. Running with initialized weights.")

    net = net.to(device)
    criterion = nn.CrossEntropyLoss()

    orig_state_dict = copy.deepcopy(net.state_dict())
    save_states = [int(s.strip()) for s in args.save_states.split(",") if s.strip().isdigit()]

    dtype = np.int8 if args.num_bits == 8 else np.int16

    # Load bit error rate levels
    csvloader = pd.read_csv("./injected_error_levels/error_level2_1year.csv", header=None, delimiter="\t")
    error_lvl2 = csvloader.values.reshape(-1)
    csvloader = pd.read_csv("./injected_error_levels/error_level3_1year.csv", header=None, delimiter="\t")
    error_lvl3 = csvloader.values.reshape(-1)

    # Initialize CSV output files
    csv_paths = {}
    mode_suffix = "_FPC" if use_compression else "_Uncompressed"
    for state in save_states:
        memory_mode = STATE_NAMES.get(state, f"State{state}")
        file_path = f"Results/{args.model}_{memory_mode}{mode_suffix}.csv"
        csv_paths[state] = file_path
        with open(file_path, "w") as f:
            f.write("Error_Level,Accuracy\n")
            f.flush()

    # ==============================================================================
    # PHASE 1: DETERMINISTIC QUANTIZATION & COMPRESSION FOOTPRINT ANALYSIS
    # ==============================================================================
    if use_compression:
        print("\n==> [Phase 1] Dynamic fixed-point quantization & FPC preprocessing...")
    else:
        print("\n==> [Phase 1] Dynamic fixed-point quantization (Uncompressed Mode)...")

    layer_caches = {}

    for name, weight in tqdm(net.named_parameters(), desc="Preprocessing Layers"):
        if ("weight" in name) and ("bn" not in name):
            sf = args.num_bits - 1.0 - compute_integral_part(weight, overflow_rate=0.0)
            quantized_weight, delta = linear_quantize(weight, sf, bits=args.num_bits)
            shape = weight.shape
            quantized_weight_np = quantized_weight.view(-1).detach().cpu().numpy().astype(dtype)

            if use_compression:
                key, compressed_payload, padding_needed = preprocess_layer_fpc(quantized_weight_np)
                layer_caches[name] = {
                    'key': key,
                    'compressed_payload': compressed_payload,
                    'padding_needed': padding_needed,
                    'delta': delta,
                    'shape': shape
                }
            else:
                layer_caches[name] = {
                    'quantized_np': quantized_weight_np,
                    'delta': delta,
                    'shape': shape
                }

    if use_compression:
        print(f"==> [Phase 1 Complete] Precomputed FPC payload caches for {len(layer_caches)} layers.")
        print_compression_report(net, num_bits=args.num_bits, per_layer=args.per_layer)
    else:
        print(f"==> [Phase 1 Complete] Prepared uncompressed INT{args.num_bits} quantized weights for {len(layer_caches)} layers.")



    # ==============================================================================
    # OPTIONAL: CLEAN BASELINE EVALUATION (Zero Bit Errors)
    # ==============================================================================
    if args.no_fault_injection:
        print("\n==> [Baseline] Running clean quantized inference (NO fault injection)...")
        
        # Reconstruct all weights from cache with zero errors
        net.load_state_dict(orig_state_dict)
        with torch.no_grad():
            for name, weight in net.named_parameters():
                if name in layer_caches:
                    cache = layer_caches[name]
                    
                    if use_compression:
                        # Decompress without any error injection
                        # Pass 0.0 for both error levels to guarantee no flips
                        reconstructed_np = simulate_fpc_error(
                            cache['key'],
                            cache['compressed_payload'],
                            cache['padding_needed'],
                            0.0,  # zero BER for MLC
                            0.0,  # zero BER for SLC/TLC
                            0     # state doesn't matter at zero BER
                        )
                    else:
                        # Use the raw quantized integers directly
                        reconstructed_np = cache['quantized_np'].copy()

                    quantized_weight_torch = torch.from_numpy(
                        reconstructed_np.astype(np.float32)
                    ).reshape(cache['shape']).to(device)

                    dequantized_weight = quantized_weight_torch * cache['delta']
                    weight.copy_(dequantized_weight.to(weight.dtype))

        clean_acc = test_model(net, criterion, testloader, device, verbose=True, desc="Clean Baseline")
        
        print(f"\n{'='*60}")
        print(f"  CLEAN INT{args.num_bits} BASELINE ACCURACY: {clean_acc:.2f}%")
        print(f"  (No bit errors injected)")
        print(f"{'='*60}\n")
        
        # Save baseline result
        baseline_path = f"Results/{args.model}_baseline_clean{mode_suffix}.csv"
        with open(baseline_path, "w") as f:
            f.write("Mode,Accuracy\n")
            f.write(f"Clean_INT{args.num_bits},{clean_acc:.4f}\n")
        print(f"[SUCCESS] Saved baseline accuracy to {baseline_path}")
        
        # Exit early since user only wanted the clean baseline
        sys.exit(0)

    # ==============================================================================
    # PHASE 2: STOCHASTIC ERROR SIMULATION & INFERENCE EVALUATION
    # ==============================================================================
    print(f"\n==> [Phase 2] Executing fault injection and inference evaluation (Compression: {'ENABLED' if use_compression else 'DISABLED'})...")
    accuracies_by_state = {state: [] for state in save_states}

    with torch.no_grad():
        for error_idx in range(25):
            print(f"\n[Error Level {error_idx:02d}/24]")
            
            for save_state in save_states:
                net.load_state_dict(orig_state_dict)

                for name, weight in net.named_parameters():
                    if name in layer_caches:
                        cache = layer_caches[name]

                        if use_compression:
                            reconstructed_np = simulate_fpc_error(
                                cache['key'],
                                cache['compressed_payload'],
                                cache['padding_needed'],
                                error_lvl2[error_idx],
                                error_lvl3[error_idx],
                                save_state
                            )
                        else:
                            reconstructed_np = simulate_uncompressed_error(
                                cache['quantized_np'],
                                error_lvl2[error_idx],
                                error_lvl3[error_idx],
                                save_state
                            )

                        quantized_weight_torch = torch.from_numpy(
                            reconstructed_np.astype(float)
                        ).reshape(cache['shape']).to(device)

                        dequantized_weight = quantized_weight_torch * cache['delta']
                        weight.copy_(dequantized_weight)

                state_name = STATE_NAMES.get(save_state, f"State{save_state}")
                desc = f"Infer L{error_idx:02d} [{state_name}]"
                
                # Always enable verbose to guarantee progress feedback
                acc = test_model(net, criterion, testloader, device, verbose=True, desc=desc)
                
                accuracies_by_state[save_state].append(acc)

                with open(csv_paths[save_state], "a") as f:
                    f.write(f"{error_idx},{acc:.4f}\n")
                    f.flush()

    # Generate multi-mode comparison CSV and plot
    if len(save_states) > 1:
        comparison_dict = {'Error_Level': list(range(25))}
        for state in save_states:
            memory_mode = STATE_NAMES.get(state, f"State{state}")
            comparison_dict[memory_mode] = accuracies_by_state[state]

        comparison_df = pd.DataFrame(comparison_dict)
        comparison_savename = f"Results/{args.model}_comparison{mode_suffix}.csv"
        comparison_df.to_csv(comparison_savename, index=False)
        print(f"\n[SUCCESS] Saved comparison CSV to {comparison_savename}")

        plt.figure(figsize=(8, 5))
        flip_chances = np.logspace(1, 25, num=25, base=2)
        styles = {0: ('r-', 'MLC Only'), 1: ('g-', 'MLC + SLC'), 2: ('m-', 'SMART SLC')}
        for state in save_states:
            style, label = styles.get(state, ('b-', f'State {state}'))
            plt.plot(flip_chances, accuracies_by_state[state], style, label=label)

        plt.xscale('log')
        plt.xlabel("Bit Error Rate (BER)")
        plt.ylabel("Accuracy (%)")
        plt.title(f"Accuracy vs BER ({args.model}) [{'FPC' if use_compression else 'Uncompressed'}]")
        plt.grid(which='both', linestyle='--', alpha=0.6)
        plt.legend()
        plot_path = f"Results/{args.model}_comparison_plot{mode_suffix}.png"
        plt.savefig(plot_path)
        plt.close()
        print(f"[SUCCESS] Saved comparison plot to {plot_path}")


if __name__ == "__main__":
    main()