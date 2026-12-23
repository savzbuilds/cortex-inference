#!/usr/bin/env python3
"""Turn a llama.cpp MoE cache routing trace into a hot-expert pin list.

Reads an LLAMA_MOE_CACHE_TRACE file (binary format "MCT1", as written by
src/llama-moe-cache.cpp write_trace_header/write_trace) and emits, for each
layer, the most frequently selected experts, one per line:

    <layer> <expert>  # count=<count>

The warm host cache patch reads the first two integers of each line and
ignores comments. Only the Python standard library is used.
"""

import argparse
import struct
import sys
from collections import Counter


def read_trace(path):
    """Parse an MCT1 trace, returning (n_layer, n_expert_used, n_group, records).

    Each record is (layer, experts_per_token, ids). The per-group header
    fields are skipped (validated for bounds) exactly as in
    third_party/llama.cpp/scripts/moe-cache-tune.py read_trace().
    """
    with open(path, "rb") as f:
        data = f.read()
    if data[:4] != b"MCT1":
        raise ValueError(f"{path}: not a MoE cache trace (bad magic, expected 'MCT1')")
    pos = 4

    def take(fmt):
        nonlocal pos
        size = struct.calcsize("<" + fmt)
        if pos + size > len(data):
            raise ValueError(f"{path}: truncated trace at offset {pos}")
        values = struct.unpack_from("<" + fmt, data, pos)
        pos += size
        return values

    (n_layer, n_expert_used, n_group) = take("3I")
    for _ in range(n_group):
        _device, _n_expert, n_layers = take("3I")
        if n_layers:
            take(f"{n_layers}I")
        take("2d")  # split, split_sum
        take("3Q")  # host_bytes, dev_host_bytes, alignment
        (n_tensors,) = take("I")
        if n_tensors:
            take(f"{n_tensors}Q")  # nb2 of each tensor

    records = []
    while pos < len(data):
        if pos + 12 > len(data):
            raise ValueError(f"{path}: truncated trace record at offset {pos}")
        layer, experts_per_token, n_ids = struct.unpack_from("<3i", data, pos)
        pos += 12
        if n_ids < 0 or pos + 4 * n_ids > len(data):
            raise ValueError(f"{path}: truncated trace record ids at offset {pos}")
        ids = struct.unpack_from(f"<{n_ids}i", data, pos) if n_ids else ()
        pos += 4 * n_ids
        records.append((layer, experts_per_token, ids))
    return n_layer, n_expert_used, n_group, records


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Build a hot-expert pin list (top experts per layer) "
                    "from an MCT1 MoE cache routing trace.")
    parser.add_argument("trace", help="MCT1 routing trace (LLAMA_MOE_CACHE_TRACE)")
    parser.add_argument("--per-layer", type=int, default=16,
                        help="experts to keep per layer (default: 16)")
    parser.add_argument("--out", metavar="PATH", default=None,
                        help="write to PATH instead of stdout")
    args = parser.parse_args(argv)

    if args.per_layer < 0:
        parser.error("--per-layer must be >= 0")

    try:
        n_layer, n_expert_used, n_group, records = read_trace(args.trace)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    except OSError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    # Count each id occurrence, per layer.
    counts = {}
    total_ids = 0
    for layer, _experts_per_token, ids in records:
        total_ids += len(ids)
        layer_counts = counts.setdefault(layer, Counter())
        for expert in ids:
            layer_counts[expert] += 1

    lines = [
        f"# hot-expert pin list from {args.trace} "
        f"(MCT1 trace: n_layer={n_layer}, n_expert_used={n_expert_used}, "
        f"n_group={n_group}, {len(records)} records, {total_ids} selections)",
        f"# top {args.per_layer} experts per layer by selection count "
        f"(each id occurrence counted, ties broken by lower expert id)",
        "# format: <layer> <expert>  # count=<count>",
    ]
    for layer in sorted(counts):
        ranked = sorted(counts[layer].items(), key=lambda item: (-item[1], item[0]))
        for expert, count in ranked[:args.per_layer]:
            lines.append(f"{layer} {expert}  # count={count}")

    text = "\n".join(lines) + "\n"
    if args.out:
        try:
            with open(args.out, "w") as f:
                f.write(text)
        except OSError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 1
    else:
        sys.stdout.write(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
