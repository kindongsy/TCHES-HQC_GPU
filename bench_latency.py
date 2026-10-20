#!/usr/bin/env python3
# bench_latency.py

"""Parse a cell's bench log and print, for every operation, the batch-wall
latency (ms) derived from the reported throughput: lat = N / thr * 1000.

Two throughput layouts appear across the variants and both are handled:
  * matrix (CG / FG / BMMA / BMMAw): a header
      "--- op : throughput (ops/s), rows=<config> cols=N ---"
    followed by an N-header row and one row per launch config.
    'fail' marks a config that cannot run at that N because of resource limits,
    and '--' marks a config that does not apply at that N.
    Both are carried through to the latency table unchanged.
    Output mirrors the same rows (launch configs) and columns (batch N).
  * list (FGmw, one structural config so nothing to sweep but N): a header
      "--- op : N -> throughput (ops/s) ---"
    followed by one "<N>  <thr> ops/s" line per batch. Output is one line per N.
"""
import sys, re

def summarise(op, Ns, rows):
    """Print the single-shot latency and, for every batch size, the best configuration."""
    def val(x):
        try: return float(x)
        except ValueError: return None
    best_per_N, best_cfg = [], []
    for c in range(len(Ns)):
        cands = [(val(r[1][c]), r[0]) for r in rows if c < len(r[1]) and val(r[1][c]) is not None]
        if cands:
            v, lab = min(cands)
            best_per_N.append(f"{v:>10.3f}"); best_cfg.append(lab.strip())
        else:
            best_per_N.append(f"{'--':>10}"); best_cfg.append('-')
    print(f"{'best':<8}" + "".join(best_per_N))
    print("        " + "".join(f"{c:>10}" for c in best_cfg))
    one = None
    if Ns and Ns[0] == 1 and best_per_N[0].strip() != '--':
        one = float(best_per_N[0])
    finite = [(float(v), Ns[k]) for k, v in enumerate(best_per_N) if v.strip() != '--']
    lo, lo_N = min(finite) if finite else (None, None)
    hi, hi_N = max(finite) if finite else (None, None)
    print(f"  >>> {op}: N=1 (single-shot) latency = "
          + (f"{one:.3f} ms" if one is not None else "n/a")
          + (f"  |  minimum batch-wall latency = {lo:.3f} ms @ N={lo_N}" if lo is not None else "")
          + (f"  |  largest batch N={hi_N}: {hi:.3f} ms" if hi is not None else ""))

def summarise_list(op, rows):
    vals = [(float(r[1][0]), r[2]) for r in rows]
    if not vals: return
    one = next((v for v, n in vals if n == 1), None)
    lo, lo_N = min(vals); hi, hi_N = max(vals)
    print(f"  >>> {op}: N=1 (single-shot) latency = "
          + (f"{one:.3f} ms" if one is not None else "n/a")
          + f"  |  minimum batch-wall latency = {lo:.3f} ms @ N={lo_N}"
          + f"  |  largest batch N={hi_N}: {hi:.3f} ms")

lines = open(sys.argv[1], errors='replace').read().splitlines()
i = 0
while i < len(lines):
    m = re.match(r'--- (\S+) : throughput', lines[i])
    if m:
        op = m.group(1)
        Ns = [int(x) for x in lines[i+1].split()] if i+1 < len(lines) else []
        print(f"--- {op} : batch-wall latency (ms), rows=config cols=N ---")
        print("        " + "".join(f"{n:>10}" for n in Ns))
        rows = []
        j = i + 2
        while j < len(lines) and not lines[j].startswith(('  >>>', '---', '===')) and lines[j].strip():
            row = lines[j]
            lm = re.match(r'\s*(blk\s*\d+|wpb\s*\d+|S\d+,\s*TB\d+|\S+)', row)
            label = lm.group(1)
            vals = row[lm.end():].split()
            out = []
            for n, v in zip(Ns, vals):
                try:
                    out.append(f"{n / float(v) * 1000:>10.3f}")
                except ValueError:
                    out.append(f"{v:>10}")
            print(f"{label:<8}" + "".join(out))
            rows.append((label, out))
            j += 1
        summarise(op, Ns, rows)
        i = j
        continue
    m = re.match(r'--- (\S+) : N -> throughput', lines[i])
    if m:
        op = m.group(1)
        print(f"--- {op} : batch-wall latency (ms), rows=N ---")
        rows = []
        j = i + 1
        while j < len(lines) and not lines[j].startswith(('  >>>', '---', '===')) and lines[j].strip():
            parts = lines[j].split()
            if len(parts) >= 2 and parts[0].isdigit():
                N = int(parts[0])
                try:
                    v = N / float(parts[1]) * 1000
                except ValueError:
                    print(f"  {N:>6}   {parts[1]:>12}")
                else:
                    print(f"  {N:>6}   {v:>12.3f} ms")
                    rows.append(('-', [f"{v:.3f}"], N))
            j += 1
        summarise_list(op, rows)
        i = j
        continue
    i += 1
