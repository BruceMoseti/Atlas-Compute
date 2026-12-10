"""Plot KV tensor storage by request from the recorded CPU validation."""

import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    cache = json.loads((ROOT / "results/cpu-parity.json").read_text())["kv_capacity"]
    prefixes = cache["per_prefix"]
    limit = math.ceil(max(row["static_tensor_bytes"] for row in prefixes) / 5_000_000) * 5
    left, right, top, bottom = 112, 710, 112, 344

    def x_for(megabytes: float) -> float:
        return left + megabytes / limit * (right - left)

    grid = []
    for tick in range(0, limit + 1, 5):
        x = x_for(tick)
        grid.append(
            f'<path d="M{x:.2f} {top}V{bottom}" class="grid"/>'
            f'<text x="{x:.2f}" y="368" text-anchor="middle">{tick}</text>'
        )
    bars = []
    for i, row in enumerate(prefixes):
        y = 133 + i * 76
        bars.append(f'<text x="100" y="{y + 24}" text-anchor="end">{row["tokens"]} tokens</text>')
        for offset, key, style in ((0, "static_tensor_bytes", "fixed"), (24, "paged_tensor_bytes", "paged")):
            mb = row[key] / 1_000_000
            end = x_for(mb)
            bars.append(
                f'<rect x="{left}" y="{y + offset}" width="{end - left:.2f}" height="18" class="{style}"/>'
                f'<text x="{end + 7:.2f}" y="{y + offset + 15}">{mb:.1f}</text>'
            )
    print(f"""<svg xmlns="http://www.w3.org/2000/svg" width="760" height="412" viewBox="0 0 760 412"
 role="img" aria-labelledby="title desc">
  <title id="title">KV tensor storage by prefix length</title>
  <desc id="desc">A grouped bar chart comparing fixed slots and paged storage for three live prefixes.
  Total storage was {cache['static_tensor_bytes'] / 1e6:.1f} MB fixed and
  {cache['paged_tensor_bytes'] / 1e6:.1f} MB paged.</desc>
  <style>
    text {{font: 15px "DejaVu Sans", sans-serif; fill: #24313b}}
    .title {{font-size: 23px; font-weight: 700}}
    .grid {{stroke: #dce3e8}}
    .fixed {{fill: #8898a8}}
    .paged {{fill: #235a8d}}
  </style>
  <rect width="760" height="412" fill="white"/>
  <text x="26" y="33" class="title">KV tensor storage by prefix length</text>
  <text x="26" y="61">SmolLM2-135M-Instruct, FP32; three simultaneous prefixes</text>
  <rect x="26" y="79" width="14" height="14" class="fixed"/>
  <text x="47" y="91">Fixed {cache['static_tokens_per_sequence']}-token slot</text>
  <rect x="230" y="79" width="14" height="14" class="paged"/>
  <text x="251" y="91">Paged ({cache['tokens_per_page']} tokens per page)</text>
  {''.join(grid)}
  {''.join(bars)}
  <path d="M{left} {top}V{bottom}H{right}" fill="none" stroke="#40545f"/>
  <text x="411" y="394" text-anchor="middle">KV tensor storage (MB)</text>
</svg>""")


if __name__ == "__main__":
    main()
