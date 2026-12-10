"""Draw the README figure from the recorded CPU cache comparison."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    report = json.loads((ROOT / "results/cpu-parity.json").read_text())
    cache = report["kv_capacity"]
    cap, size = cache["static_tokens_per_sequence"], cache["tokens_per_page"]
    paged, fixed = cache["paged_tensor_bytes"], cache["static_tensor_bytes"]
    saved = 100 * (fixed - paged) / fixed
    bars = []
    for i, tokens in enumerate(cache["simultaneous_prefix_lengths"]):
        y = 214 + i * 55
        reserved = ((tokens + size - 1) // size) * size
        bars.append(f'<text x="36" y="{y + 5}" class="label">{tokens} tokens</text>'
                    f'<rect x="140" y="{y - 12}" width="370" height="24" rx="4" fill="#f6ead3"/>'
                    f'<rect x="140" y="{y - 12}" width="370" height="24" rx="4" fill="url(#slots)"/>'
                    f'<rect x="140" y="{y - 12}" width="{370 * reserved / cap:.2f}" height="24" rx="3" fill="#2b614c"/>'
                    f'<text x="524" y="{y + 5}" class="small">{reserved} / {cap}</text>')
    svg_bars = "\n".join(bars)
    print(f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 920 458" width="920" height="458" role="img"
 aria-labelledby="title desc">
  <title id="title">KV storage: pages versus fixed slots</title>
  <desc id="desc">Model cache tensors used {paged / 1e6:.1f} megabytes with pages and {fixed / 1e6:.1f}
  megabytes with fixed slots for the same three prefixes, about {saved:.0f} percent less storage.</desc>
  <defs>
    <pattern id="slots" patternUnits="userSpaceOnUse" width="{370 * size / cap:.6f}" height="24">
      <path d="M0 0v24" stroke="#c5ad82" stroke-width="1"/>
    </pattern>
  </defs>
  <style>
    text {{font-family: "Avenir Next", "Segoe UI", sans-serif; fill:#212d23}}
    .mono {{font-family: Menlo, Consolas, monospace; letter-spacing:1px; font-size:12px}}
    .label {{font-size:15px; font-weight:600}}
    .small {{font-size:13px; fill:#5b5446}}
    .on-dark {{fill:#faf5e7}}
  </style>
  <rect width="920" height="458" rx="22" fill="#faf5e7"/>
  <path d="M0 22Q0 0 22 0h876q22 0 22 22v2H0z" fill="#2b614c"/>
  <text x="36" y="54" class="mono">ATLAS COMPUTE / RUNTIME STUDY 01</text>
  <text x="36" y="96" font-size="35" font-weight="700">Room to grow, without reserving it all.</text>
  <text x="36" y="124" class="small">SmolLM2-135M-Instruct / Same three prefixes, same {cap}-token limit per request</text>
  <text x="36" y="171" class="mono">CACHE SLOTS / TOKEN CAPACITY</text>
  {svg_bars}
  <rect x="36" y="371" width="13" height="13" rx="2" fill="#2b614c"/>
  <text x="58" y="382" class="small">Reserved by pages</text>
  <rect x="192" y="371" width="13" height="13" rx="2" fill="#f6ead3" stroke="#c5ad82"/>
  <text x="214" y="382" class="small">Remainder reserved only by fixed slots</text>
  <rect x="624" y="146" width="260" height="265" rx="15" fill="#263b2e"/>
  <text x="646" y="178" class="mono on-dark">KV TENSOR STORAGE</text>
  <text x="646" y="244" class="on-dark" font-size="58" font-weight="700">{saved:.0f}%</text>
  <text x="646" y="275" class="label on-dark">less storage in this test</text>
  <path d="M646 294H863" stroke="#718477"/>
  <text x="646" y="329" class="label on-dark">{paged / 1e6:.1f} MB / paged</text>
  <text x="646" y="359" class="label on-dark">{fixed / 1e6:.1f} MB / fixed slots</text>
  <text x="36" y="436" class="small">CPU test, FP32. Cache tensors only: excludes weights, temporary tensors and allocator overhead.</text>
</svg>""")


if __name__ == "__main__":
    main()
