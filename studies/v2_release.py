"""Score a complete v2 native sweep; no simulations and no frozen v2 reference yet.

The headline is output throughput per chip at each speed floor (log 50-400),
relative to GB300. The v1 concurrency integral on the same v2 frontiers is kept
as a capacity-planning view. See docs/V2_CHANGES.md.
"""
import csv
import hashlib
import json
from pathlib import Path

from log400_release import COMPONENTS, REFERENCE, combined_area, throughput_area


def get_relative_scores(saved, area):
    curves, models, ratio = saved['curves'], saved['models'], saved['ratio']
    prefill = {(p['hardware'], p['model']): p['tokens_chip_second'] for p in saved['prefill_rates']}
    reference = {m: area(curves[REFERENCE][m], prefill[REFERENCE, m], ratio) for m in models}
    return {h: [area(by_model[m], prefill[h, m], ratio) / reference[m] for m in models]
            for h, by_model in curves.items()}


def main(output):
    output = Path(output)
    source = output / 'curves_and_inputs.json'
    saved = json.loads(source.read_text())
    throughput = get_relative_scores(saved, throughput_area)
    concurrency = get_relative_scores(saved, combined_area)
    table = []
    for hardware, components in throughput.items():
        table.append(dict(hardware=hardware, ipi_v2_GB300e=sum(components) / len(components),
                          **dict(zip(COMPONENTS, components)),
                          concurrency_view_GB300e=sum(concurrency[hardware]) / len(concurrency[hardware])))
    table.sort(key=lambda row: (row['hardware'] != REFERENCE, -row['ipi_v2_GB300e']))
    with (output / 'index.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)
    provenance = dict(methodology=json.loads((output / 'native_provenance.json').read_text())['methodology'],
                      metric='Integral over ln(s), 50-400, of best output tokens per chip-second at speed >= s',
                      models=saved['models'], input_output_ratio=saved['ratio'],
                      curves_sha256=hashlib.sha256(source.read_bytes()).hexdigest())
    (output / 'provenance.json').write_text(json.dumps(provenance, indent=2) + '\n')
    print(json.dumps({row['hardware']: round(row['ipi_v2_GB300e'], 4) for row in table}, indent=2))
