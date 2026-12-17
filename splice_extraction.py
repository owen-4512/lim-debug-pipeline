"""E11: splice a partial re-extraction (zh/ja target sessions only) into the full V10 extraction.

E11 changes only how zh/ja words are encoded; every other row is produced by the same code on the
same batches (one session = one DataLoader), so V11 = V10 with its zh/ja rows replaced, in place.
The partial run iterates the same sessions in the same order, so its rows must match the zh/ja rows
of V10 one to one: same identity except tgt_token_ids (subword positions, changed by E11).
Blank lines of V10 (sessions without output rows) are kept, so line numbers are preserved.

Usage: python splice_extraction.py PART_DIR V10_DIR OUT_DIR zh ja
"""
import json
import sys
from pathlib import Path

GRAINS = ('token-segment', 'segment-token', 'sentence-sentence')
N_COLUMNS = 39
IDENTITY = slice(0, 9)   # src_lang ... src_token_ids; column 9 is tgt_token_ids


def rows(path):
    with open(path, encoding='utf-8', newline='') as f:
        lines = f.read().split('\n')
    if lines and lines[-1] == '':
        lines.pop()
    return lines


def splice(part_path, base_path, out_path, langs):
    base, part = rows(base_path), rows(part_path)
    if base[0] != part[0] or len(base[0].split('\t')) != N_COLUMNS:
        raise SystemExit(f'{part_path}: header differs from {base_path}')
    new = iter([line for line in part[1:] if line])
    out, replaced = [base[0]], {}
    for i, line in enumerate(base[1:], 2):
        fields = line.split('\t') if line else None
        if not fields or fields[1] not in langs:
            out.append(line)
            continue
        try:
            repl = next(new)
        except StopIteration:
            raise SystemExit(f'{part_path}: fewer rows than the {sorted(langs)} rows of {base_path} (line {i})')
        rf = repl.split('\t')
        if len(rf) != N_COLUMNS or rf[IDENTITY] != fields[IDENTITY]:
            raise SystemExit(f'{part_path}: row identity differs at {base_path} line {i}:\n{fields[:9]}\n{rf[:9]}')
        out.append(repl)
        replaced[fields[1]] = replaced.get(fields[1], 0) + 1
    if next(new, None) is not None:
        raise SystemExit(f'{part_path}: more rows than the {sorted(langs)} rows of {base_path}')
    tmp = out_path.with_name(out_path.name + '.part')
    tmp.write_text('\n'.join(out) + '\n', encoding='utf-8', newline='')
    tmp.replace(out_path)
    return dict(lines=len(out), replaced=replaced, kept=len(out) - 1 - sum(replaced.values()))


def main(part_dir, base_dir, out_dir, *langs):
    langs = set(langs)
    if not langs:
        raise SystemExit('give the target languages of the partial extraction')
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    report = {g: splice(Path(part_dir) / f'nllb-features-{g}.tsv', Path(base_dir) / f'nllb-features-{g}.tsv',
                        out_dir / f'nllb-features-{g}.tsv', langs) for g in GRAINS}
    report['languages'] = sorted(langs)
    (out_dir / 'splice_report.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main(*sys.argv[1:])
