import csv
import json
from collections import Counter, defaultdict
from heapq import nlargest
from pathlib import Path
from statistics import median


ROOT = Path(__file__).resolve().parent
COLUMNS = ("ron", "rup_cunia", "rup_diaro")
SPLITS = ("train", "val", "n/a")
COMPARED_POS = ("NOUN", "PUNCT", "ADP")
EXAMPLE_POS = ("AUX", "DET", "PART")


def pos_percentage(count, total):
    return 100 * count / total if total else 0.0


def pos_bar(percentage, points_per_block):
    return "█" * round(percentage / points_per_block) or ("▏" if percentage else "")


def pos_report():
    counts_by_source = defaultdict(Counter)
    empty_rows = 0
    a_counts = Counter()
    examples = {}
    row_count = 0

    with (ROOT / "aromanian-romanian-MT-corpus-limited-pos.csv").open(
        encoding="utf-8-sig", newline=""
    ) as file:
        for row in csv.DictReader(file):
            row_count += 1
            tokens = json.loads(row["ron_pos"])
            source = row["source"]
            counts_by_source[source].update(token["pos"] for token in tokens)
            if not tokens:
                empty_rows += 1

            for token in tokens:
                pos = token["pos"]
                if token["text"] == "a" and pos in EXAMPLE_POS:
                    a_counts[pos] += 1
                    if pos not in examples:
                        start = token["start"]
                        text = row["ron"]
                        left = text[max(0, start - 24):start]
                        right = text[start + 1:start + 30]
                        if start > len(left):
                            left = "… " + (left.partition(" ")[2] or left)
                        if start + 1 + len(right) < len(text):
                            right = (right.rpartition(" ")[0] or right) + " …"
                        context = " ".join(f"{left}**a**{right}".split())
                        examples[pos] = row[""], context.replace("|", r"\|")

    totals_by_source = {source: sum(counts.values()) for source, counts in counts_by_source.items()}
    counts = Counter()
    for source_counts in counts_by_source.values():
        counts.update(source_counts)
    total = sum(counts.values())
    sources = sorted(counts_by_source, key=lambda source: (-totals_by_source[source], source))

    lines = [
        "", "## Analiza etichetelor PoS în română", "",
        f"Coloana `ron_pos` conține **{total:,} tokenuri** românești în **{row_count:,} rânduri**.",
        "Distribuțiile descriu etichetele atribuite automat de spaCy înainte de proiecția lor în aromână.",
        "Procentele includ punctuația și tokenurile cu eticheta goală.",
        "", "### Distribuția globală", "",
        "Un bloc reprezintă aproximativ un punct procentual. Marcajul `▏` indică o pondere pozitivă mai mică de jumătate de bloc. Procentele sunt rotunjite la trei zecimale.",
        "", "```text",
        f"{'Etichetă':<14} {'Tokenuri':>9} {'Pondere':>9}  Distribuție",
    ]
    for pos, count in sorted(counts.items(), key=lambda item: (-item[1], item[0])):
        label = pos or "(goală)"
        percentage = pos_percentage(count, total)
        lines.append(f"{label:<14} {count:>9,} {percentage:>8.3f}%  {pos_bar(percentage, 1)}")

    lines.extend([
        "```", "", "### Distribuția pe surse", "",
        "Cele trei etichete cele mai frecvente la nivel global sunt comparate pe toate sursele.",
        "Procentele folosesc totalul de tokenuri al fiecărei surse. Un bloc reprezintă aproximativ patru puncte procentuale.",
        "", "```text",
    ])
    source_width = max(map(len, sources), default=len("Sursă"))
    column_width = 33
    lines.append(
        f"{'Sursă':<{source_width}}  {'Tokenuri':>9}  "
        + "  ".join(f"{pos:<{column_width}}" for pos in COMPARED_POS).rstrip()
    )
    for source in sources:
        source_total = totals_by_source[source]
        cells = []
        for pos in COMPARED_POS:
            percentage = pos_percentage(counts_by_source[source][pos], source_total)
            cells.append(f"{percentage:>6.2f}% {pos_bar(percentage, 4)}".ljust(column_width))
        lines.append(
            f"{source:<{source_width}}  {source_total:>9,}  " + "  ".join(cells).rstrip()
        )
    lines.extend(["```", ""])
    if sources:
        source = sources[0]
        share = pos_percentage(totals_by_source[source], total)
        lines.append(f"Sursa `{source}` furnizează **{share:.1f}%** din totalul tokenurilor și influențează distribuția globală.")
    if "dictionar_cuvinte" in counts_by_source and "bible" in counts_by_source:
        dictionary_share = pos_percentage(
            counts_by_source["dictionar_cuvinte"]["NOUN"], totals_by_source["dictionar_cuvinte"]
        )
        bible_share = pos_percentage(
            counts_by_source["bible"]["NOUN"], totals_by_source["bible"]
        )
        lines.append(f"Ponderea `NOUN` este de **{dictionary_share:.1f}%** în `dictionar_cuvinte` și de **{bible_share:.1f}%** în `bible`.")

    lines.extend([
        "", "### Forma `a` în contexte diferite", "",
        "Pentru fiecare etichetă din tabel apare primul exemplu din CSV, cu indexul rândului și numărul total de apariții ale formei exacte `a` cu acea etichetă.",
        "", "| Etichetă | Apariții | Index | Fragment din `ron` |",
        "| --- | ---: | ---: | --- |",
    ])
    for pos in EXAMPLE_POS:
        index, context = examples.get(pos, ("—", "—"))
        lines.append(f"| `{pos}` | {a_counts[pos]:,} | {index} | {context} |")

    lines.extend([
        "", "### Valori lipsă înainte de proiecție", "",
        f"- **{empty_rows:,} rânduri** au `ron_pos = []`. Proiecția pornește de la zero tokenuri în aceste rânduri.",
        f"- **{counts['']:,} tokenuri** sunt prezente în `ron_pos` cu eticheta `pos` goală. Aceste poziții au o etichetă lipsă înainte de transfer.",
    ])
    return lines


def main():
    counts = defaultdict(Counter)
    lengths = defaultdict(lambda: defaultdict(list))
    missing = Counter()
    triplets = Counter()
    comparisons = defaultdict(list)

    with (ROOT / "aromanian-romanian-MT-corpus-limited.csv").open(
        encoding="utf-8-sig", newline=""
    ) as file:
        for row in csv.DictReader(file):
            source = row["source"]
            counts[source][row["split"]] += 1
            triplets[tuple(row[column] for column in COLUMNS)] += 1
            sizes = {column: len(row[column].split()) for column in COLUMNS}
            for column, size in sizes.items():
                if size:
                    lengths[source][column].append(size)
                    lengths["Total"][column].append(size)
                else:
                    missing[column] += 1

            for column in COLUMNS[1:]:
                if sizes["ron"] and sizes[column]:
                    comparisons[column].append((
                        abs(sizes["ron"] - sizes[column]), row[""], source,
                        sizes["ron"], sizes[column],
                    ))

    split_totals = sum(counts.values(), Counter())
    total = sum(triplets.values())
    assert sum(split_totals[split] for split in SPLITS) == total == 77_210
    sources = sorted(counts, key=lambda source: -sum(counts[source].values()))
    lines = [
        "# Analiza exploratorie a corpusului",
        "",
        f"Corpusul conține **{total:,} rânduri**. Raportul se regenerează cu `python3 eda.py`.",
        "",
        "## Coloanele din CSV",
        "",
        "- **Prima coloană (fără antet)** păstrează indexul numeric din fișier.",
        "- `ron` conține textul în română.",
        "- `rup_cunia` conține textul în aromână în varianta Cunia.",
        "- `rup_diaro` conține textul în aromână în varianta Diaro.",
        "- `source` indică sursa textului, de exemplu `bible`.",
        "- `split` indică partiția din corpus. `train` înseamnă antrenare, `val` validare, iar `n/a` marchează rândurile fără partiție de antrenare sau validare în CSV.",
        "",
        "## Compoziția corpusului",
        "",
        "| Sursă | train | val | n/a | Total |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for source in [*sources, "Total"]:
        values = split_totals if source == "Total" else counts[source]
        lines.append(f"| {source} | " + " | ".join(
            str(values[split]) for split in SPLITS
        ) + f" | {sum(values.values())} |")

    lines.extend(["", "Distribuția pe surse. Un bloc reprezintă aproximativ 1.000 de rânduri.", "", "```text"])
    for source in sources:
        count = sum(counts[source].values())
        bars = "█" * round(count / 1000) or "▏"
        lines.append(f"{source:25} {bars} {count}")
    lines.extend(["```", "", "## Date lipsă și duplicate", ""])
    for column in COLUMNS:
        lines.append(f"- `{column}` are {missing[column]} celule goale sau formate doar din spații albe.")
    repeated = sum(count > 1 for count in triplets.values())
    extra_rows = total - len(triplets)
    lines.extend([
        f"- {repeated} triplete de texte apar de mai multe ori, cu {extra_rows} rânduri suplimentare față de prima apariție a fiecărui triplet. Comparația folosește textul exact din cele trei coloane.",
        "", "## Lungimea textelor", "",
        "Mediana se calculează pe celulele cu text, folosind despărțirea după spații ca aproximare a numărului de cuvinte.",
        "", "| Sursă | ron | rup_cunia | rup_diaro |",
        "| --- | ---: | ---: | ---: |",
    ])
    for source in [*sources, "Total"]:
        values = [
            f"{median(lengths[source][column]):g}" if lengths[source][column] else "—"
            for column in COLUMNS
        ]
        lines.append(f"| {source} | " + " | ".join(values) + " |")

    lines.extend([
        "", "### Cele mai mari diferențe de lungime", "",
        "Pentru fiecare variantă aromână sunt afișate trei perechi cu ambele texte prezente, ordonate după diferența absolută. Indexul provine din prima coloană a CSV-ului.",
        "", "| Variantă | Index | Sursă | Cuvinte în română | Cuvinte în aromână | Diferență |",
        "| --- | ---: | --- | ---: | ---: | ---: |",
    ])
    for column, pairs in comparisons.items():
        for gap, index, source, romanian, aromanian in nlargest(3, pairs, key=lambda pair: pair[0]):
            lines.append(f"| {column} | {index} | {source} | {romanian} | {aromanian} | {gap} |")

    main_sources = sum(sum(counts[source].values()) for source in sources[:2])
    lines.extend([
        "", "## Observații pentru aliniere", "",
        f"- Primele două surse, `{sources[0]}` și `{sources[1]}`, însumează {main_sources / total:.1%} din rânduri. Pentru o verificare manuală, merită incluse și exemple din sursele mai mici.",
        "- O pereche poate fi aliniată doar când ambele coloane ale perechii conțin text.",
        "- Perechile din tabelul cu diferențe mari merită inspectate manual. Numărul de cuvinte oferă un indiciu despre o posibilă nepotrivire între segmente.",
    ])
    lines.extend(pos_report())
    (ROOT / "docs" / "eda.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
