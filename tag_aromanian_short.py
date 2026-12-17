import csv
import json
from itertools import islice
from pathlib import Path

import spacy


N = 100


def main():
    project_dir = Path(__file__).resolve().parent
    input_path = project_dir / "aromanian-romanian-MT-corpus-limited.csv"
    output_path = project_dir / f"aromanian-romanian-MT-corpus-limited-pos-short-{N}.csv"
    nlp = spacy.load("ro_core_news_sm", exclude=["ner", "lemmatizer"])

    with (
        input_path.open(encoding="utf-8-sig", newline="") as source,
        output_path.open("x", encoding="utf-8", newline="") as destination,
    ):
        reader = csv.DictReader(source)
        writer = csv.DictWriter(destination, [*reader.fieldnames, "ron_pos"])
        writer.writeheader()

        texts_and_rows = ((row["ron"], row) for row in islice(reader, N))
        for doc, row in nlp.pipe(texts_and_rows, as_tuples=True):
            tokens = [
                {"text": token.text, "pos": token.pos_, "start": token.idx}
                for token in doc
                if not token.is_space
            ]
            row["ron_pos"] = json.dumps(tokens, ensure_ascii=False)
            writer.writerow(row)

    print(f"rezultatul a fost scris în {output_path.name}.")


if __name__ == "__main__":
    main()
