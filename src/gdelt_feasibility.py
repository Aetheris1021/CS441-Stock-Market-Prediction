"""Reproducible GDELT GKG feasibility analysis.

Reads cached GKG 2.1 ZIP snapshots and writes coverage, overlap, duplicate,
Tone, and match-review tables. No network access is performed by this script.
"""

from __future__ import annotations

import argparse
import zipfile
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

import pandas as pd

GKG_COLUMNS = [
    "GKGRECORDID",
    "DATE",
    "SourceCollectionIdentifier",
    "SourceCommonName",
    "DocumentIdentifier",
    "Counts",
    "V2Counts",
    "Themes",
    "V2Themes",
    "Locations",
    "V2Locations",
    "Persons",
    "V2Persons",
    "Organizations",
    "V2Organizations",
    "V2Tone",
    "Dates",
    "GCAM",
    "SharingImage",
    "RelatedImageEmbeds",
    "SocialImageEmbeds",
    "SocialVideoEmbeds",
    "Quotations",
    "AllNames",
    "Amounts",
    "TranslationInfo",
    "Extras",
]

COMPANY_PATTERNS = {
    "AAPL": r"(?i)(?<![A-Za-z])apple(?![A-Za-z])",
    "MSFT": r"(?i)(?<![A-Za-z])microsoft(?![A-Za-z])",
    "NVDA": r"(?i)(?<![A-Za-z])nvidia(?![A-Za-z])",
}

# Entity-oriented sensitivity check. These patterns target organization names
# rather than generic words such as "Apple Store" or "Apple Daily".
CLEAN_ENTITY_PATTERNS = {
    "AAPL": r"(?i)(?<![A-Za-z])apple\s+(?:inc|corporation|computer)(?![A-Za-z])",
    "MSFT": r"(?i)(?<![A-Za-z])microsoft(?:\s+(?:corporation|corp|inc))?(?![A-Za-z])",
    "NVDA": r"(?i)(?<![A-Za-z])nvidia(?:\s+(?:corporation|corp|inc))?(?![A-Za-z])",
}


def normalize_url(value: object) -> str | None:
    text = "" if value is None else str(value).strip()
    if not text or text.lower() in {"nan", "nat", "none"}:
        return None
    parsed = urlsplit(text)
    return urlunsplit(
        (
            parsed.scheme.lower(),
            parsed.netloc.lower(),
            parsed.path.rstrip("/"),
            parsed.query,
            "",
        )
    )


def read_snapshots(input_dir: Path) -> pd.DataFrame:
    frames = []
    for archive in sorted(input_dir.glob("*.gkg.csv.zip")):
        timestamp = archive.name.split(".", 1)[0]
        with zipfile.ZipFile(archive) as zf, zf.open(zf.namelist()[0]) as source:
            frame = pd.read_csv(
                source,
                sep="\t",
                names=GKG_COLUMNS,
                header=None,
                dtype=str,
                encoding="utf-8",
                encoding_errors="replace",
                on_bad_lines="skip",
            )
        frame["Snapshot"] = timestamp
        frame["DocumentNormalized"] = frame["DocumentIdentifier"].map(normalize_url)
        frame["Tone"] = pd.to_numeric(
            frame["V2Tone"].fillna("").str.split(",").str[0], errors="coerce"
        )
        frames.append(frame)
    if not frames:
        raise FileNotFoundError(f"No *.gkg.csv.zip files found in {input_dir}")
    return pd.concat(frames, ignore_index=True)


def company_masks(frame: pd.DataFrame, field: str) -> dict[str, pd.Series]:
    values = frame[field].fillna("")
    return {
        ticker: values.str.contains(pattern, regex=True, na=False)
        for ticker, pattern in COMPANY_PATTERNS.items()
    }


def clean_entity_masks(frame: pd.DataFrame) -> dict[str, pd.Series]:
    values = frame["V2Organizations"].fillna("")
    return {
        ticker: values.str.contains(pattern, regex=True, na=False)
        for ticker, pattern in CLEAN_ENTITY_PATTERNS.items()
    }


def write_results(frame: pd.DataFrame, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    primary = company_masks(frame, "Organizations")
    v2 = company_masks(frame, "V2Organizations")
    clean_entities = clean_entity_masks(frame)

    snapshot_summary = (
        frame.groupby("Snapshot")
        .agg(
            records=("DocumentIdentifier", "size"),
            exact_unique_documents=("DocumentIdentifier", "nunique"),
            normalized_unique_documents=("DocumentNormalized", "nunique"),
            tone_missing=("Tone", lambda values: int(values.isna().sum())),
        )
        .reset_index()
    )
    snapshot_summary.to_csv(output_dir / "snapshot_summary.csv", index=False)

    duplicate_rows = (
        frame.groupby("DocumentNormalized", dropna=False)
        .agg(
            occurrences=("DocumentIdentifier", "size"),
            exact_variants=("DocumentIdentifier", "nunique"),
            snapshots=(
                "Snapshot",
                lambda values: ";".join(
                    sorted({str(value) for value in values.dropna()})
                ),
            ),
            document_identifiers=(
                "DocumentIdentifier",
                lambda values: " || ".join(
                    sorted({str(value) for value in values.dropna()})
                ),
            ),
        )
        .reset_index()
    )
    duplicate_rows = duplicate_rows[duplicate_rows["occurrences"] > 1]
    duplicate_rows.to_csv(
        output_dir / "normalized_duplicate_documents.csv", index=False
    )

    coverage_rows = []
    matched_rows = []
    for ticker, mask in primary.items():
        selected = frame.loc[mask].copy()
        coverage_rows.append(
            {
                "ticker": ticker,
                "match_field": "Organizations",
                "rows": len(selected),
                "unique_documents": selected["DocumentNormalized"].nunique(),
                "tone_missing": int(selected["Tone"].isna().sum()),
                "tone_mean": selected["Tone"].mean(),
                "tone_median": selected["Tone"].median(),
                "tone_std": selected["Tone"].std(),
                "tone_min": selected["Tone"].min(),
                "tone_max": selected["Tone"].max(),
            }
        )
        selected["Ticker"] = ticker
        matched_rows.append(selected)

    for ticker, mask in v2.items():
        selected = frame.loc[mask]
        coverage_rows.append(
            {
                "ticker": ticker,
                "match_field": "V2Organizations",
                "rows": len(selected),
                "unique_documents": selected["DocumentNormalized"].nunique(),
                "tone_missing": int(selected["Tone"].isna().sum()),
                "tone_mean": selected["Tone"].mean(),
                "tone_median": selected["Tone"].median(),
                "tone_std": selected["Tone"].std(),
                "tone_min": selected["Tone"].min(),
                "tone_max": selected["Tone"].max(),
            }
        )
    for ticker, mask in clean_entities.items():
        selected = frame.loc[mask]
        coverage_rows.append(
            {
                "ticker": ticker,
                "match_field": "V2Organizations_clean_entity",
                "rows": len(selected),
                "unique_documents": selected["DocumentNormalized"].nunique(),
                "tone_missing": int(selected["Tone"].isna().sum()),
                "tone_mean": selected["Tone"].mean(),
                "tone_median": selected["Tone"].median(),
                "tone_std": selected["Tone"].std(),
                "tone_min": selected["Tone"].min(),
                "tone_max": selected["Tone"].max(),
            }
        )
    pd.DataFrame(coverage_rows).to_csv(
        output_dir / "company_coverage_tone.csv", index=False
    )

    matched = pd.concat(matched_rows, ignore_index=True)
    matched["PotentialFalsePositive"] = (
        matched["Organizations"]
        .fillna("")
        .str.contains(
            r"(?i)(?:apple daily|apple app|apple store|apple hospitality reit)",
            regex=True,
            na=False,
        )
    )
    matched[
        [
            "Ticker",
            "Snapshot",
            "SourceCommonName",
            "DocumentIdentifier",
            "DocumentNormalized",
            "Organizations",
            "V2Organizations",
            "V2Tone",
            "Tone",
            "PotentialFalsePositive",
        ]
    ].to_csv(output_dir / "matched_articles_review.csv", index=False)

    clean_rows = []
    for ticker, mask in clean_entities.items():
        selected = frame.loc[mask].copy()
        selected["Ticker"] = ticker
        selected["MatchType"] = "clean_entity_candidate"
        clean_rows.append(selected)
    clean_matched = pd.concat(clean_rows, ignore_index=True)
    clean_matched[
        [
            "Ticker",
            "MatchType",
            "Snapshot",
            "SourceCommonName",
            "DocumentIdentifier",
            "DocumentNormalized",
            "Organizations",
            "V2Organizations",
            "V2Tone",
            "Tone",
        ]
    ].to_csv(output_dir / "clean_entity_matches.csv", index=False)

    overlap = pd.DataFrame(clean_entities)
    overlap["match_pattern"] = overlap.apply(
        lambda row: "+".join(row.index[row].tolist()) or "none", axis=1
    )
    overlap_summary = (
        overlap["match_pattern"]
        .value_counts()
        .rename_axis("match_pattern")
        .reset_index(name="rows")
    )
    overlap_summary.to_csv(output_dir / "company_overlap_patterns.csv", index=False)

    report = [
        "# GDELT Feasibility Analysis",
        "",
        f"- Input records: {len(frame):,}",
        f"- Exact unique documents: {frame['DocumentIdentifier'].nunique():,}",
        f"- Normalized unique documents: {frame['DocumentNormalized'].nunique():,}",
        f"- Tone parse failures: {int(frame['Tone'].isna().sum()):,}",
        "- Primary company field: `Organizations`; `V2Organizations` is included as a sensitivity check.",
        "- Tone is the first numeric component of `V2Tone` and represents general article tone.",
        "",
        "Generated tables:",
        "- `snapshot_summary.csv`",
        "- `normalized_duplicate_documents.csv`",
        "- `company_coverage_tone.csv`",
        "- `company_overlap_patterns.csv`",
        "- `matched_articles_review.csv`",
    ]
    (output_dir / "README.md").write_text("\n".join(report) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("input_dir", type=Path)
    parser.add_argument("output_dir", type=Path)
    args = parser.parse_args()
    frame = read_snapshots(args.input_dir)
    write_results(frame, args.output_dir)
    print(f"Analyzed {len(frame):,} records from {args.input_dir}")
    print(f"Wrote results to {args.output_dir}")


if __name__ == "__main__":
    main()
