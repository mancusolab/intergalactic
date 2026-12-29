#!/usr/bin/env python3
"""Inspect LinearARG variants and count overlaps with one genomic interval."""

from __future__ import annotations

import argparse

from pathlib import Path

import polars as pl

from linear_dag import LinearARG, list_blocks


def parse_region(value: str) -> tuple[str, int, int]:
    """Keep the original chromosome label for comparison with stored labels."""
    chrom, interval = value.split(":", maxsplit=1)
    start_text, end_text = interval.split("-", maxsplit=1)
    start, end = int(start_text), int(end_text)
    if start >= end:
        raise ValueError("region start must be less than end")
    return chrom, start, end


def main() -> None:
    """Report raw coordinate overlaps before genotype frequency filtering."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("linear_arg", type=Path)
    parser.add_argument("region", help="interval such as chr1:93927565-95927565")
    parser.add_argument("--block", help="LinearARG block name, if the HDF5 contains multiple blocks")
    args = parser.parse_args()
    chrom, start, end = parse_region(args.region)

    blocks = list_blocks(args.linear_arg)
    block = args.block
    if block is None and blocks is not None and blocks.height == 1:
        block = str(blocks.get_column("block_name")[0])
    elif block is None and blocks is not None and blocks.height > 1:
        print("HDF5 blocks (rerun with --block BLOCK_NAME to inspect one):")
        print(blocks)
        raise SystemExit(2)

    linear_arg = LinearARG.read(args.linear_arg, block=block, load_metadata=True)
    variants = linear_arg.variants
    print(f"Block: {block}")
    print(f"LinearARG shape: {linear_arg.shape}")
    if variants is None:
        raise SystemExit("Variant metadata is unavailable; cannot check coordinates")

    if isinstance(variants, pl.LazyFrame):
        variants = variants.collect()
    print(f"Variant metadata columns: {variants.columns}")
    chrom_column = "CHROM" if "CHROM" in variants.columns else "chrom"
    start_column = "chromStart" if "chromStart" in variants.columns else "start"
    end_column = "chromEnd" if "chromEnd" in variants.columns else "end"
    if "POS" in variants.columns:
        # LinearARG tests point positions directly against [start, end).
        required = {chrom_column, "POS"}
        in_region = pl.col("POS").is_between(start, end, closed="left")
    else:
        required = {chrom_column, start_column, end_column}
        in_region = (pl.col(start_column) < end) & (pl.col(end_column) > start)
    if not required.issubset(variants.columns):
        print(variants.head())
        raise SystemExit(f"Expected variant columns {sorted(required)}; inspect the columns printed above")

    stored_chromosomes = variants.get_column(chrom_column).cast(pl.String).unique().to_list()
    print(f"Stored chromosome labels (first 30): {stored_chromosomes[:30]}")
    normalized_chrom = chrom.removeprefix("chr")
    candidates = list(dict.fromkeys([chrom, normalized_chrom, f"chr{normalized_chrom}"]))
    for candidate in candidates:
        overlap = variants.filter((pl.col(chrom_column).cast(pl.String) == candidate) & in_region)
        print(f"{candidate}: {overlap.height} variants overlap {start}-{end}")
        if overlap.height:
            print(overlap.head(5))


if __name__ == "__main__":
    main()
