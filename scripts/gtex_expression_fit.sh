#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'EOF'
Usage:
  gtex_expression_fit.sh TISSUE [options]

Fit intergalactic's variance-component model once per GTEx expression phenotype.
TISSUE is the filename stem, for example Whole_Blood.
The LinearARG region for each gene is centered on its TSS.

Options:
  --gene GENE_ID        Fit only this expression matrix gene ID
  --window-bp N         Half-width around each TSS in base pairs (default: 1000000)
  --continue-on-error   Continue to later genes when a fit fails; exit nonzero if any fail
  --output-dir DIR      Result directory (default: ./gtex_fits/TISSUE)
  --linear-arg FILE     LinearARG HDF5 path
  --expression-dir DIR  GTEx expression matrix directory
  --covariates-dir DIR  GTEx covariate directory
  --covariate-id COL    Covariate sample ID column (default: IID)
  --intergalactic CMD   CLI executable (default: intergalactic)
  -h, --help            Show this help

Each result is written as GENE_ID.json. Existing result files are skipped.
EOF
}

if [[ $# -lt 1 ]]; then usage >&2; exit 2; fi
tissue=$1
shift

window_bp=1000000
gene_filter=
output_dir="./gtex_fits/${tissue}"
linear_arg="$HOME/projects/data/GTEx/GTEXv8/geno/GTEx_Analysis_2017-06-05_v8_WholeGenomeSeq_838Indiv_Analysis_Freeze.SHAPEIT2_phased.dbsnp.linear_arg.h5"
expression_dir="$HOME/projects/data/GTEx/GTEXv8/from_web/expression/GTEx_Analysis_v8_eQTL_expression_matrices"
covariates_dir="$HOME/projects/data/GTEx/GTEXv8/from_web/covariates/GTEx_Analysis_v8_eQTL_covariates"
covariate_id=IID
intergalactic_cmd=intergalactic
continue_on_error=0

while (($#)); do
  case "$1" in
    --window-bp) window_bp=${2:?Missing value for --window-bp}; shift 2 ;;
    --gene) gene_filter=${2:?Missing value for --gene}; shift 2 ;;
    --output-dir) output_dir=${2:?Missing value for --output-dir}; shift 2 ;;
    --linear-arg) linear_arg=${2:?Missing value for --linear-arg}; shift 2 ;;
    --expression-dir) expression_dir=${2:?Missing value for --expression-dir}; shift 2 ;;
    --covariates-dir) covariates_dir=${2:?Missing value for --covariates-dir}; shift 2 ;;
    --covariate-id) covariate_id=${2:?Missing value for --covariate-id}; shift 2 ;;
    --intergalactic) intergalactic_cmd=${2:?Missing value for --intergalactic}; shift 2 ;;
    --continue-on-error) continue_on_error=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) printf 'Unknown option: %s\n' "$1" >&2; usage >&2; exit 2 ;;
  esac
done

if ! [[ "$window_bp" =~ ^[0-9]+$ ]] || ((window_bp < 1)); then
  echo "--window-bp must be a positive integer." >&2
  exit 2
fi

expression_file="${expression_dir}/${tissue}.v8.normalized_expression.bed.gz"
covariates_file="${covariates_dir}/${tissue}.v8.covariates.tsv"
for input_file in "$linear_arg" "$expression_file" "$covariates_file"; do
  if [[ ! -f "$input_file" ]]; then
    printf 'Required input file not found: %s\n' "$input_file" >&2
    exit 1
  fi
done
mkdir -p "$output_dir"
tmp_dir=$(mktemp -d "${TMPDIR:-/tmp}/intergalactic-gtex.XXXXXX")
trap 'rm -rf "$tmp_dir"' EXIT

zcat "$expression_file" | awk \
  -F '\t' \
  -v OFS='\t' \
  -v output="$tmp_dir" \
  -v only_gene="$gene_filter" \
  -v window="$window_bp" '
  NR == 1 {
    for (column = 5; column <= NF; column++) sample[column] = $column
    next
  }
  {
    chromosome = $1
    sub(/^chr/, "", chromosome)
    tss = $2
    gene = $4
    if (only_gene != "" && gene != only_gene) next

    safe_gene = gene
    gsub(/[^[:alnum:]_.-]/, "_", safe_gene)
    phenotype = output "/" safe_gene ".tsv"
    region_start = tss - window
    if (region_start < 0) region_start = 0
    region_end = tss + window
    region = "chr" chromosome ":" region_start "-" region_end

    printf "IID\texpression\n" > phenotype
    for (column = 5; column <= NF; column++)
      printf "%s\t%s\n", sample[column], $column >> phenotype
    close(phenotype)
    print region, gene, phenotype
  }
' | {
  failed=0
  while IFS=$'\t' read -r region gene phenotype_file; do
  safe_gene=${gene//[^[:alnum:]_.-]/_}
  result_file="${output_dir}/${safe_gene}.json"
  if [[ -e "$result_file" ]]; then
    if ! grep -Eq '"interaction_mode"[[:space:]]*:[[:space:]]*"unordered_offdiag"' "$result_file"; then
      printf '[%s] incompatible or missing interaction mode in %s. Use a new output directory.\n' "$tissue" "$result_file" >&2
      exit 1
    fi
    printf '[%s] skip %s (result already exists)\n' "$tissue" "$gene"
    continue
  fi

  if "$intergalactic_cmd" fit "$linear_arg" \
    --region "$region" \
    --phenotype "$phenotype_file" \
    --phenotype-id-column IID \
    --phenotype-column expression \
    --covariates "$covariates_file" \
    --covariate-id-column "$covariate_id" \
    --allow-sample-subset \
    --output "$result_file"; then
    printf '[%s] fitted %s -> %s\n' "$tissue" "$gene" "$result_file"
  else
    fit_status=$?
    printf '[%s] failed %s (exit %s)\n' "$tissue" "$gene" "$fit_status" >&2
    if ((continue_on_error == 0)); then
      exit "$fit_status"
    fi
    failed=$((failed + 1))
  fi
  done
  if ((failed > 0)); then
    printf 'Finished with %s failed gene fit(s).\n' "$failed" >&2
    exit 1
  fi
}
