#!/usr/bin/env bash
# Generates arqade.sv for every build with a pipeline under arqade/codes.
#
# Usage: gen.sh [--remove_stages R] [code ...]
#   code ...           only these codes (folder names under arqade/codes); default all
#   --remove_stages R  remove R stages before the trailing subset stages; builds
#                      with fewer stages are reported and skipped
#
# Writes rtl_out/<code>/[[n,k,d]]/[r=<R>/]arqade.sv in the current directory.
# OUT_DIR sets another output folder, CODES_DIR another folder of builds, and
# PYTHON the interpreter (it must import the arqade package).
set -euo pipefail

RTL_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CODES_DIR="$(cd "${CODES_DIR:-$RTL_DIR/../codes}" && pwd)"
OUT_DIR="${OUT_DIR:-$PWD/rtl_out}"
PYTHON="${PYTHON:-python3}"

remove_stages=0
codes=()
while (($#)); do
	case "$1" in
		--remove_stages) remove_stages="$2"; shift 2 ;;
		-h|--help) sed -n '2,11p' "${BASH_SOURCE[0]}"; exit 0 ;;
		*) codes+=("$1"); shift ;;
	esac
done

failed=()
while read -r primitives; do
	build_dir="$(dirname "$primitives")"
	instance="$(basename "$build_dir")"
	code="$(basename "$(dirname "$build_dir")")"

	if ((${#codes[@]})) && [[ ! " ${codes[*]} " == *" $code "* ]]; then
		continue
	fi

	out_dir="$OUT_DIR/$code/$instance"
	if ((remove_stages > 0)); then
		out_dir="$out_dir/r=$remove_stages"
	fi

	echo "== $code $instance"
	if ! "$PYTHON" "$RTL_DIR/gen_arqade.py" "$build_dir" "$out_dir/arqade.sv" \
			--remove_stages "$remove_stages" --skip_without_pipeline; then
		failed+=("$code $instance")
	fi
done < <(find "$CODES_DIR" -mindepth 3 -maxdepth 3 -name primitives.json | sort)

if ((${#failed[@]})); then
	echo "Failed (${#failed[@]}):" >&2
	printf '  %s\n' "${failed[@]}" >&2
	exit 1
fi
