#!/usr/bin/env bash
# Generates a build's arqade module and golden vectors, simulates them, and
# reports PASS or FAIL (exit status 0 or 1).
#
# Usage: tb/run.sh <build_dir> [--remove_stages R] [make_vectors.py options ...]
#   e.g. tb/run.sh arqade/codes/surface_code/[[25,1,5]] --blocks 600
#
# Works in WORK_DIR (default rtl_out/tb/<code>/<instance>[/r=<R>] in the current
# directory).
# SIM picks the simulator: verilator (5+) or iverilog; default the first found.
# PYTHON picks the interpreter (it must import the arqade package).
set -euo pipefail

TB_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RTL_DIR="$(dirname "$TB_DIR")"
PYTHON="${PYTHON:-python3}"

if (($# < 1)); then
	sed -n '2,11p' "${BASH_SOURCE[0]}"
	exit 2
fi
build_dir="$(cd "$1" && pwd)"
shift

remove=()
rest=()
while (($#)); do
	case "$1" in
		--remove_stages) remove=(--remove_stages "$2"); shift 2 ;;
		*) rest+=("$1"); shift ;;
	esac
done

instance="$(basename "$build_dir")"
code="$(basename "$(dirname "$build_dir")")"
default_work="$PWD/rtl_out/tb/$code/$instance"
if ((${#remove[@]})); then
	default_work="$default_work/r=${remove[1]}"
fi
WORK_DIR="${WORK_DIR:-$default_work}"
mkdir -p "$WORK_DIR"

if [[ -z "${SIM:-}" ]]; then
	if command -v verilator > /dev/null; then SIM=verilator
	elif command -v iverilog > /dev/null; then SIM=iverilog
	else echo "Error: neither verilator nor iverilog is on PATH" >&2; exit 2
	fi
fi

"$PYTHON" "$RTL_DIR/gen_arqade.py" "$build_dir" "$WORK_DIR/arqade.sv" ${remove[@]+"${remove[@]}"}
"$PYTHON" "$TB_DIR/make_vectors.py" "$build_dir" "$WORK_DIR" \
	${remove[@]+"${remove[@]}"} ${rest[@]+"${rest[@]}"}

sources=("$TB_DIR/tb_arqade.sv" "$WORK_DIR/arqade.sv" "$RTL_DIR/arqade_primitive.sv")
cd "$WORK_DIR"
case "$SIM" in
	verilator)
		verilator --binary -Wno-fatal -Wno-lint -Wno-style --top-module tb_arqade \
			-I"$WORK_DIR" -o Vtb_arqade "${sources[@]}"
		./obj_dir/Vtb_arqade | tee sim.log
		;;
	iverilog)
		iverilog -g2012 -I "$WORK_DIR" -s tb_arqade -o sim.vvp "${sources[@]}"
		vvp -n sim.vvp | tee sim.log
		;;
	*)
		echo "Error: SIM must be verilator or iverilog, got '$SIM'" >&2
		exit 2
		;;
esac

grep -q '^PASS' sim.log
