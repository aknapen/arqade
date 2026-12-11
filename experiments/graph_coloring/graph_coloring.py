'''
    Measures the conflict graph coloring that groups each class of predecoding
    primitives into pipeline stages (`ArqadeBuilder.generate_pipeline_stages`).

    Three experiments are available, selected with -x:

        coloring:    for every primitive class, the clique lower bound on the
                     number of colors, the SMT solver's coloring (colors used,
                     runtime, retries, and whether it fell back to the greedy
                     heuristics), the final color count the pipeline would
                     use, and how the SMT coloring compares with the best
                     greedy heuristic.

        lower_bound: for every primitive class, the SMT solver's runtime and
                     color count without the clique lower bound: either with
                     no bound on the number of colors at all (the solver
                     returns any valid coloring), or with a search that climbs
                     from a fixed starting color count. The seeded search it
                     is compared against is the SMT run of the coloring
                     experiment, so run that with matching solver options.

        symmetry:    for every primitive class, the SMT solver's runtime and
                     color count under each symmetry-breaking mode on the
                     maximum clique (`utils.SYMMETRY_BREAKING_MODES`), compared
                     with no symmetry breaking.

    Primitives are regenerated with the current builder rather than loaded
    from a built predecoder, so the conflict graphs always reflect the current
    classification and prioritization logic.

    Results are written to <output_dir>/<code_name>/<experiment>/[[n,k,d]].json.
'''
import argparse
import json
import time
from os import makedirs, path
from pathlib import Path

import sys
sys.path.append(path.abspath(path.join(path.dirname(__file__), '../../')))

import networkx as nx

import arqade.utils as utils
from arqade.arqade_builder import ArqadeBuilder
from arqade.build_predecoder import make_builder
from arqade.codes import registry
from arqade.errors import ArqadeError
from arqade.noise_models import names as noise_model_names

def count_priority_violations(graph: nx.Graph, coloring: dict):
    '''
        Counts conflicting primitive pairs that a coloring places in the wrong
        execution order: the lower-priority primitive (which must execute
        first) lands in a later pipeline stage than the higher-priority one.

        The SMT coloring forbids this, but the greedy heuristics ignore
        priorities, so their color counts solve a less constrained problem.
        Stages are taken in the coloring's key order, as
        `generate_pipeline_stages` does.

        Parameters:
            graph (nx.Graph): conflict graph whose nodes carry a priority
            coloring (dict): mapping from colors to graph nodes

        Returns:
            (int): number of conflict edges executed in the wrong order
    '''
    stage_of = {n: i for i, c in enumerate(coloring) for n in coloring[c]}

    violations = 0
    for (u, v) in graph.edges:
        u_priority = graph.nodes[u]["priority"]
        v_priority = graph.nodes[v]["priority"]
        if u_priority != v_priority and \
                (u_priority < v_priority) != (stage_of[u] < stage_of[v]):
            violations += 1
    return violations

def smt_stats(result: utils.SmtColoringResult):
    '''
        JSON-serializable statistics of one SMT coloring run.
    '''
    return {
        "status": result.status,
        "num_colors": result.num_colors,
        "start_num_colors": result.start_num_colors,
        "symmetry_breaking": result.symmetry_breaking,
        "chain_sound": result.chain_sound,
        "num_retries": result.num_retries,
        "num_timeouts": result.num_timeouts,
        "runtime_s": result.runtime_s,
        "clique_time_s": result.clique_time_s,
        "solver_time_s": result.solver_time_s,
        "checks": result.checks,
    }

def measure_coloring(graph: nx.Graph, smt_args: dict):
    '''
        Colors a conflict graph as `generate_pipeline_stages` does (SMT first,
        greedy if the SMT solver fails), and additionally runs the greedy
        heuristics regardless, so the two can be compared.
    '''
    smt = utils.color_graph_smt_with_stats(graph, **smt_args)
    greedy = utils.color_graph_greedy_with_stats(graph)

    fell_back = smt.coloring is None
    final_num_colors = greedy.num_colors if fell_back else smt.num_colors

    return {
        "clique_lower_bound": smt.lower_bound,
        "clique_lower_bound_exact": smt.lower_bound_exact,
        "final_num_colors": final_num_colors,
        "fell_back_to_greedy": fell_back,
        "smt": smt_stats(smt),
        "greedy": {
            "best_strategy": greedy.strategy[0],
            "best_strategy_interchange": greedy.strategy[1],
            "num_colors": greedy.num_colors,
            "num_colors_by_strategy": greedy.num_colors_by_strategy,
            # Every strategy is tried, so this is what a fallback costs
            "runtime_s": greedy.runtime_s,
            "best_strategy_runtime_s": greedy.runtime_s_by_strategy[
                greedy.strategy[0] + ("+interchange" if greedy.strategy[1] else "")],
            "runtime_s_by_strategy": greedy.runtime_s_by_strategy,
            "priority_violations": count_priority_violations(graph, greedy.coloring),
        },
        # Positive when the SMT solver needs more colors than the best greedy
        # heuristic, which is possible since only the SMT coloring respects
        # primitive priorities
        "smt_minus_greedy_colors": (None if fell_back
                                    else smt.num_colors - greedy.num_colors),
    }

def measure_lower_bound(graph: nx.Graph, smt_args: dict, baseline: str,
                        start_num_colors: int, clique_constraints: bool):
    '''
        Runs the SMT coloring without the clique lower bound seeding its
        search. The seeded search to compare against is the SMT run of the
        coloring experiment.

        The run is either "unbounded", a single check with no upper limit on
        the number of colors, or "climb", a search starting from
        `start_num_colors` colors.
    '''
    if baseline == "unbounded":
        without_bound = utils.color_graph_smt_with_stats(
            graph, **smt_args, bounded=False, clique_constraints=clique_constraints
        )
        lower_bound = without_bound.lower_bound
        lower_bound_exact = without_bound.lower_bound_exact
    else:
        # The climbing search spends retries getting from the start color
        # count to the bound, so it gets that many extra retries to reach the
        # same color counts as the seeded search. The bound is computed
        # outside the timed run for this purpose only.
        _, lower_bound, lower_bound_exact = utils.get_max_clique(
            graph, smt_args["clique_timeout_s"])
        extra_tries = max(0, lower_bound - start_num_colors)
        without_bound = utils.color_graph_smt_with_stats(
            graph, **{**smt_args, "max_tries": smt_args["max_tries"] + extra_tries},
            start_num_colors=start_num_colors,
            clique_constraints=clique_constraints
        )

    return {
        # None if the unbounded run used no clique information
        "clique_lower_bound": lower_bound,
        "clique_lower_bound_exact": lower_bound_exact,
        "without_lower_bound": {**smt_stats(without_bound),
                                "baseline": baseline,
                                "clique_constraints": clique_constraints},
    }

def measure_symmetry_breaking(graph: nx.Graph, smt_args: dict):
    '''
        Runs the SMT coloring under every symmetry-breaking mode, all seeded
        with the clique lower bound, and compares their runtimes and color
        counts against the run without symmetry breaking.
    '''
    runs = {mode: utils.color_graph_smt_with_stats(
                graph, **{**smt_args, "symmetry_breaking": mode})
            for mode in utils.SYMMETRY_BREAKING_MODES}
    baseline = runs["none"]

    entry = {
        "clique_lower_bound": baseline.lower_bound,
        "clique_lower_bound_exact": baseline.lower_bound_exact,
        # None when the chain has nothing to order (e.g., every clique node
        # has a different priority), in which case every mode is equivalent
        "chain_sound": runs["chain"].chain_sound,
        **{mode: smt_stats(r) for mode, r in runs.items()},
    }
    for mode in ("chain", "verified"):
        r = runs[mode]
        entry[f"{mode}_speedup"] = (baseline.runtime_s / r.runtime_s
                                    if r.runtime_s > 0 else None)
        # Positive when the mode needed more colors than are necessary
        entry[f"{mode}_extra_colors"] = (
            r.num_colors - baseline.num_colors
            if r.num_colors is not None and baseline.num_colors is not None else None
        )
    return entry

def summarize(experiment: str, classes: dict):
    '''
        Totals over all primitive classes of an instance.
    '''
    if experiment == "symmetry":
        totals = {}
        for mode in utils.SYMMETRY_BREAKING_MODES:
            colors = [c[mode]["num_colors"] for c in classes.values()]
            totals[mode] = {
                "runtime_s": sum(c[mode]["runtime_s"] for c in classes.values()),
                # None if any class went uncolored, e.g. after a timeout
                "num_colors": None if None in colors else sum(colors),
                "num_timeouts": sum(c[mode]["status"] == "timeout" for c in classes.values()),
            }
        for mode in ("chain", "verified"):
            totals[mode]["num_classes_with_extra_colors"] = sum(
                (c[f"{mode}_extra_colors"] or 0) > 0 for c in classes.values()
            )
        return totals

    if experiment == "coloring":
        return {
            "clique_lower_bound": sum(c["clique_lower_bound"] for c in classes.values()),
            # Total number of pipeline stages
            "final_num_colors": sum(c["final_num_colors"] for c in classes.values()),
            "greedy_num_colors": sum(c["greedy"]["num_colors"] for c in classes.values()),
            "smt_runtime_s": sum(c["smt"]["runtime_s"] for c in classes.values()),
            "greedy_runtime_s": sum(c["greedy"]["runtime_s"] for c in classes.values()),
            "smt_num_retries": sum(c["smt"]["num_retries"] for c in classes.values()),
            "smt_num_timeouts": sum(c["smt"]["num_timeouts"] for c in classes.values()),
            "num_fallbacks": sum(c["fell_back_to_greedy"] for c in classes.values()),
        }

    runs = [c["without_lower_bound"] for c in classes.values()]
    colors = [r["num_colors"] for r in runs]
    return {
        "without_lower_bound_runtime_s": sum(r["runtime_s"] for r in runs),
        # Total pipeline stages; None if any class went uncolored
        "without_lower_bound_num_colors": None if None in colors else sum(colors),
        "num_timeouts": sum(r["status"] == "timeout" for r in runs),
    }

def print_summary(experiment: str, classes: dict):
    if experiment == "coloring":
        print(f"{'class':<16} {'prims':>6} {'LB':>4} {'exact':>5} {'SMT':>4} "
              f"{'greedy':>6} {'final':>5} {'retries':>7} {'fallback':>8} {'SMT time (s)':>12} "
              f"{'greedy time (s)':>15}")
        for name, c in classes.items():
            smt_colors = c["smt"]["num_colors"]
            print(f"{name:<16} {c['num_primitives']:>6} {c['clique_lower_bound']:>4} "
                  f"{str(c['clique_lower_bound_exact']):>5} "
                  f"{'-' if smt_colors is None else smt_colors:>4} "
                  f"{c['greedy']['num_colors']:>6} {c['final_num_colors']:>5} "
                  f"{c['smt']['num_retries']:>7} {str(c['fell_back_to_greedy']):>8} "
                  f"{c['smt']['runtime_s']:>12.3f} {c['greedy']['runtime_s']:>15.3f}")
    elif experiment == "symmetry":
        modes = utils.SYMMETRY_BREAKING_MODES
        print(f"{'class':<16} {'prims':>6} {'LB':>4} {'chain sound':>11} "
              + " ".join(f"{m + ' colors':>15}" for m in modes) + " "
              + " ".join(f"{m + ' time (s)':>17}" for m in modes))
        for name, c in classes.items():
            colors = [c[m]["num_colors"] for m in modes]
            print(f"{name:<16} {c['num_primitives']:>6} {c['clique_lower_bound']:>4} "
                  f"{str(c['chain_sound']):>11} "
                  + " ".join(f"{'-' if k is None else k:>15}" for k in colors) + " "
                  + " ".join(f"{c[m]['runtime_s']:>17.3f}" for m in modes))
    else:
        print(f"{'class':<16} {'prims':>6} {'LB':>4} {'colors w/o LB':>13} "
              f"{'status':>17} {'time w/o LB (s)':>15}")
        for name, c in classes.items():
            run = c["without_lower_bound"]
            lower_bound = c["clique_lower_bound"]
            print(f"{name:<16} {c['num_primitives']:>6} "
                  f"{'-' if lower_bound is None else lower_bound:>4} "
                  f"{'-' if run['num_colors'] is None else run['num_colors']:>13} "
                  f"{run['status']:>17} {run['runtime_s']:>15.3f}")
    print(flush=True)

def warm_up_solver():
    '''
        Colors a tiny graph once, untimed, so Z3's one-time setup cost is not
        charged to whichever measured run happens to go first.
    '''
    graph = nx.complete_graph(3)
    nx.set_node_attributes(graph, 0, "priority")
    utils.color_graph_smt_with_stats(graph)

def run_experiment(code_name: str, code_instances: list, experiment: str,
                   noise_model: str, smt_args: dict, baseline: str,
                   start_num_colors: int, clique_constraints: bool,
                   output_dir: str):
    # Validate every instance before starting, since each can take hours
    spec, instances = registry.resolve_all(code_name, code_instances)

    warm_up_solver()

    for instance in instances:
        print(f"[INFO] Generating predecoding primitives for {instance} {spec.name}...", flush=True)
        start = time.perf_counter()
        _, _, builder = make_builder(spec, instance, noise_model)
        primitive_classes = builder.generate_primitives()
        primitive_generation_time_s = time.perf_counter() - start

        classes = {}
        for name, cls in primitive_classes.items():
            graph = ArqadeBuilder._construct_conflict_graph(cls)
            print(f"[INFO] Coloring conflict graph of class {name} "
                  f"({graph.number_of_nodes()} primitives, "
                  f"{graph.number_of_edges()} conflicts)", flush=True)

            entry = {"num_primitives": graph.number_of_nodes(),
                     "num_conflicts": graph.number_of_edges()}
            if experiment == "coloring":
                entry.update(measure_coloring(graph, smt_args))
            elif experiment == "symmetry":
                entry.update(measure_symmetry_breaking(graph, smt_args))
            else:
                entry.update(measure_lower_bound(graph, smt_args, baseline,
                                                 start_num_colors, clique_constraints))
            classes[name] = entry

        results = {
            "code_name": spec.name,
            "instance": str(instance),
            "experiment": experiment,
            "noise_model": noise_model,
            "smt_timeout_ms": smt_args["timeout"],
            "max_tries": smt_args["max_tries"],
            "num_distinct_cliques": smt_args["num_distinct_cliques"],
            "clique_timeout_s": smt_args["clique_timeout_s"],
            # Unused by the symmetry experiment, which runs every mode
            "symmetry_breaking": smt_args["symmetry_breaking"],
            "retry_on_timeout": smt_args["retry_on_timeout"],
            "primitive_generation_time_s": primitive_generation_time_s,
            "classes": classes,
            "totals": summarize(experiment, classes),
        }
        if experiment == "lower_bound":
            results["baseline"] = baseline
            results["start_num_colors"] = start_num_colors
            results["clique_constraints"] = clique_constraints

        print(f"[INFO] Results for {instance} {spec.name}:")
        print_summary(experiment, classes)

        results_dir = Path(output_dir) / spec.name / experiment
        makedirs(results_dir, exist_ok=True)
        outfile = results_dir / f"{instance}.json"
        with open(outfile, "w") as f:
            json.dump(results, f, indent=2)
        print(f"[INFO] Results written to {outfile}", flush=True)

def parse_simulation_args():
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog=registry.catalogue(),
        formatter_class=argparse.RawDescriptionHelpFormatter
    )

    # -c and -i come from the code registry, so the accepted codes
    # cannot drift from the codes that actually exist
    registry.add_code_arguments(
        parser,
        default_code="surface_code",
        code_help="QEC code whose conflict graphs to color"
    )
    parser.add_argument("-x", "--experiment", help="Experiment to run",
                        choices=["coloring", "lower_bound", "symmetry"], default="coloring")
    parser.add_argument("-m", "--noise_model", help="Noise model of the SM circuit",
                        choices=noise_model_names(),
                        default="si1000")
    # Solver defaults match those used by generate_pipeline_stages
    parser.add_argument("--smt_timeout_ms", help="Timeout of each SMT solver check (ms)",
                        type=int, default=utils.TEN_MINS_IN_MS)
    parser.add_argument("--max_tries", help="Unsatisfiable color counts after which " \
                                            "the SMT solver gives up",
                        type=int, default=10)
    parser.add_argument("--num_distinct_cliques", help="Large cliques constrained " \
                                                       "with a global Distinct",
                        type=int, default=16)
    parser.add_argument("--clique_timeout_s", help="Budget for the exact maximum " \
                                                   "clique solve (s)",
                        type=int, default=60)
    parser.add_argument("--symmetry_breaking", help="Symmetry breaking on the maximum " \
                                                    "clique (ignored by -x symmetry, " \
                                                    "which runs every mode)",
                        choices=utils.SYMMETRY_BREAKING_MODES, default="verified")
    parser.add_argument("--baseline", help="lower_bound only: what replaces the " \
                        "clique lower bound. 'unbounded' removes any limit on the " \
                        "number of colors, so the solver returns any valid coloring; " \
                        "'climb' searches upward from --start_colors colors",
                        choices=["unbounded", "climb"], default="unbounded")
    parser.add_argument("--retry_on_timeout", help="When an SMT check times out, " \
                        "try one more color (counting toward --max_tries) instead of " \
                        "giving up and falling back to greedy coloring. Colorings found " \
                        "after a timeout may not use the minimum number of colors",
                        action="store_true")
    parser.add_argument("--start_colors", help="lower_bound with --baseline climb only: " \
                                               "color count the search starts from",
                        type=int, default=1)
    parser.add_argument("--no_clique_constraints", help="lower_bound only: also drop " \
                        "the clique-derived Distinct and symmetry-breaking constraints " \
                        "from the run without the bound, so it uses no clique information",
                        action="store_true")
    parser.add_argument("-o", "--output_dir", help="Output statistics directory",
                        default="stats/")

    args = parser.parse_args()

    spec, instances = registry.parse_code_selection(args, default_instances=[(9,1,3)])

    if args.start_colors < 1:
        parser.error("--start_colors must be at least 1")

    smt_args = {
        "timeout": args.smt_timeout_ms,
        "max_tries": args.max_tries,
        "num_distinct_cliques": args.num_distinct_cliques,
        "clique_timeout_s": args.clique_timeout_s,
        "symmetry_breaking": args.symmetry_breaking,
        "retry_on_timeout": args.retry_on_timeout,
    }

    return (spec.name, instances, args.experiment, args.noise_model, smt_args,
            args.baseline, args.start_colors, not args.no_clique_constraints,
            args.output_dir)

def main():
    run_experiment(*parse_simulation_args())

if __name__ == "__main__":
    try:
        main()
    except ArqadeError as error:
        # Arqade's own errors report a bad request or bad data on disk, not a
        # crash, so they are shown without a traceback
        raise SystemExit(f"[ERROR] {error}")
