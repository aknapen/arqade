from collections import defaultdict, deque
from dataclasses import dataclass, field
import signal
import time
import numpy as np
import stim
import networkx as nx
from networkx.algorithms import approximation as nx_approx
from z3 import Context, Solver, sat, unknown, unsat, Int, Distinct

TEN_MINS_IN_MS = int(600000) # default timeout for SMT solver

def surface_code_X_parity_check_matrix(d):
    """
    Generate the parity check matrix for the X stabilizers
    of a distance "d" rotated surface code
    
    Parameters:
        d (int): Distance of the rotated surface code (must be an odd integer)
    
    Returns:
        np.ndarray: A binary matrix representing the X stabilizer parity check matrix.

        
    Example: Distance-3 X stabilizer check matrix
    
    check_matrix = np.array([
        [0, 1, 1, 0, 0, 0, 0, 0, 0],
        [1, 1, 0, 1, 1, 0, 0, 0, 0],
        [0, 0, 0, 0, 1, 1, 0, 1, 1],
        [0, 0, 0, 0, 0, 0, 1, 1, 0]
    ])
    """
    if d % 2 == 0:
        raise ValueError("Distance d must be an odd integer.")
    
    n_qubits = d**2  # Total number of qubits (on edges of the lattice)
    n_stabilizers = ((d+1)*(d-1))//2  # Number of vertex stabilizers
    
    def get_qubit_index(row, col):
        # return col
        return row * d + col
    
    # Initialize the stabilizer matrix
    H_X = np.zeros((n_stabilizers, n_qubits), dtype=np.uint8)
    
    # Iterate over the stabilizers
    for row in range(d+1):
        for col in range((d-1)//2):
            stabilizer_idx = (row * (d-1)//2) + col
            if row == 0:
                H_X[stabilizer_idx, get_qubit_index(0, 2*col + 1)] = 1
                H_X[stabilizer_idx, get_qubit_index(0, 2*(col+1))] = 1
            elif row == d:
                H_X[stabilizer_idx, get_qubit_index(d-1, 2*col)] = 1
                H_X[stabilizer_idx, get_qubit_index(d-1, 2*col + 1)] = 1
            # Odd row
            elif row % 2:
                H_X[stabilizer_idx, get_qubit_index(row-1, 2*col)] = 1
                H_X[stabilizer_idx, get_qubit_index(row-1, 2*col + 1)] = 1
                H_X[stabilizer_idx, get_qubit_index(row, 2*col)] = 1
                H_X[stabilizer_idx, get_qubit_index(row, 2*col + 1)] = 1
            # Even row
            else:
                H_X[stabilizer_idx, get_qubit_index(row - 1, 2*col + 1)] = 1
                H_X[stabilizer_idx, get_qubit_index(row - 1, 2*(col+1))] = 1
                H_X[stabilizer_idx, get_qubit_index(row, 2*col + 1)] = 1
                H_X[stabilizer_idx, get_qubit_index(row, 2*(col+1))] = 1

    return H_X

def surface_code_Z_parity_check_matrix(d):
    """
    Generate the parity check matrix for the Z stabilizers
    of a distance "d" rotated surface code.

    Parameters:
        d (int): Distance of the rotated surface code (must be an odd integer)

    Returns:
        np.ndarray: A binary matrix representing the Z stabilizer parity check matrix.
    """
    if d % 2 == 0:
        raise ValueError("Distance d must be an odd integer.")
    
    n_qubits = d ** 2
    n_stabilizers = ((d - 1) * (d + 1)) // 2  # Number of plaquette stabilizers

    def get_qubit_index(row, col):
        return row * d + col

    H_Z = np.zeros((n_stabilizers, n_qubits), dtype=np.uint8)

    for row in range(d-1):
        for col in range((d+1)//2):
            stabilizer_idx = row*((d+1)//2) + col

            if col == 0 and row % 2 == 0: # left boundary
                H_Z[stabilizer_idx, get_qubit_index(row, 0)] = 1
                H_Z[stabilizer_idx, get_qubit_index(row+1, 0)] = 1
            elif col == ((d+1)//2)-1 and row % 2 == 1: # right boundary
                H_Z[stabilizer_idx, get_qubit_index(row, d-1)] = 1
                H_Z[stabilizer_idx, get_qubit_index(row+1, d-1)] = 1
            elif row % 2 == 0:
                H_Z[stabilizer_idx, get_qubit_index(row, 2*col-1)] = 1
                H_Z[stabilizer_idx, get_qubit_index(row, 2*col)] = 1
                H_Z[stabilizer_idx, get_qubit_index(row+1, 2*col-1)] = 1
                H_Z[stabilizer_idx, get_qubit_index(row+1, 2*col)] = 1
            else:
                H_Z[stabilizer_idx, get_qubit_index(row, 2*col)] = 1
                H_Z[stabilizer_idx, get_qubit_index(row, 2*col+1)] = 1
                H_Z[stabilizer_idx, get_qubit_index(row+1, 2*col)] = 1
                H_Z[stabilizer_idx, get_qubit_index(row+1, 2*col+1)] = 1

    return H_Z

def generate_errors_to_detectors_map(dem: stim.DetectorErrorModel
                                     ) -> dict[int, list[int]]:
    '''
    Generates a mapping from error IDs in a Stim detector error model 
    to a list of the detectors that they flip.

    Arguments:
        dem (stim.DetectorErrorModel): 
            detector error model corresponding to a Stim circuit

    Returns:
        (dict): mapping from errors to flipped detectors.
    '''
    errors_to_detectors = {}

    flat_error_instructions: list[stim.DemInstruction] = [
        instruction
        
        for instruction in dem.flattened()
        if instruction.type == 'error'
    ]

    # Iterate over all error instructions in the DEM, and map them to the list of
    # detectors they flip
    for i, instr in enumerate(flat_error_instructions):
        detectors = [target.val for target in instr.targets_copy() if target.is_relative_detector_id()]

        errors_to_detectors[i] = detectors
    
    return errors_to_detectors

def get_max_length_error_chain(
        error_shot: list[int],
        error_map: dict[int, list[int]]) -> int:
    '''
    Returns the maximum length error chain observed in a shot of a
    Stim circuit. Here, length is measured as the number of edges in the
    error detector model rather than the number of adjacent data qubits that
    had an error. For example, a hook error features errors on two adjacent
    data qubits, but it is represented by a single edge in the detector error
    model, so it would still be a length-1 error chain.

    Arguments:
        error_shot: list of error IDs sampled from the Stim circuit
        error_map: mapping from error IDs to the detectors in the Stim
                   circuit that they flip

    Returns:
        the length of the longest error chain
    '''
    def longest_hyperedge_chain(hyperedges: list):
        '''
            Chains together adjacent hyperedges and
            returns the longest chain amongst those
            generated.

            Parameters:
                hyperedges (list):
                    list of hyperedges to form chains
                    from
        '''
        n = len(hyperedges)
        sets = [set(h) for h in hyperedges]

        # Build intersection graph
        graph = defaultdict(list)
        for i in range(n):
            for j in range(i+1, n):
                if sets[i] & sets[j]:
                    graph[i].append(j)
                    graph[j].append(i)

        visited = set()
        largest_component = []

        # Find connected components
        for i in range(n):
            if i not in visited:
                queue = deque([i])
                visited.add(i)
                component = []

                while queue:
                    u = queue.popleft()
                    component.append(u)
                    for v in graph[u]:
                        if v not in visited:
                            visited.add(v)
                            queue.append(v)

                if len(component) > len(largest_component):
                    largest_component = component

        return largest_component
    
    # Form all chains from the errors in the shot, and find the
    # max length chain
    hyperedges = []
    for error in error_shot:
        # Get detectors flipped by the error
        detectors = error_map[error]
        hyperedges.append(detectors)
    
    # Combine any error mechanisms that share a detector into
    # longer chains and return the longest one
    longest_chain = longest_hyperedge_chain(hyperedges)

    return len(longest_chain)

def get_max_clique(graph: nx.Graph, timeout_s: int = 60):
    '''
        Computes a single maximum-cardinality clique of the graph.

        The maximum clique size is a lower bound on the chromatic number,
        so it is used to seed the color count in `color_graph_smt_with_stats`, and the
        clique itself is used both as a strong `Distinct` constraint and for
        symmetry breaking.

        We deliberately do NOT enumerate all maximal cliques: on a dense
        conflict graph their number is combinatorially explosive (Moon-Moser:
        up to 3^(n/3)), which is a memory/time sink and yields no better
        bound. Instead we solve for the exact maximum clique via networkx's
        branch-and-bound (`nx.max_weight_clique`), which is fast in practice
        even on dense graphs of this size.

        Because maximum clique is NP-hard in the worst case, the exact solve
        is guarded by a wall-clock timeout. If it does not finish in time, we
        fall back to a heuristic maximal clique, which still yields a valid
        (if possibly looser) lower bound and a usable clique.

        Parameters:
            graph (nx.Graph): the graph to find a maximum clique in.
            timeout_s (int): wall-clock budget for the exact solve, in
                             seconds, before falling back to the heuristic.

        Returns:
            (tuple[list, int, bool]): a maximum (or heuristic-maximal) clique
                as a list of nodes, its size, and whether the exact solve
                finished (i.e., whether the clique is provably maximum).
    '''
    if graph.number_of_nodes() == 0:
        return [], 0, True

    def _handler(signum, frame):
        raise TimeoutError()

    # signal-based alarms only work on the main thread; if we are not on it
    # (e.g. called from a worker), run the exact solve without a guard.
    old_handler = None
    try:
        old_handler = signal.signal(signal.SIGALRM, _handler)
        signal.setitimer(signal.ITIMER_REAL, timeout_s)
    except ValueError:
        pass

    try:
        clique, size = nx.max_weight_clique(graph, weight=None)
        return list(clique), size, True
    except TimeoutError:
        # Exact solve exceeded its budget: fall back to a heuristic clique.
        clique = list(nx_approx.max_clique(graph))
        return clique, len(clique), False
    finally:
        if old_handler is not None:
            signal.setitimer(signal.ITIMER_REAL, 0)
            signal.signal(signal.SIGALRM, old_handler)


def get_large_cliques(graph: nx.Graph, num_cliques: int,
                      min_size: int = 3, exclude=None):
    '''
        Finds up to `num_cliques` large cliques in the graph, cheaply and
        without enumerating all maximal cliques.

        A global `Distinct` over a clique gives Z3's all-different theory
        stronger propagation than the equivalent pairwise inequalities, and
        that benefit is concentrated in *large* cliques. This grows one
        clique greedily from each node (adding, at each step, the candidate
        sharing the most neighbors with the current clique), deduplicates,
        and returns the largest results. It is O(n * growth) rather than the
        exponential cost of full maximal-clique enumeration.

        Parameters:
            graph (nx.Graph): the graph to search.
            num_cliques (int): maximum number of cliques to return.
            min_size (int): ignore cliques smaller than this (small cliques
                            add little propagation beyond the edge
                            constraints).
            exclude (iterable | None): a clique to omit from the results
                            (e.g. the maximum clique, which is handled
                            separately via symmetry breaking).

        Returns:
            (list[list]): up to `num_cliques` cliques, each a list of nodes,
                          ordered from largest to smallest.
    '''
    def _grow(seed):
        clique = {seed}
        candidates = set(graph[seed])
        while candidates:
            # Prefer the candidate most connected to the rest of the
            # candidate set: this biases growth toward larger cliques.
            # Deterministic tie-break keeps builds reproducible.
            nxt = max(candidates,
                      key=lambda x: (len(set(graph[x]) & candidates),
                                     graph.degree(x), -x))
            clique.add(nxt)
            candidates &= set(graph[nxt])
        return frozenset(clique)

    exclude = frozenset(exclude) if exclude is not None else None

    seen = set()
    cliques = []
    for v in graph.nodes:
        c = _grow(v)
        if c in seen:
            continue
        seen.add(c)
        cliques.append(c)

    cliques.sort(key=len, reverse=True)

    result = []
    for c in cliques:
        if len(c) < min_size:
            break
        if exclude is not None and c == exclude:
            continue
        result.append(list(c))
        if len(result) >= num_cliques:
            break
    return result

@dataclass
class SmtColoringResult:
    '''
        Outcome of `color_graph_smt_with_stats`, along with the statistics
        needed to evaluate the SMT-based coloring.

        Attributes:
            coloring (dict | None): mapping of colors to lists of nodes, or None
                if no valid coloring was found.
            status (str): "sat" if a valid coloring was found, "timeout" if
                a solver check hit its timeout, "retries_exhausted" if every
                color count tried was unsatisfiable, "unsat" if an unbounded
                search found no coloring at all, or "invalid" if the solver's
                model failed verification.
            lower_bound (int | None): size of the maximum clique found, a lower
                bound on the chromatic number. None if no clique was computed.
            lower_bound_exact (bool | None): whether the clique is provably
                maximum, or a heuristic fallback after the exact solve timed out.
            start_num_colors (int | None): the color count the search started
                from, or None if the number of colors was unbounded.
            symmetry_breaking (str): the symmetry-breaking mode used.
            chain_sound (bool | None): whether the maximum clique's connected
                component has no priority-ordering edges, in which case the
                symmetry-breaking chain cannot exclude every valid coloring.
                None if no chain was used.
            num_retries (int): number of color counts the search moved past
                before it ended: those proven unsatisfiable and, with
                `retry_on_timeout`, those whose check timed out.
            num_timeouts (int): number of solver checks that timed out. If a
                coloring was found after a timeout, fewer colors may suffice.
            clique_time_s (float): wall-clock time spent finding the cliques
                that seed the color count and the clique constraints.
            solver_time_s (float): wall-clock time spent building and checking
                the SMT instances.
            checks (list[dict]): one entry per solver check, recording the
                color count tried, whether the symmetry-breaking chain was
                applied, its result, and the check's runtime.
    '''
    coloring: dict | None
    status: str
    lower_bound: int | None
    lower_bound_exact: bool | None
    start_num_colors: int | None
    symmetry_breaking: str = "verified"
    chain_sound: bool | None = None
    num_retries: int = 0
    num_timeouts: int = 0
    clique_time_s: float = 0.0
    solver_time_s: float = 0.0
    checks: list = field(default_factory=list)

    @property
    def num_colors(self):
        return len(self.coloring) if self.coloring is not None else None

    @property
    def runtime_s(self):
        return self.clique_time_s + self.solver_time_s

# Ways `color_graph_smt_with_stats` can break color symmetry on the maximum
# clique:
#   "chain":    order the clique's equal-priority nodes as the clique search
#               returned them. Can exclude every valid coloring when priority
#               ordering constraints are present, overstating the colors needed.
#   "verified": order them by their position in the priority ordering, and
#               re-check any unsatisfiable result without the chain, unless the
#               chain is provably sound. The default.
#   "none":     no chain; the maximum clique gets a Distinct like other cliques.
SYMMETRY_BREAKING_MODES = ("chain", "verified", "none")

def _priority_aware_chain(graph: nx.Graph, clique: list):
    '''
        Orders a clique for symmetry breaking so that nodes with the longest
        run of primitives that must execute after them come first, and those
        with the longest run that must execute before them come last.

        This makes it more likely that some optimal coloring orders the clique
        this way, but does not guarantee it.

        Parameters:
            graph (nx.Graph): conflict graph whose nodes carry a priority
            clique (list): the clique to order

        Returns:
            (list): the clique's nodes, sorted by priority and then by the
                    heuristic above
    '''
    # Priority-ordering DAG: an edge u -> v if u must take a lower color than v
    dag = nx.DiGraph()
    dag.add_nodes_from(graph.nodes)
    for (u, v) in graph.edges:
        u_priority = graph.nodes[u]["priority"]
        v_priority = graph.nodes[v]["priority"]
        if u_priority < v_priority:
            dag.add_edge(u, v)
        elif v_priority < u_priority:
            dag.add_edge(v, u)

    # Longest ordering chains ending at (up) and starting from (down) each node
    order = list(nx.topological_sort(dag))
    up, down = {}, {}
    for n in order:
        up[n] = 1 + max((up[m] for m in dag.predecessors(n)), default=0)
    for n in reversed(order):
        down[n] = 1 + max((down[m] for m in dag.successors(n)), default=0)

    return sorted(clique, key=lambda n: (graph.nodes[n]["priority"], -down[n], up[n]))

def _chain_is_sound(graph: nx.Graph, clique: list):
    '''
        Whether the symmetry-breaking chain on `clique` is guaranteed to keep
        at least one valid coloring for every color count.

        That holds when no edge in the clique's connected component joins
        nodes of different priority: colors within that component can then be
        permuted freely (other components are unaffected), so any valid
        coloring can be relabeled to order the clique as the chain requires.

        Parameters:
            graph (nx.Graph): conflict graph whose nodes carry a priority
            clique (list): the (non-empty) clique the chain is applied to
    '''
    component = graph.subgraph(nx.node_connected_component(graph, clique[0]))
    return all(graph.nodes[u]["priority"] == graph.nodes[v]["priority"]
               for (u, v) in component.edges)

def color_graph_smt_with_stats(graph: nx.Graph, timeout: int = TEN_MINS_IN_MS,
                               num_distinct_cliques: int = 16,
                               max_tries: int = 10,
                               start_num_colors: int | None = None,
                               clique_constraints: bool = True,
                               symmetry_breaking: str = "verified",
                               clique_timeout_s: int = 60,
                               bounded: bool = True,
                               retry_on_timeout: bool = False) -> SmtColoringResult:
    '''
        Attempts to find an optimal coloring of a graph using
        a lower-bound number of colors derived from the size
        of the largest clique in the graph. Search is performed
        using an SMT solver, with k-clique constraints and
        symmetry breaking added to speed up search.

        Parameters:
            graph (nx.Graph): the graph to be colored.
            timeout (int): timeout for each SMT solver check, in ms.
            num_distinct_cliques (int): number of large cliques (other than
                the maximum clique) to constrain with a global Distinct.
                The maximum clique is handled separately via symmetry
                breaking, so a Distinct on it would be redundant.
            max_tries (int): number of unsatisfiable color counts after which
                the search gives up.
            start_num_colors (int | None): color count to start the search
                from. None starts from the maximum clique size (the default
                behavior); anything else ignores that lower bound, which is
                useful for measuring what the bound saves.
            clique_constraints (bool): whether to add the clique-derived
                Distinct and symmetry-breaking constraints.
            symmetry_breaking (str): how to break color symmetry on the
                maximum clique; one of `SYMMETRY_BREAKING_MODES`.
            clique_timeout_s (int): wall-clock budget for the exact maximum
                clique solve, in seconds.
            bounded (bool): whether to bound the number of colors. If False,
                `start_num_colors` and `max_tries` are ignored and a single
                check is made with no upper limit on color values: any valid
                coloring is a solution, so the one returned need not use the
                minimum number of colors. Useful for measuring what bounding
                the color count costs and buys.
            retry_on_timeout (bool): whether a check that times out moves the
                search on to one more color, as an unsatisfiable check does,
                rather than ending it. A coloring found this way may not use
                the minimum number of colors, since the count that timed out
                was never ruled out. Each such retry counts toward `max_tries`.

        Returns:
            (SmtColoringResult): the coloring, if one was found, and solver
                statistics.
    '''
    if symmetry_breaking not in SYMMETRY_BREAKING_MODES:
        raise ValueError(f"symmetry_breaking must be one of {SYMMETRY_BREAKING_MODES}, "
                         f"got {symmetry_breaking!r}")

    def _is_valid_coloring(graph: nx.Graph, coloring: dict):
        '''
            Given a graph and a candidate coloring, verifies
            whether the coloring is valid for the given graph.

            Parameters:
                graph (nx.Graph): graph on which the coloring is
                                  verified.
                coloring (dict): the coloring to verify

            Returns:
                (bool): True if the coloring is valid on the graph,
                        False otherwise.
        '''
        for (u, v) in graph.edges:
            if coloring[u] == coloring[v]:
                return False
        return True

    # Get a maximum clique to (a) seed the color count with the exact
    # chromatic lower bound and (b) drive symmetry breaking. We avoid
    # enumerating all maximal cliques, which is combinatorially explosive on
    # dense conflict graphs. The clique is not needed if it would be used
    # for neither.
    max_clique, max_clique_size, clique_exact = [], None, None
    distinct_cliques = []
    clique_start = time.perf_counter()
    if (bounded and start_num_colors is None) or clique_constraints:
        max_clique, max_clique_size, clique_exact = get_max_clique(graph, clique_timeout_s)

    # Additionally constrain a bounded number of other large cliques with a
    # global Distinct. Distinct gives Z3's all-different theory stronger
    # propagation than bare pairwise inequalities, and that benefit lives in
    # large cliques. We exclude the maximum clique itself: its coloring is
    # already pinned by the symmetry-breaking chain below, which is strictly
    # stronger than a Distinct, so constraining it twice adds nothing.
    if clique_constraints:
        distinct_cliques = get_large_cliques(graph, num_distinct_cliques,
                                             exclude=max_clique)
    else:
        max_clique = []

    # Symmetry Breaking
    # Pre-color the maximum clique to save time. Clique nodes of differing
    # priority are already ordered by the priority constraints, so only
    # consecutive equal-priority nodes need chaining.
    chain_pairs = []
    if max_clique and symmetry_breaking != "none":
        if symmetry_breaking == "chain":
            first_clique = sorted(max_clique, key=lambda x: graph.nodes[x]["priority"])
        else:
            first_clique = _priority_aware_chain(graph, max_clique)
        chain_pairs = [(a, b) for a, b in zip(first_clique, first_clique[1:])
                       if graph.nodes[a]["priority"] == graph.nodes[b]["priority"]]
    chain_sound = _chain_is_sound(graph, max_clique) if chain_pairs else None

    # The chain only adds constraints, so a coloring found with it is always
    # valid, but "unsatisfiable" may only mean the chain excluded every valid
    # coloring. In "verified" mode such results are re-checked without it.
    recheck_unsat = symmetry_breaking == "verified" and bool(chain_pairs) and not chain_sound

    if not bounded:
        min_num_colors = None
    elif start_num_colors is None:
        min_num_colors = max_clique_size
    else:
        min_num_colors = start_num_colors

    result = SmtColoringResult(coloring=None, status="retries_exhausted",
                               lower_bound=max_clique_size,
                               lower_bound_exact=clique_exact,
                               start_num_colors=min_num_colors,
                               symmetry_breaking=symmetry_breaking,
                               chain_sound=chain_sound,
                               clique_time_s=time.perf_counter() - clique_start)

    solver_start = time.perf_counter()

    # A private Z3 context keeps terms built by earlier calls from being
    # reused here, so each call's runtime is independent of what ran before
    ctx = Context()

    def _check(num_colors: int | None, with_chain: bool):
        '''
            Builds and checks the SMT instance for a `num_colors`-coloring
            (any coloring if `num_colors` is None), with or without the
            symmetry-breaking chain.

            Returns:
                (tuple): the solver's result, the solver, and the mapping from
                         nodes to their color variables
        '''
        # Initialize the Solver with a given timeout
        s = Solver(ctx=ctx)
        s.set("timeout", timeout) # solver timeout in ms

        # Create an integer variable for each node's color
        color_map = {n: Int(f'n{n}', ctx=ctx) for n in graph.nodes}

        # Constraint 1: Every node must be within the color range [1, num_colors]
        for n in graph.nodes:
            s.add(color_map[n] >= 1)
            if num_colors is not None:
                s.add(color_map[n] <= num_colors)

        # Constraint 2: Each pair of neighboring nodes must have different colors
        for (u, v) in graph.edges:
            s.add(color_map[u] != color_map[v])

        # Constraint 3: Ordering -> if two nodes have differing priority, lower priority
        # gets lower color number
        for (u,v) in graph.edges:
            u_data = graph.nodes[u]
            v_data = graph.nodes[v]
            if u_data["priority"] < v_data["priority"]:
                s.add(color_map[u] < color_map[v])
            elif v_data["priority"] < u_data["priority"]:
                s.add(color_map[v] < color_map[u])

        # Large-clique constraints: force all nodes in each large clique to
        # take distinct colors. Subsumed by the pairwise edge constraints
        # above, but a single global Distinct lets Z3's all-different theory
        # apply Hall-interval/pigeonhole propagation the pairwise form only
        # recovers through search. The maximum clique is only here when it
        # is not already pinned by the symmetry-breaking chain.
        for clique in distinct_cliques:
            s.add(Distinct([color_map[node] for node in clique]))

        if with_chain:
            for a, b in chain_pairs:
                s.add(color_map[a] < color_map[b])
        elif symmetry_breaking != "chain" and len(max_clique) > 1:
            s.add(Distinct([color_map[node] for node in max_clique]))

        check_start = time.perf_counter()
        status = s.check()
        result.checks.append({"num_colors": num_colors,
                              "symmetry_breaking": with_chain,
                              "result": str(status),
                              "time_s": time.perf_counter() - check_start})
        return status, s, color_map

    if not bounded:
        # With no upper limit on color values, any coloring satisfying the
        # conflict and priority constraints is a solution, so the solver
        # returns whichever it finds first rather than a minimal one
        print("Checking for a coloring with an unbounded number of colors...", flush=True)
        status, s, color_map = _check(None, with_chain=bool(chain_pairs))

        if status == sat:
            m = s.model()
            values = {n: m.eval(color_map[n], model_completion=True).as_long()
                      for n in graph.nodes}

            # Colors are pipeline stages, so unused color values are dropped
            # while keeping the stages in order
            stage = {v: i + 1 for i, v in enumerate(sorted(set(values.values())))}
            coloring = {c: [] for c in stage.values()}
            for n, v in values.items():
                coloring[stage[v]].append(n)

            if _is_valid_coloring(graph, values):
                print(f"Success: valid coloring using {len(coloring)} found!", flush=True)
                result.coloring = coloring
                result.status = "sat"
            else:
                result.status = "invalid"
        elif status == unknown:
            print("SMT solver timeout triggered. No solution found...", flush=True)
            result.status = "timeout"
            result.num_timeouts = 1
        else:
            result.status = "unsat"

        result.solver_time_s = time.perf_counter() - solver_start
        return result

    status = unsat
    num_tries = 0
    while num_tries < max_tries and (status == unsat
                                     or (status == unknown and retry_on_timeout)):
        # Solve
        print(f"Checking for {min_num_colors}-coloring...", flush=True)
        status, s, color_map = _check(min_num_colors, with_chain=bool(chain_pairs))

        if status == unsat and recheck_unsat:
            print("Unsatisfiable with symmetry breaking; re-checking without it...", flush=True)
            status, s, color_map = _check(min_num_colors, with_chain=False)

        if status == unknown:
            result.status = "timeout"
            result.num_timeouts += 1
            if retry_on_timeout:
                print(f"SMT solver timeout triggered. Retrying with "
                      f"{min_num_colors + 1} colors...", flush=True)
                min_num_colors += 1
                num_tries += 1
            else:
                print("SMT solver timeout triggered. No solution found...", flush=True)
        elif status == sat:
            m = s.model()

            # Extract results into a dictionary
            coloring = {c: [] for c in range(1, min_num_colors+1)}
            inverse_coloring = {}
            for n in graph.nodes:
                coloring[m[color_map[n]].as_long()].append(n)
                inverse_coloring[n] = m[color_map[n]].as_long()

            if _is_valid_coloring(graph, inverse_coloring):
                print(f"Success: valid coloring using {min_num_colors} found!", flush=True)
                result.coloring = coloring
                result.status = "sat"
            else:
                result.status = "invalid"
        elif status == unsat:
            print(f"Unsatisfiable: No {min_num_colors}-coloring exists.", flush=True)
            # Overwrites any earlier "timeout", so the status describes how
            # the search ended
            result.status = "retries_exhausted"
            min_num_colors += 1
            num_tries += 1

    result.num_retries = num_tries
    result.solver_time_s = time.perf_counter() - solver_start
    return result

@dataclass
class GreedyColoringResult:
    '''
        Outcome of `color_graph_greedy_with_stats`.

        Attributes:
            coloring (dict): mapping from colors to graph nodes, from the
                best performing strategy.
            strategy (tuple[str, bool]): the best performing strategy and
                whether it used color interchange.
            num_colors_by_strategy (dict[str, int]): colors used by every
                strategy tried, keyed by strategy name ("+interchange" is
                appended for strategies using color interchange).
            runtime_s_by_strategy (dict[str, float]): wall-clock time each
                strategy took, keyed like `num_colors_by_strategy`.
    '''
    coloring: dict
    strategy: tuple
    num_colors_by_strategy: dict
    runtime_s_by_strategy: dict

    @property
    def num_colors(self):
        return len(self.coloring)

    @property
    def runtime_s(self):
        '''Time to try every strategy, as a pipeline build does.'''
        return sum(self.runtime_s_by_strategy.values())

def color_graph_greedy_with_stats(graph: nx.Graph) -> GreedyColoringResult:
    '''
        Performs a greedy coloring of a graph using
        multiple strategies from the `networkx` package.

        Parameters:
            graph (nx.Graph): graph to be greedily colored.

        Returns:
            (GreedyColoringResult): the best coloring found, and the number of
                colors used by and runtime of every strategy.
    '''
    min_colors = None
    min_strategy = (None, None)
    min_coloring = {}
    num_colors_by_strategy = {}
    runtime_s_by_strategy = {}

    # Try all available strategies as well as color interchanging
    for strat in ["DSATUR", "largest_first", "smallest_last",
                  "independent_set", "connected_sequential_bfs",
                  "connected_sequential_dfs", "connected_sequential"]:
        for i in [False, True]:
            if i and (strat in ["DSATUR", "independent_set"]):
                continue
            else:
                start = time.perf_counter()
                result = nx.coloring.greedy_color(graph, strategy=strat, interchange=i)
                coloring = {}
                for n in result.keys():
                    coloring.setdefault(result[n], []).append(n)
                runtime_s = time.perf_counter() - start

                name = strat + ("+interchange" if i else "")
                num_colors = len(coloring.keys())
                num_colors_by_strategy[name] = num_colors
                runtime_s_by_strategy[name] = runtime_s
                if min_colors is None or num_colors < min_colors:
                    min_colors = num_colors
                    min_strategy = (strat, i)
                    min_coloring = coloring

    print(f"Best performing strategy {min_strategy} found {min_colors} colors!", flush=True)

    return GreedyColoringResult(min_coloring, min_strategy, num_colors_by_strategy,
                                runtime_s_by_strategy)

def color_graph_greedy(graph: nx.Graph):
    '''
        Performs a greedy coloring of a graph using
        multiple strategies from the `networkx` package.

        Parameters:
            graph (nx.Graph): graph to be greedily colored.

        Returns:
            (dict): mapping from colors to graph nodes.
    '''
    return color_graph_greedy_with_stats(graph).coloring
