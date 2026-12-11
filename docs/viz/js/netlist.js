/*
    The hardware model of a pipelined Arqade predecoder, built from a build's
    `primitives.json` (its pipeline, and its window masks if it has them).

    Each decode window holds 2N syndrome bits, [prev round | curr round], and
    K observable bits. Window position w = N * round + slot, exactly as
    `primitive_buffer_positions` and the stage tables in arqade/gpu/tables.py
    lay them out. A stage evaluates every primitive in it at once:

        fire_i  = AND of the syndrome bits primitive i checks
                  (AND the window-class enable, if the build has window masks)
        s'[w]   = s[w] XOR fire_i               for each bit w primitive i checks
        o'[k]   = o[k] XOR (XOR of fire_i over the primitives that flip k)

    Primitives in a stage never share a syndrome bit, so every bit is cleared by
    at most one primitive; bits no primitive checks pass straight through.
*/
(function () {
    'use strict';
    const A = globalThis.ArqViz = globalThis.ArqViz || {};

    const SUBSET_CLASS = 'subset';

    class PipelineFormatError extends Error {}

    function isPrimitive(x) {
        return x && typeof x === 'object' && Array.isArray(x.syndromes) &&
               Array.isArray(x.observables) && typeof x._class === 'string';
    }

    /*
        The pipeline and window masks of a parsed primitives.json (see
        arqade/build_files.py): each primitive is stored once, and the stages
        and masks refer to it by index.

        Returns { pipeline, masks }, in the form buildNetlist takes.
    */
    function pipelineFromBuildFile(data) {
        if (!data || typeof data !== 'object' || !Array.isArray(data.primitives)) {
            throw new PipelineFormatError('this is not a primitives.json: it lists no primitives');
        }
        if (data.format !== 1) {
            throw new PipelineFormatError(`primitives.json format ${data.format} is not one this ` +
                                          'viewer reads (1)');
        }
        if (!Array.isArray(data.pipeline)) {
            throw new PipelineFormatError('this build has no pipeline (it was built without -p)');
        }
        const prims = data.primitives.map(p => ({
            syndromes: p.syndromes, observables: p.observables, _class: p.class, priority: p.priority,
        }));
        const pipeline = data.pipeline.map(stage => stage.map(i => {
            if (!(i in prims)) throw new PipelineFormatError(`a stage refers to primitive ${i}, ` +
                                                             'which the file does not hold');
            return prims[i];
        }));
        const masks = data.window_masks
            ? { period: data.window_masks.period, classes: data.window_masks.classes }
            : null;
        return { pipeline, masks };
    }

    // Window masks key primitives by (syndromes, observables, class); a
    // canonical string lets the two be compared regardless of set order
    function primitiveKey(syndromes, observables, cls) {
        const s = syndromes.map(([r, i]) => `${r}:${i}`).sort().join(',');
        const o = [...observables].map(Number).sort((a, b) => a - b).join(',');
        return `${s}|${o}|${cls}`;
    }

    function ceilLog2(n) {
        return n <= 1 ? 0 : Math.ceil(Math.log2(n));
    }

    /*
        Parameters:
            pipeline: the stages, each a list of primitives { syndromes,
                      observables, _class, priority } (pipelineFromBuildFile)
            masks: { period, classes } (classes parallel to the pipeline), or null
            options: { N, K } to override the syndromes per round and the
                     number of observables (both are otherwise inferred from
                     the highest index any primitive uses)

        Returns the netlist (see the fields at the end of this function).
    */
    function buildNetlist(pipeline, masks, options = {}) {
        if (!Array.isArray(pipeline) || !pipeline.every(Array.isArray)) {
            throw new PipelineFormatError('this is not a pipeline: expected a list of stages');
        }
        if (pipeline.some(stage => !stage.every(isPrimitive))) {
            throw new PipelineFormatError('this is not a pipeline: a stage holds something ' +
                                          'other than predecoding primitives');
        }

        let maxSlot = -1, maxObs = -1;
        for (const stage of pipeline) {
            for (const p of stage) {
                for (const [r, i] of p.syndromes) {
                    if (r !== 0 && r !== 1) {
                        throw new PipelineFormatError(`a primitive checks round ${r}; expected window ` +
                                                      `rounds 0 (prev) and 1 (curr)`);
                    }
                    maxSlot = Math.max(maxSlot, i);
                }
                for (const k of p.observables) maxObs = Math.max(maxObs, k);
            }
        }
        const inferredN = maxSlot + 1, inferredK = maxObs + 1;
        const N = Math.max(options.N || 0, inferredN);
        const K = Math.max(options.K || 0, inferredK);

        // Window masks: the classes (window index mod period) each primitive runs in
        let period = 1, enabledLists = null, maskWarning = null;
        if (masks) {
            const get = (k) => masks instanceof Map ? masks.get(k) : masks[k];
            period = Number(get('period')) || 1;
            const classes = get('classes'), keys = get('keys');
            const shapeOk = Array.isArray(classes) && classes.length === pipeline.length &&
                            classes.every((c, s) => Array.isArray(c) && c.length === pipeline[s].length);
            let keysOk = shapeOk;
            if (shapeOk && Array.isArray(keys)) {
                keysOk = pipeline.every((stage, s) => stage.every((p, i) => {
                    const [ks, ko, kc] = keys[s][i];
                    return primitiveKey(ks, ko, kc) === primitiveKey(p.syndromes, p.observables, p._class);
                }));
            }
            if (keysOk) {
                enabledLists = classes;
            } else {
                period = 1;
                maskWarning = 'the window masks do not match this pipeline (built from a different ' +
                              'pipeline?), so they were ignored';
            }
        }

        const primitives = [];
        const stages = pipeline.map((stage, s) => {
            const prims = stage.map((p, i) => {
                const inputs = p.syndromes
                    .map(([r, slot]) => ({ round: r, slot, w: r * N + slot }))
                    .sort((a, b) => a.w - b.w);
                const obs = [...p.observables].map(Number).sort((a, b) => a - b);
                const enabled = enabledLists ? enabledLists[s][i].map(Number) : null;
                const prim = {
                    id: primitives.length,
                    stage: s,
                    index: i,
                    cls: String(p._class),
                    priority: p.priority ?? 0,
                    inputs,
                    obs,
                    enabled,
                    masked: enabled !== null && period > 1 && enabled.length < period,
                };
                prim.andDepth = ceilLog2(inputs.length) + (prim.masked ? 1 : 0);
                primitives.push(prim);
                return prim;
            });
            const kinds = [...new Set(prims.map(p => p.cls))];
            return {
                index: s,
                primitives: prims,
                cls: kinds.length === 1 ? kinds[0] : (kinds.length ? 'mixed' : 'empty'),
                isSubset: prims.length > 0 && prims.every(p => p.cls === SUBSET_CLASS),
            };
        });

        // Subset stages are the trailing block of all-subset stages; the
        // subset pass reruns them once after the last round
        let numSubset = 0;
        for (let s = stages.length - 1; s >= 0 && stages[s].isSubset; s--) numSubset++;
        const firstSubsetStage = stages.length - numSubset;
        const strayedSubset = stages.slice(0, firstSubsetStage).some(st => st.isSubset);

        for (const st of stages) st.metrics = stageMetrics(st);

        // Classes in order of first appearance along the pipeline
        const classes = [];
        for (const p of primitives) if (!classes.includes(p.cls)) classes.push(p.cls);

        const warnings = [];
        if (maskWarning) warnings.push(maskWarning);
        if (strayedSubset) warnings.push('this pipeline has subset stages outside its trailing block; ' +
                                         'rebuild it with arqade-build-predecoder -p');

        return {
            N, K, inferredN, inferredK,
            period,
            hasMasks: enabledLists !== null,
            stages,
            primitives,
            classes,
            firstSubsetStage,
            numSubsetStages: numSubset,
            warnings,
        };
    }

    /*
        Gate counts and logic depth of one stage, counting 2-input gates:
          - fire_i: an AND tree of W-1 AND2 gates (none for W = 1), plus one
            AND2 for the window-class enable when the primitive is masked
          - clearing: one XOR2 per checked syndrome bit
          - observables: for observable k, flipped by f primitives, an XOR
            tree of f XOR2 gates (f-1 to combine the fires, 1 to apply them)
        Depth counts gate levels from the stage's input register.
    */
    function stageMetrics(stage) {
        let and2 = 0, xorClear = 0, xorObs = 0, synDepth = 0;
        const obsFires = new Map();
        for (const p of stage.primitives) {
            const W = p.inputs.length;
            and2 += Math.max(W - 1, 0) + (p.masked ? 1 : 0);
            xorClear += W;
            synDepth = Math.max(synDepth, p.andDepth + 1);
            for (const k of p.obs) {
                if (!obsFires.has(k)) obsFires.set(k, []);
                obsFires.get(k).push(p);
            }
        }
        let obsDepth = 0;
        for (const fires of obsFires.values()) {
            xorObs += fires.length;
            const arrive = Math.max(...fires.map(p => p.andDepth));
            obsDepth = Math.max(obsDepth, arrive + ceilLog2(fires.length + 1));
        }
        const read = new Set();
        for (const p of stage.primitives) for (const inp of p.inputs) read.add(inp.w);
        return {
            numPrimitives: stage.primitives.length,
            and2, xorClear, xorObs,
            depth: Math.max(synDepth, obsDepth),
            bitsRead: read.size,
            obsFires,
        };
    }

    /*
        The order syndrome slots are drawn in (the same in the prev and curr
        blocks), as a list of slots from top to bottom.
          "slot":    slot index order
          "cluster": Cuthill-McKee over slots that share a primitive, which
                     keeps each primitive's bits close together
    */
    function wireOrder(netlist, mode) {
        const N = netlist.N;
        const identity = Array.from({ length: N }, (_, i) => i);
        if (mode !== 'cluster') return identity;

        const adj = Array.from({ length: N }, () => new Set());
        for (const p of netlist.primitives) {
            const slots = [...new Set(p.inputs.map(x => x.slot))];
            for (const a of slots) for (const b of slots) if (a !== b) adj[a].add(b);
        }
        const degree = adj.map(s => s.size);
        const seen = new Array(N).fill(false);
        const order = [];
        const byDegree = identity.slice().sort((a, b) => degree[a] - degree[b] || a - b);
        for (const start of byDegree) {
            if (seen[start]) continue;
            seen[start] = true;
            const queue = [start];
            while (queue.length) {
                const v = queue.shift();
                order.push(v);
                const next = [...adj[v]].filter(u => !seen[u])
                    .sort((a, b) => degree[a] - degree[b] || a - b);
                for (const u of next) { seen[u] = true; queue.push(u); }
            }
        }
        return order;
    }

    // Short names for window positions and observables
    function bitName(netlist, w) {
        return w < netlist.N ? `p${w}` : `c${w - netlist.N}`;
    }

    function isEnabled(prim, windowClass) {
        return windowClass === null || windowClass === undefined || prim.enabled === null ||
               prim.enabled.includes(windowClass);
    }

    A.PipelineFormatError = PipelineFormatError;
    A.SUBSET_CLASS = SUBSET_CLASS;
    A.buildNetlist = buildNetlist;
    A.pipelineFromBuildFile = pipelineFromBuildFile;
    A.wireOrder = wireOrder;
    A.bitName = bitName;
    A.isEnabled = isEnabled;
    A.ceilLog2 = ceilLog2;
})();
