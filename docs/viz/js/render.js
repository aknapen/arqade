/*
    SVG renderers for the three views of a predecoder netlist. Each returns
    { svg, axes, caption }: a complete, self-contained SVG document (styles
    included, with light-theme fallbacks), the positions of its stage columns
    and wires (L0 and L1, for the page's rulers), and its title and notes.

    With `labels: false` the stage header, wire names, legend and notes are
    left out of the figure, for the page, which draws them in rulers and a
    caption that keep their size when zooming. Exports keep them in.

      renderL0: register-transfer view. One wire per syndrome bit and
                observable, flowing between stage registers, with the datapath
                around the pipeline
      renderL1: primitives. Syndrome wires pass through the primitives that
                check them; each stage's observable updates sit at its end
      renderL2: gates of one stage. AND trees, clearing XORs, window enables
                and per-observable XOR trees; multi-input gates expand on click

    Interactive elements carry data attributes the page uses for hover and
    click handling:
      data-p="3 7"   primitive ids      data-stage="4"     stage index
      data-row="c5"  wire name          data-gate="..."    expandable gate
      data-expand="4-9"                 a run of collapsed stages
*/
(function () {
    'use strict';
    const A = globalThis.ArqViz = globalThis.ArqViz || {};

    // Categorical slots (light, dark), in the validated order. Known classes
    // take fixed slots, in pipeline order, so neighbouring stages differ;
    // other class names take the remaining slots in order of appearance.
    const PALETTE = [
        ['#257de0', '#338ced'], ['#f47230', '#e76624'], ['#00b894', '#00a888'],
        ['#f2a600', '#d28e05'], ['#ee7fac', '#e24d8b'], ['#008a17', '#0aac23'],
        ['#6a4ce2', '#9887ef'], ['#ec4647', '#eb6263'],
    ];
    const OTHER_COLOR = ['#8a8a8a', '#7a7a7a'];
    const KNOWN_CLASSES = ['time_like', 'bulk_space_like', 'spacetime_like', 'hook_like', 'subset'];

    function classSlots(classes) {
        const slots = new Map();
        let next = KNOWN_CLASSES.length;
        for (const c of classes) {
            const known = KNOWN_CLASSES.indexOf(c);
            if (known >= 0) slots.set(c, known);
            else slots.set(c, next < PALETTE.length ? next++ : -1);
        }
        return slots;
    }

    const esc = (s) => String(s).replace(/[&<>"']/g, ch => ({
        '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[ch]));
    const f = (x) => Number.isInteger(x) ? String(x) : x.toFixed(1);

    function style(slots) {
        let css = `
text{font-family:system-ui,-apple-system,"Segoe UI",sans-serif;font-size:12px;fill:var(--ink,#191919)}
.t2{fill:var(--ink2,#666666)}
.small{font-size:10.5px}
.title{font-size:14px;font-weight:600}
.bg{fill:var(--surface,#ffffff)}
.wire{stroke:var(--wire,#c2c2c2);stroke-width:1;pointer-events:none}
.owire{stroke:var(--ink2,#666666);stroke-width:1.25;pointer-events:none}
.reg{fill:var(--reg,#e7e7e7);stroke:var(--ink2,#666666);stroke-width:1;pointer-events:none}
.box{fill:var(--surface,#ffffff);stroke:var(--ink2,#666666);stroke-width:1}
.bus{stroke:var(--ink2,#666666);stroke-width:3;fill:none;stroke-linejoin:round}
.ln{stroke:var(--ink2,#666666);stroke-width:1.2;fill:none}
.lnk{stroke:var(--ink,#191919);stroke-width:1.2;fill:none}
.gate{fill:var(--surface,#ffffff);stroke:var(--ink,#191919);stroke-width:1.3}
.dot{fill:var(--ink,#191919)}
.xo{fill:var(--surface,#ffffff);stroke:var(--ink,#191919);stroke-width:1.2}
.hit{fill:transparent}
.stagehit:hover{fill:var(--hover,rgba(11,11,11,0.04))}
.fire{stroke:var(--ink,#191919);stroke-width:1;stroke-dasharray:3 2;fill:none;visibility:hidden;pointer-events:none}
.showfire .fire,.fire.hl{visibility:visible}
.dim .hlable:not(.hl){opacity:.12}
.hl.wire{stroke:var(--ink,#191919);stroke-width:2}
.off{opacity:.22}
.click{cursor:pointer}
.expand:hover{stroke-width:2.2}
.collapsed{fill:var(--collapsed,#ededed);stroke:var(--ink2,#666666);stroke-width:0.6;stroke-dasharray:2 2}
.collapsed:hover{fill:var(--collapsedhover,#dcdcdc)}
`;
        const rule = (i, light) =>
            `.kf${i}{fill:var(--k${i},${light})}.ks${i}{stroke:var(--k${i},${light})}`;
        PALETTE.forEach(([light], i) => { css += rule(i, light) + '\n'; });
        css += `.kfx{fill:var(--kx,${OTHER_COLOR[0]})}.ksx{stroke:var(--kx,${OTHER_COLOR[0]})}\n`;
        return css;
    }

    function kc(slots, cls) {
        const s = slots.get(cls);
        return s === undefined || s < 0 ? 'x' : String(s);
    }

    function svgDoc(width, height, body, slots, extraClass = '') {
        return `<svg xmlns="http://www.w3.org/2000/svg" class="arqviz ${extraClass}" ` +
               `width="${f(width)}" height="${f(height)}" viewBox="0 0 ${f(width)} ${f(height)}">` +
               `<defs><style>${style(slots)}</style>` +
               `<marker id="arr" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="9" markerHeight="9" ` +
               `markerUnits="userSpaceOnUse" orient="auto-start-reverse"><path d="M0,0 L8,4 L0,8 z" style="fill:var(--ink2,#666666)"/></marker>` +
               `</defs><rect class="bg" x="0" y="0" width="${f(width)}" height="${f(height)}"/>` +
               body + '</svg>';
    }

    // ---- Shapes ----------------------------------------------------------

    const line = (x1, y1, x2, y2, cls = 'ln', extra = '') =>
        `<line class="${cls}" x1="${f(x1)}" y1="${f(y1)}" x2="${f(x2)}" y2="${f(y2)}"${extra}/>`;
    const path = (d, cls = 'ln', extra = '') => `<path class="${cls}" d="${d}"${extra}/>`;
    const rect = (x, y, w, h, cls = 'box', extra = '') =>
        `<rect class="${cls}" x="${f(x)}" y="${f(y)}" width="${f(w)}" height="${f(h)}"${extra}/>`;
    const txt = (x, y, s, cls = '', anchor = 'start', extra = '') =>
        `<text class="${cls}" x="${f(x)}" y="${f(y)}" text-anchor="${anchor}"${extra}>${esc(s)}</text>`;
    const circle = (x, y, r, cls, extra = '') =>
        `<circle class="${cls}" cx="${f(x)}" cy="${f(y)}" r="${f(r)}"${extra}/>`;

    // Gate symbols, pointing right, with their bounding box at (x, y, w, h)
    function andShape(x, y, w, h, extra = '', cls = 'gate') {
        const rx = Math.min(w * 0.6, h / 2);
        return path(`M${f(x)},${f(y)} H${f(x + w - rx)} A${f(rx)},${f(h / 2)} 0 0 1 ${f(x + w - rx)},${f(y + h)} ` +
                    `H${f(x)} Z`, cls, extra);
    }
    function orShape(x, y, w, h, extra = '', cls = 'gate') {
        return path(`M${f(x)},${f(y)} Q${f(x + w * 0.55)},${f(y)} ${f(x + w)},${f(y + h / 2)} ` +
                    `Q${f(x + w * 0.55)},${f(y + h)} ${f(x)},${f(y + h)} ` +
                    `Q${f(x + w * 0.3)},${f(y + h / 2)} ${f(x)},${f(y)} Z`, cls, extra);
    }
    function xorShape(x, y, w, h, extra = '', cls = 'gate') {
        return orShape(x + 4, y, w - 4, h, extra, cls) +
               path(`M${f(x)},${f(y)} Q${f(x + (w - 4) * 0.3)},${f(y + h / 2)} ${f(x)},${f(y + h)}`, 'lnk',
                    ' style="fill:none"');
    }
    function muxShape(x, y, w, h) {
        const s = Math.min(w * 0.7, h / 4);
        return path(`M${f(x)},${f(y)} L${f(x + w)},${f(y + s)} L${f(x + w)},${f(y + h - s)} L${f(x)},${f(y + h)} Z`, 'gate');
    }
    // An XOR "target" (circle with a plus), the symbol for toggling a bit
    function oplus(x, y, r, extra = '') {
        return `<g class="hlable click"${extra}>${circle(x, y, r, 'xo')}` +
               line(x - r, y, x + r, y, 'lnk') + line(x, y - r, x, y + r, 'lnk') + '</g>';
    }
    // Width label on a bus: a short slash and the bit count
    function busWidth(x, y, n) {
        return line(x - 4, y + 5, x + 4, y - 5, 'lnk') + txt(x + 5, y - 5, String(n), 'small t2');
    }
    function box(x, y, w, h, lines, extra = '') {
        let s = rect(x, y, w, h, 'box', extra);
        const lh = 13, y0 = y + h / 2 - (lines.length - 1) * lh / 2 + 4;
        lines.forEach((l, i) => { s += txt(x + w / 2, y0 + i * lh, l, i ? 'small t2' : '', 'middle'); });
        return s;
    }

    // ---- Rows and stage columns shared by the L0 and L1 views -------------

    const RH = 14;          // wire pitch
    const BLOCK_GAP = 18;   // between the prev, curr and observable blocks
    const REGW = 8;         // stage register width
    const COLLAPSED_W = 16; // a run of collapsed stages

    function rows(nl, order, top) {
        const N = nl.N, K = nl.K;
        const rank = new Array(N);
        order.forEach((slot, r) => { rank[slot] = r; });
        const yPrev = (s) => top + RH / 2 + rank[s] * RH;
        const yCurr = (s) => top + N * RH + BLOCK_GAP + RH / 2 + rank[s] * RH;
        const yObs = (k) => top + 2 * N * RH + 2 * BLOCK_GAP + RH / 2 + k * RH;
        const list = [];
        for (const [prefix, y] of [['p', yPrev], ['c', yCurr]]) {
            order.forEach((slot, r) => list.push({ y: y(slot), name: prefix + slot, rank: r }));
        }
        for (let k = 0; k < K; k++) list.push({ y: yObs(k), name: 'o' + k, rank: k });
        return {
            top,
            bottom: top + 2 * N * RH + 2 * BLOCK_GAP + K * RH,
            yPrev, yCurr, yObs,
            yWin: (w) => w < N ? yPrev(w) : yCurr(w - N),
            // Row index (gaps ignored), for packing primitives into columns
            rowOfWin: (w) => w < N ? rank[w] : N + rank[w - N],
            list,
            blocks: [
                { name: 'prev', label: 'prev round', y0: top, y1: top + N * RH, n: N },
                { name: 'curr', label: 'curr round', y0: top + N * RH + BLOCK_GAP,
                  y1: top + 2 * N * RH + BLOCK_GAP, n: N },
                { name: 'obs', label: 'observables', y0: top + 2 * N * RH + 2 * BLOCK_GAP,
                  y1: top + 2 * N * RH + 2 * BLOCK_GAP + K * RH, n: K },
            ],
        };
    }

    /*
        Horizontal layout of the stages from x0: a register, then each stage
        (or run of collapsed stages, merged into one narrow block), then a
        register after each. `span[i]` is stage i's x range; collapsed stages
        share their block.
    */
    function layoutStages(nl, widthOf, collapsed, x0) {
        const S = nl.stages.length;
        const items = [];
        const regXs = [x0];
        let x = x0 + REGW;
        for (let i = 0; i < S;) {
            if (collapsed.has(i)) {
                const stages = [];
                while (i < S && collapsed.has(i)) stages.push(i++);
                items.push({ kind: 'group', stages, x, w: COLLAPSED_W });
                x += COLLAPSED_W;
            } else {
                const w = widthOf(i);
                items.push({ kind: 'stage', i, stages: [i], x, w });
                x += w;
                i++;
            }
            regXs.push(x);
            x += REGW;
        }
        const span = new Array(S);
        for (const it of items) {
            const d = it.w / it.stages.length;
            it.stages.forEach((s, j) => { span[s] = { x0: it.x + j * d, x1: it.x + (j + 1) * d }; });
        }
        return { items, regXs, end: x, span };
    }

    // What the page draws in its rulers (and an export draws in the figure)
    function stageAxes(nl, L, R) {
        const cols = L.items.map(it => {
            const a = it.stages[0], b = it.stages[it.stages.length - 1];
            return {
                x0: it.x, x1: it.x + it.w, stages: it.stages, collapsed: it.kind === 'group',
                label: a === b ? String(a + 1) : `${a + 1}–${b + 1}`,
            };
        });
        const bands = [];
        nl.stages.forEach((st, i) => {
            const last = bands[bands.length - 1];
            if (last && last.cls === st.cls) { last.x1 = L.span[i].x1; last.stages.push(i); }
            else bands.push({ cls: st.cls, x0: L.span[i].x0, x1: L.span[i].x1, stages: [i] });
        });
        const subset = nl.numSubsetStages > 0
            ? { x0: L.span[nl.firstSubsetStage].x0, x1: L.span[nl.stages.length - 1].x1 } : null;
        return { cols, bands, subset, rows: R.list, blocks: R.blocks.filter(b => b.n) };
    }

    // Wires from x0 to x1, with their names right-aligned at labelX if labelled
    function drawWires(R, labelX, x0, x1, labels) {
        let s = '';
        for (const r of R.list) {
            const obs = r.name[0] === 'o';
            if (labels) s += txt(labelX, r.y + 3, r.name, obs ? 'small hlable' : 'small t2 hlable', 'end', ` data-row="${r.name}"`);
            s += line(x0, r.y, x1, r.y, obs ? 'owire hlable' : 'wire hlable', ` data-row="${r.name}"`);
        }
        return s;
    }

    function drawRegisters(xs, R) {
        let s = '';
        for (const x of xs) {
            s += rect(x, R.top - 6, REGW, R.bottom - R.top + 12, 'reg');
            s += path(`M${f(x)},${f(R.bottom + 1)} L${f(x + 4)},${f(R.bottom + 6)} L${f(x + 8)},${f(R.bottom + 1)}`, 'ln');
        }
        return s;
    }

    // Runs of collapsed stages: a shaded block the wires pass over
    function drawCollapsed(L, R) {
        let s = '';
        for (const it of L.items) {
            if (it.kind !== 'group') continue;
            const a = it.stages[0], b = it.stages[it.stages.length - 1];
            s += rect(it.x, R.top - 6, it.w, R.bottom - R.top + 12, 'collapsed click',
                      ` data-expand="${a}-${b}"`);
        }
        return s;
    }

    function drawStageHits(L, R) {
        let s = '';
        for (const it of L.items) {
            if (it.kind === 'stage') {
                s += rect(it.x, R.top - 6, it.w, R.bottom - R.top + 12, 'hit stagehit click', ` data-stage="${it.i}"`);
            }
        }
        return s;
    }

    // Class bands, stage numbers and the subset-pass bracket, for exports
    function drawStageHeader(axes, slots, yBand, yNum, ySubset) {
        let s = '';
        for (const b of axes.bands) {
            s += rect(b.x0, yBand, b.x1 - b.x0, 6, `kf${kc(slots, b.cls)}`, ' style="stroke:none"');
            const label = b.cls.replace(/_/g, ' ');
            if (b.x1 - b.x0 > label.length * 5.6 + 4) s += txt(b.x0 + 1, yBand - 4, label, 'small');
        }
        let lastEnd = -Infinity;
        for (const c of axes.cols) {
            const cx = (c.x0 + c.x1) / 2, w = c.label.length * 5.5;
            if (cx - w / 2 < lastEnd + 3) continue;
            s += txt(cx, yNum, c.label, 'small t2', 'middle');
            lastEnd = cx + w / 2;
        }
        if (axes.subset) {
            const { x0, x1 } = axes.subset;
            s += path(`M${f(x0)},${f(ySubset + 6)} V${f(ySubset)} H${f(x1)} V${f(ySubset + 6)}`, 'ln');
            s += txt((x0 + x1) / 2, ySubset - 4, 'rerun in the subset pass', 'small t2', 'middle');
        }
        return s;
    }

    function drawLegend(nl, slots, x, y) {
        let s = '';
        let cx = x;
        for (const cls of nl.classes) {
            s += rect(cx, y - 8, 10, 10, `kf${kc(slots, cls)}`, ' style="stroke:none" rx="2"');
            const label = cls.replace(/_/g, ' ');
            s += txt(cx + 14, y + 1, label);
            cx += 14 + label.length * 6.2 + 16;
        }
        return { svg: s, width: cx - x };
    }

    function primAttrs(p, windowClass) {
        return ` data-p="${p.id}"` + (A.isEnabled(p, windowClass) ? '' : ' data-off="1"');
    }
    const offClass = (p, windowClass) => A.isEnabled(p, windowClass) ? '' : ' off';

    // A tri-state buffer: passes its input only while its enable (top) is 1
    function bufferShape(x, y, w, h) {
        return path(`M${f(x)},${f(y)} L${f(x + w)},${f(y + h / 2)} L${f(x)},${f(y + h)} Z`, 'gate');
    }

    /*
        Options shared by renderL0 and renderL1:
            order: wire order (A.wireOrder); windowClass: dim primitives not
            run in this window class (null: none); collapsed: Set of stage
            indices drawn collapsed; labels: draw the stage header, wire
            names, legend and notes inside the figure (for exports; the page
            draws them in rulers that keep their size when zooming)

        Each returns { svg, axes, caption }: the figure, the positions of its
        stages and wires (for the page's rulers), and its title and notes.
    */

    // ---- L0: register-transfer view --------------------------------------

    function renderL0(nl, opts = {}) {
        const slots = classSlots(nl.classes);
        const order = opts.order || A.wireOrder(nl, 'slot');
        const wc = opts.windowClass ?? null;
        const labels = opts.labels !== false;
        const collapsed = opts.collapsed || new Set();

        const yLoop = 22, ySubset = 52, yBand = 72, yNum = 92;
        const R = rows(nl, order, labels ? 108 : 52);
        const busX = 300;                  // left bus rippers
        const labelX = busX + 34;
        const wireX0 = busX + (labels ? 38 : 12);
        const SW = 30;
        const L = layoutStages(nl, () => SW, collapsed, wireX0 + 14);
        const wireX1 = L.end + 16;
        const rBus = wireX1;               // right bus rippers
        const axes = stageAxes(nl, L, R);

        const [bPrev, bCurr, bObs] = R.blocks;
        const mid = (b) => (b.y0 + b.y1) / 2;
        let body = '';

        body += drawStageHits(L, R);
        body += drawCollapsed(L, R);
        if (labels) body += drawStageHeader(axes, slots, yBand, yNum, ySubset);
        body += drawWires(R, labelX, wireX0, wireX1, labels);
        body += drawRegisters(L.regXs, R);

        // Bits each primitive checks, and the observables each stage flips
        for (const it of L.items) {
            if (it.kind !== 'stage') continue;
            const i = it.i, st = nl.stages[i];
            const cx = it.x + it.w / 2;
            for (const p of st.primitives) {
                const k = kc(slots, p.cls);
                for (const inp of p.inputs) {
                    body += circle(cx, R.yWin(inp.w), 3.6, `kf${k} hlable pb click${offClass(p, wc)}`,
                                   primAttrs(p, wc) + ` data-stage="${i}"`);
                }
            }
            for (const [obs, fires] of st.metrics.obsFires) {
                body += oplus(cx, R.yObs(obs), 4.2,
                              ` data-p="${fires.map(p => p.id).join(' ')}" data-stage="${i}" data-obsupd="${obs}"`);
            }
        }

        // Bus rippers on both sides of the wire blocks
        for (const b of R.blocks) {
            if (!b.n) continue;
            body += line(busX, b.y0 + 2, busX, b.y1 - 2, 'bus');
            body += line(rBus, b.y0 + 2, rBus, b.y1 - 2, 'bus');
            body += txt(busX + 3, b.y0 - 4, b.label, 'small t2', 'end');
        }

        // Left: the inputs of a window
        const prevBox = { x: 170, y: mid(bPrev) - 20, w: 92, h: 40 };
        body += box(prevBox.x, prevBox.y, prevBox.w, prevBox.h, ['prev register', `${nl.N} bits`]);
        body += line(prevBox.x + prevBox.w, mid(bPrev), busX, mid(bPrev), 'bus');
        body += busWidth(busX - 18, mid(bPrev), nl.N);

        const roundBox = { x: 20, y: mid(bCurr) - 30, w: 108, h: 40 };
        body += box(roundBox.x, roundBox.y, roundBox.w, roundBox.h, ['syndrome round t', 'from the QEC cycle']);
        const muxX = 236, muxY = mid(bCurr) - 26, muxH = 52;
        body += muxShape(muxX, muxY, 18, muxH);
        body += txt(muxX + 4, muxY + 16, '0', 'small t2') + txt(muxX + 4, muxY + 42, '1', 'small t2');
        const inY0 = muxY + 13, inY1 = muxY + 39;
        body += line(roundBox.x + roundBox.w, inY0, muxX, inY0, 'bus');
        body += txt(muxX - 14, inY1 + 4, '0', '', 'end') + line(muxX - 10, inY1, muxX, inY1, 'bus');
        body += line(muxX + 9, muxY + muxH - 3, muxX + 9, muxY + muxH + 26, 'ln');
        body += txt(muxX + 9, muxY + muxH + 36, 'subset pass', 'small t2', 'middle');
        body += line(muxX + 18, mid(bCurr), busX, mid(bCurr), 'bus');
        body += busWidth(busX - 18, mid(bCurr), nl.N);

        if (nl.K) {
            body += box(236, mid(bObs) - 12, 30, 24, ['0']);
            body += line(266, mid(bObs), busX, mid(bObs), 'bus');
            body += busWidth(busX - 18, mid(bObs), nl.K);
        }

        // Right: the residual decides whether the shot is complex
        const orX = rBus + 40, orW = 30, orH = 30;
        body += line(rBus, mid(bPrev), orX + 4, mid(bPrev), 'bus');
        body += busWidth(rBus + 16, mid(bPrev), nl.N);
        body += orShape(orX, mid(bPrev) - orH / 2, orW, orH);
        body += txt(orX + orW / 2, mid(bPrev) - orH / 2 - 5, 'OR', 'small t2', 'middle');
        const cplx = { x: orX + orW + 26, y: mid(bPrev) - 22, w: 118, h: 44 };
        body += line(orX + orW, mid(bPrev), cplx.x, mid(bPrev), 'ln', ' marker-end="url(#arr)"');
        body += box(cplx.x, cplx.y, cplx.w, cplx.h, ['complex flag', 'residual ≠ 0 in any', 'window of the shot']);

        // Cleaned curr round feeds back as the next window's prev round
        const fbX = rBus + 18;
        body += path(`M${f(rBus)},${f(mid(bCurr))} H${f(fbX)} V${yLoop} H${f(prevBox.x + prevBox.w / 2)} ` +
                     `V${f(prevBox.y)}`, 'bus', ' marker-end="url(#arr)"');
        body += txt((prevBox.x + rBus) / 2, yLoop - 6,
                    'curr round after the last stage becomes the prev round of the next window',
                    'small t2', 'middle');

        // Observable flips accumulate over the windows of a shot
        const outY = mid(bObs);
        const accX = cplx.x, accW = cplx.w;
        if (nl.K) {
            const xorX = rBus + 40;
            body += path(`M${f(rBus)},${f(mid(bObs))} H${f(xorX - 14)} V${f(mid(bObs) - 7)} H${f(xorX + 5)}`, 'bus');
            body += busWidth(rBus + 12, mid(bObs), nl.K);
            body += xorShape(xorX, mid(bObs) - 16, 32, 32);
            body += line(xorX + 32, mid(bObs), accX, mid(bObs), 'ln', ' marker-end="url(#arr)"');
            body += box(accX, mid(bObs) - 22, accW, 44, ['predecoder flips', 'XOR over windows', `${nl.K} bit${nl.K > 1 ? 's' : ''}`]);
            body += path(`M${f(accX + accW / 2)},${f(mid(bObs) + 22)} V${f(mid(bObs) + 34)} H${f(xorX - 8)} ` +
                         `V${f(mid(bObs) + 6)} H${f(xorX + 5)}`, 'ln');
        }

        // Bottom: the original syndromes are held, unmodified, and go to the
        // main decoder only once the complex flag is known, and only if set
        const yRaw = R.bottom + 40;
        const rawY = yRaw + 18;
        const tapX = 152;
        body += circle(tapX, inY0, 3, 'dot');
        body += path(`M${tapX},${f(inY0)} V${f(rawY)} H170`, 'bus');
        body += box(170, yRaw, 150, 36, ['syndrome buffer', 'every round, unmodified']);
        const gateX = cplx.x + cplx.w + 24;          // forwarding gate, right of the flag
        body += line(320, rawY, gateX, rawY, 'bus');
        body += txt((320 + rBus) / 2, rawY - 7, 'original syndromes, held until the complex flag is known',
                    'small t2', 'middle');
        body += bufferShape(gateX, rawY - 14, 26, 28);
        body += txt(gateX + 13, rawY + 28, 'forward', 'small t2', 'middle');
        body += txt(gateX + 13, rawY + 39, 'if complex', 'small t2', 'middle');
        const enX = gateX + 10;
        const decX = gateX + 50, decW = 112;
        body += line(gateX + 26, rawY, decX, rawY, 'bus', ' marker-end="url(#arr)"');
        body += box(decX, yRaw, decW, 36, ['main decoder', 'complex shots only']);

        // Output mux: the predecoder's flips, or the decoder's if complex
        const omX = decX + decW + 34, omY = Math.min(outY, mid(bCurr)) - 10;
        const omH = Math.max(60, rawY - omY + 14);
        body += muxShape(omX, omY, 20, omH);
        body += txt(omX + 4, omY + 18, '0', 'small t2');
        body += txt(omX + 4, omY + omH - 10, '1', 'small t2');
        if (nl.K) body += path(`M${f(accX + accW)},${f(outY)} H${f(omX - 14)} V${f(omY + 14)} H${f(omX)}`, 'ln');
        body += path(`M${f(decX + decW)},${f(rawY)} H${f(omX - 24)} V${f(omY + omH - 14)} H${f(omX)}`, 'ln');
        // The complex flag selects the output and enables the forwarding
        body += path(`M${f(cplx.x + cplx.w)},${f(mid(bPrev))} H${f(omX + 10)} V${f(omY + 3)}`, 'ln',
                     ' marker-end="url(#arr)"');
        body += circle(enX, mid(bPrev), 2.6, 'dot');
        body += path(`M${f(enX)},${f(mid(bPrev))} V${f(rawY - 9)}`, 'ln', ' marker-end="url(#arr)"');
        body += txt(omX + 14, mid(bPrev) - 5, 'select', 'small t2');
        const outX = omX + 20;
        body += line(outX, omY + omH / 2, outX + 34, omY + omH / 2, 'bus', ' marker-end="url(#arr)"');
        body += txt(outX + 4, omY + omH / 2 + 18, 'logical observable', 'small t2');
        body += txt(outX + 4, omY + omH / 2 + 29, 'correction', 'small t2');

        let width = outX + 130;
        let height = yRaw + 56;
        if (labels) {
            const legend = drawLegend(nl, slots, 20, height + 6);
            body += legend.svg;
            width = Math.max(width, legend.width + 40);
            height += 22;
        }
        return {
            svg: svgDoc(width, height, body, slots),
            axes,
            caption: { legend: true, notes: [] },
        };
    }

    // ---- L1: primitives ---------------------------------------------------

    // Greedy interval packing (optimal for intervals): sorted by start, each
    // primitive takes the first column whose last occupant ends above it
    function packColumns(prims, rowOf) {
        const spans = prims.map(p => {
            const rs = p.inputs.map(x => rowOf(x.w));
            return { p, lo: Math.min(...rs), hi: Math.max(...rs) };
        }).sort((a, b) => a.lo - b.lo || a.hi - b.hi);
        const ends = [];
        const col = new Map();
        for (const sp of spans) {
            let c = ends.findIndex(e => e < sp.lo);
            if (c < 0) { c = ends.length; ends.push(sp.hi); } else ends[c] = sp.hi;
            col.set(sp.p.id, c);
        }
        return { col, numCols: Math.max(ends.length, 1) };
    }

    function renderL1(nl, opts = {}) {
        const slots = classSlots(nl.classes);
        const order = opts.order || A.wireOrder(nl, 'slot');
        const wc = opts.windowClass ?? null;
        const labels = opts.labels !== false;
        const collapsed = opts.collapsed || new Set();

        const ySubset = 30, yBand = 50, yNum = 70;
        const R = rows(nl, order, labels ? 86 : 16);
        const labelX = 44, wireX0 = labels ? 50 : 8;
        const COLW = 13, PAD = 9, OBSW = 16;

        const packs = nl.stages.map(st => packColumns(st.primitives, R.rowOfWin));
        const widths = nl.stages.map((st, i) =>
            packs[i].numCols * COLW + 2 * PAD + (st.metrics.obsFires.size ? OBSW : 0));
        const L = layoutStages(nl, (i) => widths[i], collapsed, wireX0 + 12);
        const wireX1 = L.end + 12;
        const axes = stageAxes(nl, L, R);

        let body = '';
        body += drawStageHits(L, R);
        body += drawCollapsed(L, R);
        if (labels) body += drawStageHeader(axes, slots, yBand, yNum, ySubset);
        body += drawWires(R, labelX, wireX0, wireX1, labels);
        body += drawRegisters(L.regXs, R);

        for (const it of L.items) {
            if (it.kind !== 'stage') continue;
            const i = it.i, st = nl.stages[i];
            const { col } = packs[i];
            const obsX = it.x + it.w - PAD / 2 - OBSW / 2;
            for (const p of st.primitives) {
                const k = kc(slots, p.cls);
                const x = it.x + PAD + col.get(p.id) * COLW + COLW / 2;
                const ys = p.inputs.map(inp => R.yWin(inp.w));
                const yLo = Math.min(...ys), yHi = Math.max(...ys);
                const attrs = primAttrs(p, wc) + ` data-stage="${i}"`;
                let g = `<g class="hlable pb click${offClass(p, wc)}"${attrs}>`;
                if (yHi > yLo) g += line(x, yLo, x, yHi, `ks${k}`, ' style="stroke-width:2.5"');
                for (const y of ys) {
                    g += rect(x - 4, y - 4.5, 8, 9, `kf${k}`, ' rx="1.5" style="stroke:var(--ink,#191919);stroke-width:0.6"');
                }
                // A wider transparent target, so thin spines are easy to hover
                g += rect(x - 5, yLo - 5, 10, yHi - yLo + 10, 'hit');
                g += '</g>';
                body += g;
                // Lines to the observables each primitive flips (shown when selected or toggled on)
                for (const obs of p.obs) {
                    body += path(`M${f(x)},${f(yHi)} L${f(obsX)},${f(R.yObs(obs))}`, 'fire hlable', ` data-p="${p.id}" data-fo="${obs}"`);
                }
            }
            for (const [obs, fires] of st.metrics.obsFires) {
                body += oplus(obsX, R.yObs(obs), 4.6,
                              ` data-p="${fires.map(p => p.id).join(' ')}" data-stage="${i}" data-obsupd="${obs}"`);
            }
        }

        const note = 'Each primitive fires when all the bits it checks are 1; it then clears those bits and ' +
                     'toggles the observables it flips (⊕, at the end of its stage).';
        let width = wireX1 + 20, height = R.bottom + 24;
        if (labels) {
            const legend = drawLegend(nl, slots, 20, R.bottom + 46);
            body += legend.svg;
            body += txt(20, R.bottom + 66, note, 'small t2');
            width = Math.max(width, legend.width + 40, 760);
            height = R.bottom + 80;
        }
        return {
            svg: svgDoc(width, height, body, slots),
            axes,
            caption: { legend: true, notes: [note + ' Click a primitive to see the observables it toggles, or an ' +
                                              'observable to see the primitives that toggle it.'] },
        };
    }

    // ---- L2: gates of one stage -------------------------------------------

    /*
        A balanced tree of 2-input gates over inputs at the given heights,
        starting at x. Returns the SVG, the output height and the right edge.
    */
    function gateTree(kind, ys, x, attrs, cls) {
        const GW = 24, GH = 16, COL = 40;
        let level = ys.map(y => ({ y, x }));
        let s = '';
        let col = 0;
        while (level.length > 1) {
            const gx = x + 10 + col * COL;
            const next = [];
            for (let i = 0; i + 1 < level.length; i += 2) {
                const a = level[i], b = level[i + 1];
                const gy = (a.y + b.y) / 2;
                const ia = gy - 4, ib = gy + 4;
                s += path(`M${f(a.x)},${f(a.y)} H${f(gx - 6)} V${f(ia)} H${f(gx + 2)}`, 'lnk');
                s += path(`M${f(b.x)},${f(b.y)} H${f(gx - 6)} V${f(ib)} H${f(gx + 2)}`, 'lnk');
                s += kind === 'and' ? andShape(gx, gy - GH / 2, GW, GH, attrs, cls)
                                    : xorShape(gx - 2, gy - GH / 2, GW + 2, GH, attrs, cls);
                next.push({ y: gy, x: gx + GW });
            }
            if (level.length % 2) next.push(level[level.length - 1]);
            level = next;
            col++;
        }
        return { svg: s, y: level[0].y, x: level[0].x };
    }

    function renderL2(nl, opts = {}) {
        const slots = classSlots(nl.classes);
        const wc = opts.windowClass ?? null;
        const expanded = opts.expanded || new Set();
        const si = Math.min(Math.max(opts.stage || 0, 0), nl.stages.length - 1);
        const st = nl.stages[si];
        const m = st.metrics;

        const RHI = 22;         // input row pitch
        const AH = 11;          // AND input pitch
        const REG_IN = 40, PIN_X = 52, LINE_X0 = 76;
        const labels = opts.labels !== false;
        const top = labels ? 96 : 24;

        // Lay out each primitive's block: its input rows, then its AND gate
        const blocks = [];
        let y = top;
        let maxAndRight = 0;
        for (const p of st.primitives) {
            const W = p.inputs.length;
            const rowsY = p.inputs.map((_, i) => y + 18 + i * RHI + RHI / 2);
            const andTop = y + 18 + W * RHI + 6;
            const andYs = p.inputs.map((_, i) => andTop + i * AH + AH / 2);
            const tapX = (i) => LINE_X0 + 24 + (W - 1 - i) * 7;
            const andX = LINE_X0 + 24 + W * 7 + 12;
            const isExp = expanded.has(`and:${p.id}`);
            const depth = A.ceilLog2(W);
            const andW = W <= 1 ? 0 : isExp ? 10 + depth * 40 : 34;
            const enW = p.masked ? 44 : 0;
            const right = andX + andW + enW;
            maxAndRight = Math.max(maxAndRight, right);
            const height = 18 + W * RHI + 6 + Math.max(W * AH, 14) + 18;
            blocks.push({ p, y, rowsY, andTop, andYs, tapX, andX, andW, enW, isExp, depth, height });
            y += height;
        }
        const busX = maxAndRight + 26;
        const xorX = busX + 18;
        const outX = xorX + 30;
        const netX = outX + 24;          // fire net labels
        const anyFlips = st.primitives.some(p => p.obs.length);
        const OUT_PIN = anyFlips ? netX + 130 : outX + 40;
        const REG_OUT = OUT_PIN + 36;

        let body = '';
        const title = `Stage ${si + 1} of ${nl.stages.length} · ${st.cls.replace(/_/g, ' ')}` +
                      (st.isSubset ? ' · rerun in the subset pass' : '');
        const sub = `${m.numPrimitives} primitives · ${m.and2} AND2 · ${m.xorClear + m.xorObs} XOR2 ` +
                    `(${m.xorClear} clearing, ${m.xorObs} observable) · logic depth ${m.depth}`;
        const untouched = 2 * nl.N - m.bitsRead;
        const notes = [`${untouched} of ${2 * nl.N} syndrome bits and ${nl.K - m.obsFires.size} of ${nl.K} ` +
                       'observables pass through this stage unchanged (not drawn).',
                       'Click a multi-input gate to expand it into 2-input gates.'];
        if (labels) {
            body += txt(20, 24, title, 'title');
            body += txt(20, 42, sub, 't2');
            body += txt(20, 58, notes[0], 'small t2');
            body += txt(20, 72, notes[1], 'small t2');
        }

        for (const b of blocks) {
            const { p } = b;
            const k = kc(slots, p.cls);
            const W = p.inputs.length;
            const attrs = primAttrs(p, wc) + ` data-stage="${si}"`;
            let g = `<g class="hlable pb click${offClass(p, wc)}"${attrs}>`;
            g += rect(14, b.y + 4, 6, b.height - 12, `kf${k}`, ' style="stroke:none" rx="2"');
            const flips = p.obs.length ? ` · flips ${p.obs.map(o => 'o' + o).join(', ')}` : '';
            const win = p.masked ? ` · windows ≡ ${p.enabled.join(', ')} (mod ${nl.period})` : '';
            g += txt(PIN_X, b.y + 13, `#${p.id} ${p.cls.replace(/_/g, ' ')} · ${W} input${W > 1 ? 's' : ''}${flips}${win}`, 'small t2');

            // Input rows: pin, line to the clearing XOR, XOR, output pin
            p.inputs.forEach((inp, i) => {
                const yy = b.rowsY[i];
                const name = A.bitName(nl, inp.w);
                g += txt(PIN_X, yy + 3, name, 'small', 'start', ` data-row="${name}"`);
                g += line(LINE_X0, yy, xorX + 3, yy, 'lnk');
                g += xorShape(xorX, yy - 4, 24, 16);
                g += line(xorX + 24, yy + 4, OUT_PIN - 4, yy + 4, 'lnk');
                g += txt(OUT_PIN, yy + 7, name + "'", 'small', 'start', ` data-row="${name}"`);
            });

            // Taps down to the AND inputs
            p.inputs.forEach((_, i) => {
                const tx = b.tapX(i);
                g += circle(tx, b.rowsY[i], 2.2, 'dot');
                g += path(`M${f(tx)},${f(b.rowsY[i])} V${f(b.andYs[i])} H${f(W > 1 ? b.andX : b.andX)}`, 'lnk');
            });

            // The AND (collapsed symbol or 2-input tree), then the enable
            let fireX, fireY;
            if (W === 1) {
                fireX = b.andX; fireY = b.andYs[0];
            } else if (b.isExp) {
                const t = gateTree('and', b.andYs, b.andX, ` data-gate="and:${p.id}"`, 'gate click expand');
                g += t.svg;
                fireX = t.x; fireY = t.y;
                g += txt(b.andX + 4, b.andYs[W - 1] + 16, `${W - 1} AND2, depth ${b.depth} (click to collapse)`,
                         'small t2 click', 'start', ` data-gate="and:${p.id}"`);
            } else {
                const gh = Math.max(W * AH, 14);
                g += andShape(b.andX, b.andTop, b.andW, gh, ` data-gate="and:${p.id}"`, 'gate click expand');
                g += txt(b.andX + 10, b.andTop + gh / 2 + 4, '&', 'click', 'middle', ` data-gate="and:${p.id}"`);
                g += txt(b.andX, b.andTop + gh + 11, `depth ${b.depth}`, 'small t2');
                fireX = b.andX + b.andW; fireY = b.andTop + gh / 2;
            }
            if (p.masked) {
                const ex = fireX + 18;
                g += path(`M${f(fireX)},${f(fireY)} H${f(ex - 6)} V${f(fireY - 5)} H${f(ex + 2)}`, 'lnk');
                g += andShape(ex, fireY - 10, 22, 20);
                g += path(`M${f(ex - 6)},${f(fireY + 22)} V${f(fireY + 5)} H${f(ex + 2)}`, 'lnk');
                g += txt(ex - 6, fireY + 32, 'en', 'small t2', 'middle');
                fireX = ex + 22;
            }

            // The fire signal: up the fire bus into every clearing XOR
            g += line(fireX, fireY, busX, fireY, 'lnk');
            g += path(`M${f(busX)},${f(fireY)} V${f(b.rowsY[0] + 8)}`, 'lnk');
            p.inputs.forEach((_, i) => {
                const yy = b.rowsY[i] + 8;
                if (i < W - 1 || fireY !== yy) g += circle(busX, yy, 2.2, 'dot');
                g += line(busX, yy, xorX + 3, yy, 'lnk');
            });
            if (p.obs.length) {
                g += circle(busX, fireY, 2.2, 'dot');
                g += line(busX, fireY, netX, fireY, 'lnk');
                g += txt(netX + 3, fireY + 3, `f${p.id} → ${p.obs.map(o => 'o' + o).join(', ')}`, 'small');
            }
            g += '</g>';
            body += g;
        }

        // Observable updates: o_k' = o_k XOR the fires of the primitives that flip k
        y += 10;
        if (m.obsFires.size) {
            body += txt(PIN_X, y + 12, 'observable updates', 'small t2');
            y += 22;
        }
        const obsList = [...m.obsFires.keys()].sort((a, b) => a - b);
        for (const obs of obsList) {
            const fires = m.obsFires.get(obs);
            const n = fires.length + 1;
            const ys = Array.from({ length: n }, (_, i) => y + i * AH + AH / 2);
            const gid = `xor:${si}:${obs}`;
            const isExp = expanded.has(gid);
            const gx = busX - 40;
            let g = `<g class="hlable click" data-p="${fires.map(p => p.id).join(' ')}" data-obsupd="${obs}" data-stage="${si}">`;
            g += txt(PIN_X, ys[0] + 3, 'o' + obs, 'small', 'start', ` data-row="o${obs}"`);
            g += line(LINE_X0, ys[0], gx, ys[0], 'lnk');
            fires.forEach((p, i) => {
                g += txt(gx - 52, ys[i + 1] + 3, `f${p.id}`, 'small', 'end', ` data-p="${p.id}"`);
                g += line(gx - 48, ys[i + 1], gx, ys[i + 1], 'lnk');
            });
            let oy, ox;
            if (n > 2 && isExp) {
                const t = gateTree('xor', ys, gx, ` data-gate="${gid}"`, 'gate click expand');
                g += t.svg;
                ox = t.x; oy = t.y;
            } else {
                const gh = Math.max(n * AH, 16);
                const extra = n > 2 ? ` data-gate="${gid}"` : '';
                g += xorShape(gx, y, 34, gh, extra, n > 2 ? 'gate click expand' : 'gate');
                ox = gx + 34; oy = y + gh / 2;
            }
            g += line(ox, oy, OUT_PIN - 4, oy, 'lnk');
            g += txt(OUT_PIN, oy + 3, `o${obs}'`, 'small', 'start', ` data-row="o${obs}"`);
            g += '</g>';
            body += g;
            y += Math.max(n * AH, 16) + 14;
        }

        // Stage input and output registers
        const regTop = top - 4, regBot = y + 4;
        body += rect(REG_IN, regTop, 8, regBot - regTop, 'reg') + txt(REG_IN + 4, regTop - 6, `R${si}`, 'small t2', 'middle');
        body += rect(REG_OUT, regTop, 8, regBot - regTop, 'reg') + txt(REG_OUT + 4, regTop - 6, `R${si + 1}`, 'small t2', 'middle');

        return {
            svg: svgDoc(Math.max(REG_OUT + 40, labels ? 640 : 0), y + 24, body, slots),
            axes: null,
            caption: { title, sub, notes },
        };
    }

    // ---- Descriptions for the info panel (HTML) ---------------------------

    function describePrimitive(nl, id) {
        const p = nl.primitives[id];
        if (!p) return '';
        const bits = p.inputs.map(x => A.bitName(nl, x.w)).join(' ');
        const obs = p.obs.length ? p.obs.map(o => 'o' + o).join(' ') : 'none';
        const win = p.enabled === null ? 'every window'
            : p.enabled.length === nl.period ? 'every window'
            : `windows ≡ ${p.enabled.join(', ')} (mod ${nl.period})`;
        return `<h3>Primitive #${p.id}</h3><dl>` +
            `<dt>Stage</dt><dd>${p.stage + 1}</dd>` +
            `<dt>Class</dt><dd>${esc(p.cls)}</dd>` +
            `<dt>Checks</dt><dd>${esc(bits)} (${p.inputs.length})</dd>` +
            `<dt>Flips</dt><dd>${esc(obs)}</dd>` +
            `<dt>Runs in</dt><dd>${esc(win)}</dd>` +
            `<dt>AND depth</dt><dd>${p.andDepth}</dd></dl>`;
    }

    function describeStage(nl, i) {
        const st = nl.stages[i];
        if (!st) return '';
        const m = st.metrics;
        return `<h3>Stage ${i + 1} of ${nl.stages.length}</h3><dl>` +
            `<dt>Class</dt><dd>${esc(st.cls)}${st.isSubset ? ' (rerun in the subset pass)' : ''}</dd>` +
            `<dt>Primitives</dt><dd>${m.numPrimitives}</dd>` +
            `<dt>Bits read</dt><dd>${m.bitsRead} of ${2 * nl.N}</dd>` +
            `<dt>Observables</dt><dd>${m.obsFires.size} of ${nl.K} updated</dd>` +
            `<dt>Gates</dt><dd>${m.and2} AND2, ${m.xorClear + m.xorObs} XOR2</dd>` +
            `<dt>Logic depth</dt><dd>${m.depth}</dd></dl>` +
            `<p class="hint">Double-click to open its gates.</p>`;
    }

    function plural(n, word) { return `${n} ${word}${n === 1 ? '' : 's'}`; }

    function describeWire(nl, name) {
        const kind = name[0], idx = Number(name.slice(1));
        if (kind === 'o') {
            const stages = nl.stages.filter(st => st.metrics.obsFires.has(idx)).length;
            const prims = nl.primitives.filter(p => p.obs.includes(idx)).length;
            return `<h3>Observable o${idx}</h3><dl><dt>Flipped by</dt><dd>${plural(prims, 'primitive')} in ${plural(stages, 'stage')}</dd></dl>`;
        }
        const w = (kind === 'c' ? nl.N : 0) + idx;
        const prims = nl.primitives.filter(p => p.inputs.some(x => x.w === w));
        const stages = new Set(prims.map(p => p.stage)).size;
        return `<h3>${kind === 'c' ? 'Curr' : 'Prev'} round, slot ${idx}</h3><dl>` +
            `<dt>Checked by</dt><dd>${plural(prims.length, 'primitive')} in ${plural(stages, 'stage')}</dd></dl>`;
    }

    function summary(nl) {
        const tot = nl.stages.reduce((a, st) => {
            a.and2 += st.metrics.and2; a.xor += st.metrics.xorClear + st.metrics.xorObs;
            a.depth += st.metrics.depth; return a;
        }, { and2: 0, xor: 0, depth: 0 });
        return { ...tot, stages: nl.stages.length, primitives: nl.primitives.length };
    }

    A.renderL0 = renderL0;
    A.renderL1 = renderL1;
    A.renderL2 = renderL2;
    A.describePrimitive = describePrimitive;
    A.describeStage = describeStage;
    A.describeWire = describeWire;
    A.summary = summary;
    A.classSlots = classSlots;
    A.classSlot = kc;
    A.PALETTE = PALETTE;
})();
