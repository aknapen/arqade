/*
    The page: loading a build's primitives.json (a file, a build folder, drag
    and drop, or ?build=URL), the toolbar, pan and zoom, hover highlighting,
    search and SVG export. Everything runs in the browser; nothing is uploaded.
*/
(function () {
    'use strict';
    const A = globalThis.ArqViz;
    const $ = (id) => document.getElementById(id);
    // The file of a build the page reads (arqade/build_files.py)
    const BUILD_FILE = 'primitives.json';

    const state = {
        sources: new Map(),     // instance name -> { file }: its primitives.json, as a File or URL
        serverBuilds: null,     // the builds serve.py lists, when it serves the page
        github: null,           // { repo, ref } when the builds are read from GitHub
        instance: null,
        pipeline: null,
        masks: null,
        nl: null,
        view: 'L0',
        stage: 0,
        expanded: new Set(),
        windowClass: null,
        wireMode: 'slot',
        showFire: false,
        svg: '',
        axes: null,             // stage and wire positions, for the rulers
        collapsed: new Set(),   // stages drawn collapsed (Registers and Primitives views)
        anchorStage: null,      // the last stage clicked in the ruler, for shift-click ranges
        pinned: null,           // the selection (see `select`), kept highlighted until cleared
        focusPrim: null,        // primitive to centre on after opening the gate view
    };

    // Viewport, in SVG user units
    let vp = { x: 0, y: 0, w: 1, h: 1 };
    let natural = { w: 1, h: 1 };

    // ---- Status and errors -------------------------------------------------

    function setStatus(msg, isError = false) {
        const el = $('status');
        el.textContent = msg;
        el.classList.toggle('error', isError);
    }

    // ---- Loading -------------------------------------------------------------

    const baseName = (path) => path.split('/').pop();
    // The folder a file sits in, with its parent when there is one, e.g.
    // "surface_code/[[25,1,5]]"
    const parentName = (path) => {
        const parts = path.split('/');
        return parts.slice(Math.max(0, parts.length - 3), parts.length - 1).join('/');
    };

    // Groups files by their folder: one entry per built instance
    function collect(files) {
        const found = new Map();
        for (const file of files) {
            const path = file.webkitRelativePath || file.relPath || file.name;
            const name = baseName(path);
            if (name !== BUILD_FILE) continue;
            found.set(parentName(path) || 'selected build', { file });
        }
        return found;
    }

    async function openFiles(files) {
        files = Array.from(files);
        state.github = null;
        let found = collect(files);
        // A picked file with another name: use it if it holds primitives
        if (!found.size && files.length) {
            for (const file of files) {
                try {
                    if (Array.isArray(JSON.parse(await readText(file)).primitives)) {
                        found = new Map([[file.name.replace(/\.json$/, ''), { file }]]);
                        break;
                    }
                } catch (e) { /* reported below if nothing usable is found */ }
            }
        }
        if (!found.size) {
            setStatus(`No ${BUILD_FILE} found. Pick a built instance folder (e.g. ` +
                      `arqade/codes/surface_code/[[25,1,5]]) or its ${BUILD_FILE}.`, true);
            return;
        }
        setSources(found);
        await selectInstance(state.sources.keys().next().value);
    }

    /*
        Build names end in their code parameters, e.g. surface_code/[[25,1,5]].
        The list is ordered by code name (the rest of the name, A to Z), then
        distance, then n, then k. Names without [[n,k,d]] go last in their code.
    */
    function buildKey(name) {
        const m = name.match(/^(.*?)\/?\[\[(\d+),(\d+)(?:,(\d+))?\]\][^/]*$/);
        if (!m) return { code: name.toLowerCase(), d: Infinity, n: Infinity, k: Infinity };
        return { code: m[1].toLowerCase(), d: m[4] === undefined ? Infinity : Number(m[4]),
                 n: Number(m[2]), k: Number(m[3]) };
    }

    function compareBuilds(a, b) {
        const x = buildKey(a), y = buildKey(b);
        if (x.code !== y.code) return x.code < y.code ? -1 : 1;
        return (x.d - y.d) || (x.n - y.n) || (x.k - y.k) || (a < b ? -1 : a > b ? 1 : 0);
    }

    // Fills the instance list. With a placeholder, nothing is selected yet.
    function setSources(sources, placeholder = null) {
        sources = new Map([...sources].sort(([a], [b]) => compareBuilds(a, b)));
        state.sources = sources;
        const sel = $('instance');
        sel.innerHTML = '';
        if (placeholder) {
            const opt = document.createElement('option');
            opt.value = ''; opt.textContent = placeholder; opt.disabled = true; opt.selected = true;
            sel.appendChild(opt);
        }
        for (const name of sources.keys()) {
            const opt = document.createElement('option');
            opt.value = name; opt.textContent = name;
            sel.appendChild(opt);
        }
        sel.hidden = !placeholder && sources.size < 2;
    }

    /*
        When the page is served by serve.py, lists the builds on the machine
        serving it, so pipelines on a remote server can be opened from a
        browser elsewhere. Returns whether the page is served that way.
    */
    async function loadServerBuilds() {
        if (!/^https?:$/.test(location.protocol)) return false;
        let data;
        try {
            const r = await fetch('api/builds', { cache: 'no-store' });
            if (r.status === 403) {
                // serve.py restarted since this page was opened: new token
                setStatus('serve.py refused the request: open the URL it printed when it ' +
                          'started (ending in ?token=…), as each start makes a new token.', true);
                return true;
            }
            if (!r.ok || !(r.headers.get('content-type') || '').includes('json')) return false;
            data = await r.json();
        } catch (e) {
            return false;
        }
        state.serverBuilds = data.builds;
        const roots = data.roots.join(', ');
        if (!data.builds.length) {
            setStatus(`serve.py found no ${BUILD_FILE} under ${roots}.`, true);
            return true;
        }
        setSources(new Map(data.builds.map(b => [b.name, { file: b.file }])),
                   `Builds on the server (${data.builds.length})…`);
        const empty = $('canvas').querySelector('.empty');
        if (empty) {
            empty.innerHTML = '<p><strong>Pick a build from the list at the top</strong></p>' +
                `<p>${data.builds.length} builds found under <code>${roots.replace(/[&<>]/g, '')}</code>. ` +
                'Builds made while serve.py runs appear after a reload.</p>';
        }
        setStatus(`${data.builds.length} builds found under ${roots}.`);
        return true;
    }

    // A drop that brought no files, but a path (e.g. from VS Code's explorer):
    // open the server build whose folder it names
    function openDroppedPath(text) {
        if (!state.serverBuilds || !text) return false;
        const tail = (path) => path.replace(/\/[^/]+\.(json|stim)$/, '').replace(/\/+$/, '')
                                   .split('/').filter(Boolean);
        for (const raw of text.split(/\r?\n/).map(t => t.trim()).filter(t => t && !t.startsWith('#'))) {
            let path = raw;
            try { path = decodeURIComponent(new URL(raw).pathname); } catch (e) { /* a plain path */ }
            const want = tail(path);
            // The build sharing the longest trailing run of folder names (the
            // server gives only the root folder's name and the path below it)
            let best = null, bestLen = 1;
            for (const b of state.serverBuilds) {
                const have = tail(b.folder);
                let n = 0;
                while (n < want.length && n < have.length &&
                       want[want.length - 1 - n] === have[have.length - 1 - n]) n++;
                if (n > bestLen) { best = b; bestLen = n; }
            }
            if (best) {
                $('instance').value = best.name;
                selectInstance(best.name);
                return true;
            }
        }
        return false;
    }

    // File.text() where available, FileReader otherwise
    function readText(file) {
        if (typeof file.text === 'function') return file.text();
        return new Promise((resolve, reject) => {
            const reader = new FileReader();
            reader.onload = () => resolve(reader.result);
            reader.onerror = () => reject(reader.error);
            reader.readAsText(file);
        });
    }

    // A File, or the URL of a primitives.json on the serving machine, parsed
    async function readSource(src) {
        if (typeof src === 'string') {
            const r = await fetch(src, { cache: 'no-store' });
            if (r.status === 403) throw new Error('the server wants its access token again: open the URL serve.py printed (ending in ?token=…)');
            if (!r.ok) throw new Error(`HTTP ${r.status}`);
            return r.json();
        }
        return JSON.parse(await readText(src));
    }

    async function selectInstance(name) {
        const src = state.sources.get(name);
        if (!src) return;
        state.instance = name;
        try {
            ({ pipeline: state.pipeline, masks: state.masks } =
                A.pipelineFromBuildFile(await readSource(src.file)));
        } catch (e) {
            setStatus(`${name}/${BUILD_FILE}: ${e.message}`, true);
            return false;
        }
        state.collapsed.clear(); state.anchorStage = null;
        state.stage = 0; state.expanded.clear(); state.windowClass = null;
        state.pinned = null; state.focusPrim = null;
        if (state.github) showGitHubLink(name);
        rebuild("", true);
        return true;
    }

    // Dropped folders arrive as entries to walk
    async function filesFromDrop(dataTransfer) {
        const items = Array.from(dataTransfer.items || []);
        const entries = items.map(it => it.webkitGetAsEntry && it.webkitGetAsEntry()).filter(Boolean);
        if (!entries.length) return Array.from(dataTransfer.files);
        const out = [];
        async function walk(entry, prefix) {
            if (entry.isFile) {
                const file = await new Promise((res, rej) => entry.file(res, rej));
                file.relPath = prefix + file.name;
                out.push(file);
            } else if (entry.isDirectory) {
                const reader = entry.createReader();
                let batch;
                do {
                    batch = await new Promise((res, rej) => reader.readEntries(res, rej));
                    for (const e of batch) await walk(e, prefix + entry.name + '/');
                } while (batch.length);
            }
        }
        for (const e of entries) await walk(e, '');
        return out;
    }

    async function openFromUrl() {
        const params = new URLSearchParams(location.search);
        const buildUrl = params.get('build');
        if (!buildUrl) return;
        setStatus('Fetching…');
        try {
            const name = params.get('name') || parentName(new URL(buildUrl, location.href).pathname) || 'build';
            state.sources = new Map([[decodeURIComponent(name), { file: buildUrl }]]);
            $('instance').hidden = true;
            await selectInstance(decodeURIComponent(name));
        } catch (e) {
            setStatus(`Could not fetch the pipeline: ${e.message}`, true);
        }
    }

    // ---- Builds in a GitHub repository -------------------------------------
    /*
        With the page on GitHub Pages (or given ?ref=), the builds are read
        straight from the repository: GitHub's API lists the files at a tag,
        branch or commit, and raw.githubusercontent.com serves them. A link
        such as

            viz/?ref=paper-v1&code=surface_code&instance=25,1,5

        opens that build as it is at paper-v1, with every other build at
        paper-v1 in the list. ?repo=owner/name picks another repository; by
        default it is the one GitHub Pages serves the page from.
    */
    const DEFAULT_REPO = 'aknapen/arqade';
    const DEFAULT_REF = 'main';
    // Where builds sit in the repository
    const BUILDS_DIR = 'arqade/codes';

    function onGitHubPages() {
        return location.hostname.endsWith('.github.io');
    }

    function repoOf(params) {
        if (params.get('repo')) return params.get('repo');
        if (onGitHubPages()) {
            const project = location.pathname.split('/').filter(Boolean)[0];
            if (project) return `${location.hostname.split('.')[0]}/${project}`;
        }
        return DEFAULT_REPO;
    }

    const rawUrl = (repo, ref, path) => `https://raw.githubusercontent.com/${repo}/` +
        `${encodeURIComponent(ref)}/${path.split('/').map(encodeURIComponent).join('/')}`;

    // "surface_code" and "25,1,5" (or "[[25,1,5]]") -> "surface_code/[[25,1,5]]"
    function buildName(code, instance) {
        const nkd = instance.replace(/^\[\[|\]\]$/g, '').replace(/\s+/g, '');
        return `${code.replace(/\/+$/, '')}/[[${nkd}]]`;
    }

    // The builds at a ref, as { name -> repository path }; cached for the session
    async function listGitHubBuilds(repo, ref) {
        const key = `arqviz.tree.${repo}@${ref}`;
        const cached = sessionStorage.getItem(key);
        if (cached) return new Map(JSON.parse(cached));
        const r = await fetch(`https://api.github.com/repos/${repo}/git/trees/` +
                              `${encodeURIComponent(ref)}?recursive=1`);
        if (!r.ok) {
            const limited = r.status === 403 || r.status === 429;
            throw new Error(limited ? 'GitHub limits how often it lists files (60 times an hour ' +
                                      'per address); try again later'
                                    : `GitHub answered ${r.status} (no such repository or ref?)`);
        }
        const data = await r.json();
        const prefix = `${BUILDS_DIR}/`, suffix = `/${BUILD_FILE}`;
        const builds = new Map(data.tree
            .filter(e => e.type === 'blob' && e.path.startsWith(prefix) && e.path.endsWith(suffix))
            .map(e => [e.path.slice(prefix.length, -suffix.length), e.path]));
        if (data.truncated) builds.truncated = true;
        try { sessionStorage.setItem(key, JSON.stringify([...builds])); } catch (e) { /* full */ }
        return builds;
    }

    async function openFromGitHub(params) {
        const repo = repoOf(params), ref = params.get('ref') || DEFAULT_REF;
        const code = params.get('code'), instance = params.get('instance');
        const wanted = code && instance ? buildName(code, instance) : null;
        state.github = { repo, ref };
        setStatus(`Listing the builds in ${repo} at ${ref}…`);
        let builds, note = '';
        try {
            builds = await listGitHubBuilds(repo, ref);
            if (builds.truncated) note = ' (GitHub listed only part of the repository)';
        } catch (e) {
            if (!wanted) {
                setStatus(`Could not list the builds in ${repo} at ${ref}: ${e.message}.`, true);
                return;
            }
            // Open the build the link names, without the list of the others
            builds = new Map([[wanted, `${BUILDS_DIR}/${wanted}/${BUILD_FILE}`]]);
            note = ` (could not list the other builds: ${e.message})`;
        }
        if (!builds.size) {
            setStatus(`No builds (${BUILDS_DIR}/…/${BUILD_FILE}) in ${repo} at ${ref}.`, true);
            return;
        }
        const sources = new Map([...builds].map(([name, path]) =>
            [name, { file: rawUrl(repo, ref, path) }]));
        if (wanted && !sources.has(wanted)) {
            setSources(sources, `Builds in ${repo} at ${ref} (${sources.size})…`);
            setStatus(`${repo} has no build ${wanted} at ${ref}; pick one from the list.`, true);
            return;
        }
        setSources(sources, wanted ? null : `Builds in ${repo} at ${ref} (${sources.size})…`);
        if (wanted) {
            $('instance').value = wanted;
            if (await selectInstance(wanted) && note) setStatus($('status').textContent + note);
        } else {
            setStatus(`${sources.size} builds in ${repo} at ${ref}${note}.`);
        }
    }

    // Puts the open build into the address bar, as a link to copy
    function showGitHubLink(name) {
        const m = name.match(/^(.*)\/\[\[([^\]]+)\]\]$/);
        if (!m) return;
        const params = new URLSearchParams(location.search);
        params.set('ref', state.github.ref);
        params.set('code', m[1]);
        params.set('instance', m[2]);
        // Plain commas and slashes keep the link readable
        const query = params.toString().replace(/%2C/gi, ',').replace(/%2F/gi, '/');
        history.replaceState(null, '', `${location.pathname}?${query}${location.hash}`);
    }

    // ---- Model -------------------------------------------------------------

    function rebuild(note = '', fit = false) {
        try {
            state.nl = A.buildNetlist(state.pipeline, state.masks);
        } catch (e) {
            setStatus(`${state.instance}: ${e.message}`, true);
            return;
        }
        const nl = state.nl;
        state.order = A.wireOrder(nl, state.wireMode);

        const wsel = $('window');
        wsel.innerHTML = '<option value="">every window</option>';
        for (let c = 0; c < nl.period; c++) {
            const opt = document.createElement('option');
            opt.value = String(c);
            opt.textContent = `windows ≡ ${c} (mod ${nl.period})`;
            wsel.appendChild(opt);
        }
        wsel.disabled = nl.period < 2;
        wsel.value = state.windowClass === null ? '' : String(state.windowClass);

        const ssel = $('stage');
        ssel.innerHTML = '';
        nl.stages.forEach((st, i) => {
            const opt = document.createElement('option');
            opt.value = String(i);
            opt.textContent = `${i + 1} · ${st.cls.replace(/_/g, ' ')} (${st.primitives.length})`;
            ssel.appendChild(opt);
        });

        const sum = A.summary(nl);
        $('summary').textContent =
            `${state.instance} · ${nl.N} syndromes per round · ${nl.K} observable${nl.K === 1 ? '' : 's'} · ` +
            `${sum.stages} stages · ${sum.primitives} primitives · ${sum.and2} AND2 · ${sum.xor} XOR2` +
            (nl.period > 1 ? ` · window period ${nl.period}` : '');
        const warn = nl.warnings.length ? ' Warning: ' + nl.warnings.join('; ') : '';
        setStatus(`Loaded ${state.instance}.${note}${warn}`, Boolean(warn));
        document.body.classList.add('loaded');
        render(fit);
    }

    // ---- Rendering ---------------------------------------------------------

    function render(fit) {
        const nl = state.nl;
        if (!nl) return;
        const res = renderView({ labels: false });
        state.svg = res.svg;
        state.axes = res.axes;
        $('caption').innerHTML = captionHtml(res.caption);
        $('canvas').classList.toggle('noaxes', !res.axes);

        for (const b of document.querySelectorAll('[data-view]')) {
            b.classList.toggle('active', b.dataset.view === state.view);
        }
        $('stagectl').hidden = state.view !== 'L2';
        $('firectl').hidden = state.view !== 'L1';
        $('expandAll').hidden = state.view === 'L2';
        $('expandAll').disabled = state.collapsed.size === 0;
        $('stage').value = String(state.stage);

        const host = $('plot');
        host.innerHTML = state.svg;
        const svg = host.querySelector('svg');
        natural = { w: Number(svg.getAttribute('width')), h: Number(svg.getAttribute('height')) };
        svg.removeAttribute('width');
        svg.removeAttribute('height');
        svg.setAttribute('preserveAspectRatio', 'xMinYMin meet');
        svg.classList.toggle('showfire', state.showFire);
        if (fit) fitView(); else applyViewBox();
        if (state.pinned) highlight(state.pinned);
        // Opening (or paging through) the gate view with something selected:
        // bring its first highlighted element into view
        if (fit && state.pinned && state.focusPrim === null && state.view === 'L2') {
            centreOn(firstHighlighted(svg));
        }
        if (state.focusPrim !== null && state.view === 'L2') {
            const id = state.focusPrim;
            state.focusPrim = null;
            select({ kind: 'prim', ids: [id] }, false);
            centreOn(svg.querySelector(`g.pb[data-p="${id}"]`));
        }
    }

    function renderView(extra) {
        const opts = { order: state.order, windowClass: state.windowClass, stage: state.stage,
                       expanded: state.expanded, collapsed: state.collapsed, ...extra };
        return state.view === 'L0' ? A.renderL0(state.nl, opts)
             : state.view === 'L1' ? A.renderL1(state.nl, opts)
             : A.renderL2(state.nl, opts);
    }

    function svgEl() { return $('plot').querySelector('svg'); }

    function applyViewBox() {
        const svg = svgEl();
        if (svg) svg.setAttribute('viewBox', `${vp.x} ${vp.y} ${vp.w} ${vp.h}`);
        drawRulers();
    }

    function fitView() {
        const host = $('plot');
        const cw = host.clientWidth || 800, ch = host.clientHeight || 600;
        let s = Math.min(cw / natural.w, ch / natural.h, 1.6);
        // Very wide (Primitives) or very tall (Gates) figures: fit the short
        // side and pan along the long one, so the text stays readable
        if (s < 0.7) s = Math.min(Math.max(cw / natural.w, ch / natural.h), 1.2);
        vp = { x: 0, y: 0, w: cw / s, h: ch / s };
        applyViewBox();
    }

    // The topmost (then leftmost) highlighted element in the figure, if any
    function firstHighlighted(svg) {
        let best = null, bestBox = null;
        for (const el of svg.querySelectorAll('.hl')) {
            const bb = el.getBBox();
            if (!bb.width && !bb.height) continue;
            if (!best || bb.y < bestBox.y - 0.5 || (Math.abs(bb.y - bestBox.y) <= 0.5 && bb.x < bestBox.x)) {
                best = el; bestBox = bb;
            }
        }
        return best;
    }

    function centreOn(el) {
        if (!el) return;
        const bb = el.getBBox();
        // Scroll sideways only when it is not already in view
        if (bb.x < vp.x || bb.x + bb.width > vp.x + vp.w) vp.x = bb.x + bb.width / 2 - vp.w / 2;
        vp.y = Math.max(0, bb.y - vp.h * 0.15);
        applyViewBox();
    }

    // ---- Rulers and caption -------------------------------------------------

    /*
        The stage header (class bands, stage numbers, subset pass) and the
        wire names are drawn outside the figure, in rulers that follow the
        figure's pan and zoom but keep their text size. Labels that would
        overlap at the current zoom are thinned out.
    */
    const esc = (s) => String(s).replace(/[&<>"']/g, ch => ({
        '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[ch]));
    const n1 = (x) => x.toFixed(1);

    function scale() {
        const p = $('plot');
        return Math.min(p.clientWidth / vp.w, p.clientHeight / vp.h) || 1;
    }

    function drawRulers() {
        const ax = state.axes, top = $('topAxis'), left = $('leftAxis');
        if (!ax || !state.nl) { top.innerHTML = ''; left.innerHTML = ''; return; }
        const s = scale();
        const W = top.clientWidth || 800, H = left.clientHeight || 600, LW = left.clientWidth || 64;
        const sx = (x) => (x - vp.x) * s, sy = (y) => (y - vp.y) * s;
        const slots = A.classSlots(state.nl.classes);
        const visible = (x0, x1) => x1 > 0 && x0 < W;

        let t = '';
        if (ax.subset) {
            const x0 = sx(ax.subset.x0), x1 = sx(ax.subset.x1);
            if (visible(x0, x1)) {
                t += `<path class="ax-ln" d="M${n1(x0)},23 V17 H${n1(x1)} V23"/>`;
                // Centred over the bracket when it fits; otherwise ending at the
                // bracket's right end and running left over the earlier stages
                const label = 'rerun in the subset pass', tw = label.length * 6.8;
                const l0 = Math.max(x0, 0), l1 = Math.min(x1, W);
                const pos = l1 - l0 >= tw + 8 ? `x="${n1((l0 + l1) / 2)}" text-anchor="middle"`
                          : l1 >= tw + 2 ? `x="${n1(l1)}" text-anchor="end"` : 'x="2"';
                t += `<text class="ax-t2" ${pos} y="11">${label}<title>The bracketed stages run ` +
                     `again in the subset pass, with the curr round set to 0.</title></text>`;
            }
        }
        for (const b of ax.bands) {
            const x0 = sx(b.x0), x1 = sx(b.x1);
            if (!visible(x0, x1)) continue;
            const a = b.stages[0], z = b.stages[b.stages.length - 1];
            const label = b.cls.replace(/_/g, ' ');
            const range = a === z ? `stage ${a + 1}` : `stages ${a + 1}–${z + 1}`;
            t += `<rect class="ax-band kf${A.classSlot(slots, b.cls)}" data-band="${a}-${z}" x="${n1(x0)}" y="38" ` +
                 `width="${n1(Math.max(x1 - x0 - 1, 1))}" height="8"><title>${esc(label)}, ${range}. Click to ` +
                 `collapse or expand them; double-click to collapse every other stage.</title></rect>`;
            const lx = Math.max(x0, 0) + 1;
            if (Math.min(x1, W) - lx > label.length * 7.4) {
                t += `<text class="ax-t" x="${n1(lx)}" y="34" data-band="${a}-${z}">${esc(label)}</text>`;
            }
        }
        let lastEnd = -Infinity;
        for (const c of ax.cols) {
            const x0 = sx(c.x0), x1 = sx(c.x1);
            if (!visible(x0, x1)) continue;
            const a = c.stages[0], z = c.stages[c.stages.length - 1];
            const tip = c.collapsed ? `Stages ${c.label} (collapsed). Click to expand.`
                                    : `Stage ${c.label}. Click to collapse; shift-click to collapse a range.`;
            t += `<rect class="ax-col${c.collapsed ? ' collapsed' : ''}" data-col="${a}-${z}" x="${n1(x0)}" y="50" ` +
                 `width="${n1(Math.max(x1 - x0, 2))}" height="20"><title>${tip}</title></rect>`;
            const label = c.collapsed && x1 - x0 < c.label.length * 7.2 ? '⋯' : c.label;
            const cx = (x0 + x1) / 2, w = label.length * 7.2;
            if (cx - w / 2 < lastEnd + 5) continue;
            t += `<text class="ax-t2" x="${n1(cx)}" y="64" text-anchor="middle" data-col="${a}-${z}">${esc(label)}</text>`;
            lastEnd = cx + w / 2;
        }
        top.innerHTML = t;

        let l = '';
        const pitch = ax.rows.length > 1 ? Math.abs(ax.rows[1].y - ax.rows[0].y) * s : 14;
        const step = Math.max(1, Math.ceil(14 / pitch));
        for (const b of ax.blocks) {
            const y0 = sy(b.y0), y1 = sy(b.y1);
            if (y1 < 0 || y0 > H) continue;
            l += `<line class="ax-ln" x1="2" x2="${LW - 2}" y1="${n1(y0 - 3)}" y2="${n1(y0 - 3)}"/>`;
            if (y1 - y0 > 64) {
                const cy = (Math.max(y0, 0) + Math.min(y1, H)) / 2;
                l += `<text class="ax-t2" transform="translate(11,${n1(cy)}) rotate(-90)" text-anchor="middle">${esc(b.label)}</text>`;
            }
        }
        // The selected wire or observable is always named, and marked
        const sel = state.pinned;
        const selName = !sel ? null : sel.kind === 'row' ? sel.value
                      : sel.kind === 'obs' && sel.stage === null ? 'o' + sel.k : null;
        for (const r of ax.rows) {
            const y = sy(r.y);
            const isSel = r.name === selName;
            if (y < -8 || y > H + 8 || (r.rank % step && !isSel)) continue;
            l += `<text class="ax-row${r.name[0] === 'o' ? ' obs' : ''}${isSel ? ' sel' : ''}" x="${LW - 6}" y="${n1(y + 4)}" ` +
                 `text-anchor="end" data-row="${r.name}">${r.name}</text>`;
        }
        left.innerHTML = l;
    }

    function captionHtml(cap) {
        const nl = state.nl;
        let h = '';
        if (cap.title) h += `<span class="cap-title">${esc(cap.title)}</span><span class="cap-sub">${esc(cap.sub)}</span>`;
        if (cap.legend) {
            const slots = A.classSlots(nl.classes);
            h += '<span class="legend">' + nl.classes.map(c =>
                `<span><i class="sw" style="background:var(--k${A.classSlot(slots, c)})"></i>${esc(c.replace(/_/g, ' '))}</span>`
            ).join('') + '</span>';
        }
        for (const n of cap.notes || []) h += `<span class="cap-note">${esc(n)}</span>`;
        return h;
    }

    // ---- Collapsing stages ---------------------------------------------------

    const rangeOf = (attr) => {
        const [a, z] = attr.split('-').map(Number);
        return Array.from({ length: z - a + 1 }, (_, i) => a + i);
    };

    function setCollapsed(stages, on) {
        for (const s of stages) { if (on) state.collapsed.add(s); else state.collapsed.delete(s); }
        render(false);
    }

    function onRulerClick(ev) {
        const t = ev.target.closest && ev.target.closest('[data-col],[data-band]');
        if (!t || moved) return;
        if (t.dataset.col) {
            const stages = rangeOf(t.dataset.col);
            if (stages.length > 1 || state.collapsed.has(stages[0])) {
                setCollapsed(stages, false);
            } else if (ev.shiftKey && state.anchorStage !== null) {
                const a = Math.min(state.anchorStage, stages[0]), z = Math.max(state.anchorStage, stages[0]);
                setCollapsed(rangeOf(`${a}-${z}`), true);
            } else {
                setCollapsed(stages, true);
            }
            state.anchorStage = stages[0];
        } else {
            const stages = rangeOf(t.dataset.band);
            setCollapsed(stages, !stages.every(s => state.collapsed.has(s)));
        }
    }

    // Double-clicking a class band collapses every other stage
    function onRulerDblClick(ev) {
        const t = ev.target.closest && ev.target.closest('[data-band]');
        if (!t) return;
        const keep = new Set(rangeOf(t.dataset.band));
        state.collapsed = new Set(state.nl.stages.map((_, i) => i).filter(i => !keep.has(i)));
        render(false);
    }

    function onRulerHover(ev) {
        const t = ev.target.closest && ev.target.closest('[data-col],[data-band],[data-row]');
        if (!t || !state.nl) return;
        if (t.dataset.row) {
            $('info').innerHTML = infoFor(selectionOf(t));
            return;
        }
        const stages = rangeOf(t.dataset.col || t.dataset.band);
        if (stages.length === 1) {
            $('info').innerHTML = A.describeStage(state.nl, stages[0]);
        } else {
            const prims = stages.reduce((n, s) => n + state.nl.stages[s].primitives.length, 0);
            $('info').innerHTML = `<h3>Stages ${stages[0] + 1}–${stages[stages.length - 1] + 1}</h3>` +
                `<p>${stages.length} stages, ${prims} primitives.</p>`;
        }
    }

    // ---- Highlighting --------------------------------------------------------

    function clearHighlight() {
        const svg = svgEl();
        if (!svg) return;
        svg.classList.remove('dim');
        for (const el of svg.querySelectorAll('.hl')) el.classList.remove('hl');
    }

    function primsOnRow(name) {
        const nl = state.nl;
        const kind = name[0], idx = Number(name.slice(1));
        if (kind === 'o') return nl.primitives.filter(p => p.obs.includes(idx)).map(p => p.id);
        const w = (kind === 'c' ? nl.N : 0) + idx;
        return nl.primitives.filter(p => p.inputs.some(x => x.w === w)).map(p => p.id);
    }

    /*
        Selections, made by clicking and kept until cleared (Esc, a click on
        empty space, or a second click on the same thing):
          { kind: 'prim', ids }      primitives, with their connections to the
                                     observables they toggle
          { kind: 'obs', k, stage }  observable k (in one stage, or every stage
                                     when stage is null), with only its
                                     connections to the primitives that toggle it
          { kind: 'row', value }     a syndrome wire and the primitives checking it
        Hovering only updates the info panel.
    */
    function obsFirers(k, stage) {
        return state.nl.primitives.filter(p => p.obs.includes(k) && (stage === null || p.stage === stage))
            .map(p => p.id);
    }

    // The stages holding the primitives a selection highlights, in order
    function stagesOf(sel) {
        const nl = state.nl;
        let ids = [];
        if (sel.kind === 'prim') ids = sel.ids;
        else if (sel.kind === 'obs') {
            if (sel.stage !== null) return [sel.stage];
            ids = obsFirers(sel.k, null);
        } else if (sel.kind === 'row') ids = primsOnRow(sel.value);
        return [...new Set(ids.map(id => nl.primitives[id].stage))].sort((a, b) => a - b);
    }

    function highlight(sel) {
        const svg = svgEl();
        if (!svg || !state.nl) return;
        clearHighlight();
        const add = (q) => { for (const el of svg.querySelectorAll(q)) el.classList.add('hl'); };
        if (sel.kind === 'prim') {
            // Its body, its fire lines and the observable updates it feeds
            for (const id of sel.ids) add(`[data-p~="${id}"]`);
        } else if (sel.kind === 'obs') {
            add(`[data-row="o${sel.k}"]`);
            add(sel.stage === null ? `[data-obsupd="${sel.k}"]`
                                   : `[data-obsupd="${sel.k}"][data-stage="${sel.stage}"]`);
            for (const id of obsFirers(sel.k, sel.stage)) {
                add(`.pb[data-p="${id}"]`);
                add(`.fire[data-p="${id}"][data-fo="${sel.k}"]`);
            }
        } else if (sel.kind === 'row') {
            add(`[data-row="${sel.value}"]`);
            for (const id of primsOnRow(sel.value)) add(`.pb[data-p="${id}"]`);
        }
        svg.classList.add('dim');
    }

    function infoFor(sel) {
        const nl = state.nl;
        if (sel.kind === 'prim') return A.describePrimitive(nl, sel.ids[0]);
        if (sel.kind === 'row') return A.describeWire(nl, sel.value);
        if (sel.stage === null) return A.describeWire(nl, 'o' + sel.k);
        const ids = obsFirers(sel.k, sel.stage);
        return `<h3>Observable o${sel.k}, stage ${sel.stage + 1}</h3>` +
            `<p>Toggled by the fire signals of ${ids.map(i => '#' + i).join(', ')} ` +
            `(${ids.length} input${ids.length > 1 ? 's' : ''} to its XOR, plus o${sel.k} itself).</p>`;
    }

    const sameSel = (a, b) => JSON.stringify(a) === JSON.stringify(b);

    function select(sel, toggle = true) {
        if (sel && toggle && state.pinned && sameSel(sel, state.pinned)) sel = null;
        state.pinned = sel;
        if (sel) { highlight(sel); $('info').innerHTML = infoFor(sel); }
        else clearHighlight();
        drawRulers();
    }

    // The selection a click on this element makes (null: none)
    function selectionOf(t) {
        if (t.dataset.obsupd !== undefined) {
            return { kind: 'obs', k: Number(t.dataset.obsupd), stage: Number(t.dataset.stage) };
        }
        if (t.dataset.row) {
            return t.dataset.row[0] === 'o' ? { kind: 'obs', k: Number(t.dataset.row.slice(1)), stage: null }
                                            : { kind: 'row', value: t.dataset.row };
        }
        if (t.dataset.p) return { kind: 'prim', ids: t.dataset.p.split(' ').map(Number) };
        return null;
    }

    function targetOf(ev) {
        return ev.target.closest && ev.target.closest('[data-expand],[data-gate],[data-row],[data-p],[data-stage]');
    }

    function onHover(ev) {
        if (dragging || !state.nl) return;
        const t = targetOf(ev);
        const nl = state.nl;
        if (!t) {
            if (state.pinned) $('info').innerHTML = infoFor(state.pinned);
            return;
        }
        const sel = selectionOf(t);
        if (sel) {
            $('info').innerHTML = infoFor(sel);
        } else if (t.dataset.expand) {
            const stages = rangeOf(t.dataset.expand);
            $('info').innerHTML = `<h3>Stage${stages.length > 1 ? 's' : ''} ${t.dataset.expand.replace('-', '–')}, collapsed</h3>` +
                '<p>Click to expand.</p>';
        } else if (t.dataset.stage !== undefined) {
            $('info').innerHTML = A.describeStage(nl, Number(t.dataset.stage));
        }
    }

    function onClick(ev) {
        if (moved) return;
        const t = targetOf(ev);
        if (t && t.dataset.expand) { setCollapsed(rangeOf(t.dataset.expand), false); return; }
        if (t && t.dataset.gate) {
            const g = t.dataset.gate;
            if (state.expanded.has(g)) state.expanded.delete(g); else state.expanded.add(g);
            render(false);
            return;
        }
        select(t ? selectionOf(t) : null);
    }

    // Double-clicking a stage (or anything in it) opens its gates
    function onDblClick(ev) {
        if (state.view === 'L2') return;
        const t = ev.target.closest && ev.target.closest('[data-stage]');
        if (!t) return;
        state.stage = Number(t.dataset.stage);
        state.view = 'L2';
        const isPrim = t.classList.contains('pb');
        state.focusPrim = isPrim ? Number(t.dataset.p) : null;
        state.pinned = null;
        render(true);
    }

    // ---- Pan and zoom --------------------------------------------------------

    let dragging = false, moved = false, last = null;

    function onWheel(ev) {
        ev.preventDefault();
        const host = $('plot');
        const r = host.getBoundingClientRect();
        const mx = (ev.clientX - r.left) / r.width, my = (ev.clientY - r.top) / r.height;
        const px = vp.x + mx * vp.w, py = vp.y + my * vp.h;
        const k = Math.exp(ev.deltaY * (ev.ctrlKey ? 0.01 : 0.0015));
        const w = Math.min(Math.max(vp.w * k, 40), natural.w * 6 + 2000);
        const h = vp.h * (w / vp.w);
        vp = { x: px - mx * w, y: py - my * h, w, h };
        applyViewBox();
    }

    function onDown(ev) {
        if (ev.button !== 0) return;
        dragging = true; moved = false;
        last = { x: ev.clientX, y: ev.clientY };
    }
    function onMove(ev) {
        if (!dragging) return;
        const dx = ev.clientX - last.x, dy = ev.clientY - last.y;
        if (!moved && Math.abs(dx) + Math.abs(dy) < 4) return;
        if (!moved) $('canvas').classList.add('panning');
        moved = true;
        const k = 1 / scale();
        vp.x -= dx * k;
        vp.y -= dy * k;
        last = { x: ev.clientX, y: ev.clientY };
        applyViewBox();
    }
    function onUp() {
        dragging = false;
        $('canvas').classList.remove('panning');
        // `moved` stays set until the click that follows this release is handled
        setTimeout(() => { moved = false; }, 0);
    }

    // ---- Search ------------------------------------------------------------

    function search(q) {
        const nl = state.nl;
        if (!nl) return;
        q = q.trim().toLowerCase();
        if (!q) { select(null); return; }
        let m;
        if ((m = q.match(/^([pco])\s*(\d+)$/))) {
            const idx = Number(m[2]);
            if ((m[1] === 'o' && idx >= nl.K) || (m[1] !== 'o' && idx >= nl.N)) {
                setStatus(`No wire ${q}.`, true); return;
            }
            select(m[1] === 'o' ? { kind: 'obs', k: idx, stage: null } : { kind: 'row', value: m[1] + idx }, false);
            setStatus(m[1] === 'o' ? `Highlighted observable o${idx} and the primitives that toggle it. Esc clears.`
                                   : `Highlighted wire ${m[1] + idx} and the primitives that check it. Esc clears.`);
        } else if ((m = q.match(/^(?:s|stage)\s*(\d+)$/))) {
            const s = Number(m[1]) - 1;
            if (s < 0 || s >= nl.stages.length) { setStatus(`No stage ${m[1]}.`, true); return; }
            state.stage = s; state.view = 'L2'; state.pinned = null;
            render(true);
        } else if ((m = q.match(/^#?\s*(\d+)$/))) {
            const id = Number(m[1]);
            const p = nl.primitives[id];
            if (!p) { setStatus(`No primitive #${id}.`, true); return; }
            if (state.view === 'L2' && state.stage !== p.stage) {
                state.stage = p.stage; state.focusPrim = id; render(true);
            } else {
                select({ kind: 'prim', ids: [id] }, false);
                const el = svgEl().querySelector(`.pb[data-p="${id}"]`);
                if (el) centreOn(el);
                setStatus(el ? `Highlighted primitive #${id} (stage ${p.stage + 1}). Esc clears.`
                             : `Primitive #${id} is in stage ${p.stage + 1}, which is collapsed.`);
            }
        } else {
            setStatus('Find takes a wire (p3: prev round slot 3, c3: curr round slot 3, o0: observable 0), ' +
                      'a primitive number (#12) or a stage number (s4).', true);
        }
    }

    // ---- Export ------------------------------------------------------------

    function exportSvg() {
        if (!state.nl) return;
        // Exports carry the stage header, wire names and legend in the figure
        let out = renderView({ labels: true }).svg;
        if (state.showFire && state.view === 'L1') out = out.replace('class="arqviz ', 'class="arqviz showfire ');
        const safe = (state.instance || 'pipeline').replace(/[^\w,.-]+/g, '_');
        const suffix = state.view === 'L2' ? `_stage${state.stage + 1}` : '';
        const blob = new Blob([out], { type: 'image/svg+xml' });
        const a = document.createElement('a');
        a.href = URL.createObjectURL(blob);
        a.download = `${safe}_${state.view}${suffix}.svg`;
        document.body.appendChild(a);
        a.click();
        setTimeout(() => { URL.revokeObjectURL(a.href); a.remove(); }, 1000);
    }

    // ---- Wiring --------------------------------------------------------------

    // The "How to read it" panel: open on a first visit, then as last left
    function setHelp(open) {
        $('help').hidden = !open;
        $('helpBtn').classList.toggle('active', open);
        $('helpBtn').setAttribute('aria-expanded', String(open));
        try { localStorage.setItem('arqviz.help', open ? '1' : '0'); } catch (e) { /* storage off */ }
    }

    function init() {
        let helpOpen = true;
        try { helpOpen = localStorage.getItem('arqviz.help') !== '0'; } catch (e) { /* storage off */ }
        setHelp(helpOpen);
        $('helpBtn').addEventListener('click', () => setHelp($('help').hidden));
        $('helpClose').addEventListener('click', () => setHelp(false));

        $('dirInput').addEventListener('change', (e) => openFiles(e.target.files));
        $('fileInput').addEventListener('change', (e) => openFiles(e.target.files));
        $('instance').addEventListener('change', (e) => selectInstance(e.target.value));

        const host = $('canvas');
        host.addEventListener('dragover', (e) => { e.preventDefault(); host.classList.add('dragover'); });
        host.addEventListener('dragleave', () => host.classList.remove('dragover'));
        host.addEventListener('drop', async (e) => {
            e.preventDefault();
            host.classList.remove('dragover');
            // Read the text now: the drop data is gone after the first await
            const text = e.dataTransfer.getData('text/uri-list') || e.dataTransfer.getData('text/plain') || '';
            const files = await filesFromDrop(e.dataTransfer);
            if (files.length) return openFiles(files);
            if (openDroppedPath(text)) return;
            setStatus(state.serverBuilds
                ? 'What was dropped names no build on the server; pick one from the list at the top.'
                : 'Nothing readable was dropped. Files dragged from VS Code on a remote machine do not ' +
                  'reach the browser: run python docs/viz/serve.py on that machine, forward its port, ' +
                  'and open the viewer from there.', true);
        });

        host.addEventListener('wheel', onWheel, { passive: false });
        host.addEventListener('pointerdown', onDown);
        window.addEventListener('pointermove', onMove);
        window.addEventListener('pointerup', onUp);
        host.addEventListener('mouseleave', () => { if (state.pinned) $('info').innerHTML = infoFor(state.pinned); });
        const plot = $('plot');
        plot.addEventListener('mouseover', onHover);
        plot.addEventListener('click', onClick);
        for (const ruler of [$('topAxis'), $('leftAxis')]) {
            ruler.addEventListener('mouseover', onRulerHover);
            ruler.addEventListener('click', onRulerClick);
        }
        $('topAxis').addEventListener('dblclick', onRulerDblClick);
        $('leftAxis').addEventListener('click', (e) => {
            const t = e.target.closest && e.target.closest('[data-row]');
            if (t && !moved) select(selectionOf(t));
        });
        plot.addEventListener('dblclick', onDblClick);
        $('expandAll').addEventListener('click', () => { state.collapsed.clear(); render(false); });

        for (const b of document.querySelectorAll('[data-view]')) {
            b.addEventListener('click', () => {
                if (!state.nl) return;
                const view = b.dataset.view;
                // Into the gate view with something selected: open the first
                // stage it touches
                if (view === 'L2' && state.view !== 'L2' && state.pinned) {
                    const stages = stagesOf(state.pinned);
                    if (stages.length) state.stage = stages[0];
                }
                state.view = view;
                render(true);
            });
        }
        $('stage').addEventListener('change', (e) => { state.stage = Number(e.target.value); render(true); });
        $('prevStage').addEventListener('click', () => stepStage(-1));
        $('nextStage').addEventListener('click', () => stepStage(1));
        $('wires').addEventListener('change', (e) => {
            state.wireMode = e.target.value;
            if (state.nl) { state.order = A.wireOrder(state.nl, state.wireMode); render(false); }
        });
        $('window').addEventListener('change', (e) => {
            state.windowClass = e.target.value === '' ? null : Number(e.target.value);
            render(false);
        });
        $('showFire').addEventListener('change', (e) => {
            state.showFire = e.target.checked;
            const svg = svgEl();
            if (svg) svg.classList.toggle('showfire', state.showFire);
        });
        $('search').addEventListener('keydown', (e) => { if (e.key === 'Enter') search(e.target.value); });
        $('fit').addEventListener('click', fitView);
        $('export').addEventListener('click', exportSvg);
        window.addEventListener('resize', () => { if (state.nl) fitView(); });
        window.addEventListener('keydown', (e) => {
            if (e.target.tagName === 'INPUT' || e.target.tagName === 'SELECT') return;
            if (e.key === 'Escape') select(null);
            if (e.key === '?') setHelp($('help').hidden);
            if (state.view === 'L2' && e.key === 'ArrowLeft') stepStage(-1);
            if (state.view === 'L2' && e.key === 'ArrowRight') stepStage(1);
        });
        const params = new URLSearchParams(location.search);
        if (params.get('build')) openFromUrl();
        else if (['ref', 'code', 'instance', 'repo'].some(k => params.has(k)) || onGitHubPages()) {
            openFromGitHub(params);
        } else loadServerBuilds();
    }

    function stepStage(d) {
        if (!state.nl) return;
        const s = state.stage + d;
        if (s < 0 || s >= state.nl.stages.length) return;
        state.stage = s;
        state.pinned = null;
        render(true);
    }

    if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', init);
    else init();
})();
