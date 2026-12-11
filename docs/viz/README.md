# Arqade predecoder viewer

A web page that draws the hardware implementation of a built (pipelined) Arqade
predecoder: the pipeline's stage registers, its predecoding primitives, and the gates inside
each stage. It reads a build's `primitives.json` (see `arqade/build_files.py`) and runs
entirely in the browser. Nothing is uploaded or precomputed.

Build a pipeline first if you need one:
`arqade-build-predecoder -c <code> -i <n,k,d> -p` (run from `arqade/`).

**Contents**

- [1. Launching the viewer](#1-launching-the-viewer)
  - [1.1 Hosted on GitHub Pages](#11-hosted-on-github-pages)
  - [1.2 Locally, from a file](#12-locally-from-a-file)
  - [1.3 Remotely, for builds on a cluster or over SSH](#13-remotely-for-builds-on-a-cluster-or-over-ssh)
  - [1.4 From any URL](#14-from-any-url)
- [2. Linking to builds on GitHub](#2-linking-to-builds-on-github)
- [3. What you can see](#3-what-you-can-see)
- [4. What the gates model](#4-what-the-gates-model)
- [5. Limitations](#5-limitations)
- [6. Files](#6-files)

## 1. Launching the viewer

There are four ways to open it, depending on where the builds are.

### 1.1 Hosted on GitHub Pages

The repository's Pages site serves the viewer at **<https://aknapen.github.io/arqade/viz/>**.
It lists every build in the repository and opens any of them. No installation is needed. See
[Linking to builds on GitHub](#2-linking-to-builds-on-github) for links to a specific build.

### 1.2 Locally, from a file

Open `docs/viz/index.html` in a browser. It works straight from `file://`, with no server.
Then pick or drag in a build folder (for example `arqade/codes/surface_code/[[25,1,5]]`) or
its `primitives.json`. A folder holding several builds (for example `arqade/codes/gb_code/`)
lets you switch between them.

### 1.3 Remotely, for builds on a cluster or over SSH

A browser can only open files on its own computer, so for builds on a remote machine, run the
viewer's small server there (standard library only):

```bash
python docs/viz/serve.py                          # serves the builds under arqade/codes
python docs/viz/serve.py arqade/codes /other/builds -p 8765
```

1. The server listens on port 8000, or the next free port, and prints a URL such as
   `http://localhost:8000/?token=…`. `-p` picks the port.
2. Forward that port to your computer: VS Code's Ports panel does this automatically, or use
   `ssh -L 8000:localhost:8000 <host>`.
3. Open the printed URL. Every build the server finds is listed at the top of the page, and
   the list is rescanned on every reload. With the server running, dragging a build folder
   from VS Code's explorer also opens it.

The server listens only on the remote machine's localhost, and every request needs the random
token in the printed URL; the token moves into a cookie on the first visit, so reloading
works. This keeps other users of a shared login node out. The server also refuses requests
for any host name other than `localhost`/`127.0.0.1`, and it serves only `primitives.json`
files and the viewer's own files. `--host` makes it listen on another address (the token is
still required).

### 1.4 From any URL

A build served over HTTP opens directly with `index.html?build=<url of primitives.json>`.
If that server is not the one serving the page, it must allow cross-origin requests.

## 2. Linking to builds on GitHub

On GitHub Pages (or with `?ref=` in the address), the viewer reads builds straight from the
repository. GitHub's API lists the `arqade/codes/…/primitives.json` files at a tag, branch or
commit, and `raw.githubusercontent.com` serves them. Every build at that ref is listed at the
top of the page, so a link to one build lets the reader browse the others:

```
https://aknapen.github.io/arqade/viz/?ref=main&code=surface_code&instance=25,1,5
https://aknapen.github.io/arqade/viz/?ref=main                       (just the list)
```

| Parameter | Meaning |
|---|---|
| `ref` | Tag, branch or commit to read the builds from (default `main`). Name a tag or commit in a paper, so the link always shows the builds as they were there while the viewer itself stays current. |
| `code`, `instance` | The build to open: its folder under `arqade/codes` (e.g. `surface_code`) and `n,k,d` (or `[[n,k,d]]`). |
| `repo` | `owner/name` of another repository; by default the one the Pages site belongs to. |

Picking another build from the list puts its link in the address bar, ready to copy. The
parameters need no escaping in LaTeX's `\href`.

Listing builds needs a public repository whose Pages site serves `docs/` (Settings → Pages →
Deploy from a branch → `main`, `/docs`). The list costs one GitHub API call per page load
(cached for the browser session); GitHub allows 60 an hour per reader's address. If the call
fails, a link naming a build still opens that build, just without the list.

## 3. What you can see

A header line summarizes the build: syndromes per round, observables, stages, primitives,
total 2-input gate counts, and the window period if it has window masks. Each build can then
be shown at three levels of detail. Hovering shows details in the side panel:
- a **stage**: its class, its number of primitives, the window bits it reads, the
  observables it updates, and its gate count and logic depth;
- a **primitive**: its stage, its class, the bits it checks, the observables it flips, and
  the decode windows it runs in;
- a **wire**: the primitives that check it or flip it.

| View | Shows |
|---|---|
| **Registers** | One wire per bit of the two-round window, `[prev round \| curr round]`, and per observable, flowing between the stage registers. A dot marks each bit a stage's primitives check; ⊕ marks each observable it toggles. Around the pipeline: the input round, the prev register fed back from the cleaned curr round, the complex flag, the observable accumulator and the subset pass. The original syndromes are held, unmodified, and forwarded to the main decoder only once the complex flag is known, and only if it is set; the output mux then picks the decoder's result or the predecoder's flips. |
| **Primitives** | Syndrome wires pass through the primitives that check them, packed into columns within each stage. Each stage's observable updates sit at its end; click a primitive (or tick *Visualize observable flips*) to see which it flips. |
| **Gates** | One stage: per primitive, the AND of its inputs (and the window enable, for masked builds), the XORs that clear its inputs, and its fire signal; then each observable's XOR tree. Click a multi-input gate to expand it into 2-input gates. |

*Export SVG* saves the current view as a standalone SVG, with the stage
header, wire names and legend drawn into it.

## 4. What the gates model

This follows hardware Arqade (`Arqade._decode_hw` and the stage tables in
`arqade/gpu/tables.py`):

```
fire_i = AND(bits primitive i checks)  [AND enable_i, with window masks]
s'[w]  = s[w] XOR fire_i               for each bit w primitive i checks
o'[k]  = o[k] XOR (XOR of fire_i over the primitives in the stage that flip k)
```

Primitives in a stage share no syndrome bit, so every bit is cleared by at most one
primitive. The gate counts and depths in the stage summaries count 2-input gates.
They are a schematic estimate, not a synthesis result.

## 5. Limitations

- The viewer reads only `primitives.json`. Wires are named by slot (`p3` is slot 3 of the
  prev round), and the number of syndromes per round and of observables are taken from the
  highest index any primitive uses. These match the build's `code.json` whenever every
  syndrome and observable is used by some primitive, which is the normal case.
- Gate counts and depths are schematic estimates from 2-input gates, not synthesis results.

## 6. Files

| File | Purpose |
|---|---|
| `js/netlist.js` | The hardware model: wires, primitives, stages, gate counts, wire ordering |
| `js/render.js` | The three views, as self-contained SVG strings |
| `js/app.js` | The page: loading, toolbar, pan and zoom, selection, search, export |
| `serve.py` | Serves the viewer and the builds on a remote machine (standard library only) |

The scripts are plain (non-module) scripts so the page also works from `file://`.
