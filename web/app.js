"use strict";
/*
 * Commit Archaeologist — web UI (Crazy Concepts #2)
 *
 * Vanilla JS, no framework, no build step, no CDN: works offline from any
 * static server (e.g. `python3 -m http.server` from the repo root, then
 * open /web/). The only network call is ../data/index.json.
 *
 * Data: ../data/index.json (SCHEMA.md, schema v1) — documents are commits,
 * PRs and issues with field weighting already baked into tf/len at ingest
 * (title/message x3, repo + file-path terms weighted, body x1).
 *
 * Retrieval mirrors the Python core exactly:
 *   - Tokenisation: lowercase; split on anything not [a-z0-9_]; snake_case
 *     and camelCase identifiers also emit their sub-tokens alongside the
 *     whole token (sub-token regex identical to retrieval.tokenize,
 *     including digit-run splitting, e.g. "sha256" -> sha256, sha, 256);
 *     tokens shorter than 2 chars and the stopword list below are dropped.
 *   - BM25 with k1 = 1.5, b = 0.75,
 *       idf(t) = ln(1 + (N - df + 0.5) / (df + 0.5))
 *   - TF-IDF cosine with sublinear tf (1 + ln tf) on both sides and
 *     idf(t) = ln((1 + N) / (1 + df)) + 1, document norms computed over
 *     each document's full term vector.
 *   - combined = 0.6 * (bm25 / max bm25 in result set) + 0.4 * cosine.
 *     Repo/type filters narrow the result set before normalisation.
 *
 * Low confidence: because the BM25 part is normalised by the best hit, the
 * top result always scores >= 0.6, so a threshold on `combined` would be
 * meaningless. Confidence is judged on absolute signals instead — the set
 * is flagged low-confidence when the best cosine < MIN_COSINE OR the top
 * document contains fewer than MIN_COVERAGE of the distinct query terms.
 * Closest matches are still shown, labelled weak.
 */

/* ------------------------------------------------------------------ */
/* Tuning constants — single place; identical to the Python core.      */
/* Coordinator: tune MIN_COSINE / MIN_COVERAGE on the real index.      */
/* ------------------------------------------------------------------ */
const K1 = 1.5;               // BM25 term-frequency saturation
const B = 0.75;               // BM25 length normalisation
const W_BM25 = 0.6;           // combined-score weight, normalised BM25
const W_COSINE = 0.4;         // combined-score weight, TF-IDF cosine
const MIN_COSINE = 0.10;      // best TF-IDF cosine below this => weak
const MIN_COVERAGE = 0.5;     // top doc covering < this share of query terms => weak

const INDEX_URL = "../data/index.json";
const MAX_RANKED = 20;        // cards shown in ranked view
const MAX_TIMELINE = 50;      // cards shown across excavation layers
const TRUNCATE_AT = 600;      // excerpt chars shown before "show more"
const MAX_FILES_SHOWN = 8;    // changed paths listed per commit card

const STOPWORDS = new Set((
  "the,a,an,and,or,of,to,in,is,it,for,on,with,as,by,at,from,this,that,be,are," +
  "was,were,will,would,can,could,should,has,have,had,not,but,if,then,else,when," +
  "where,which,who,what,how,all,any,each,other,some,such,no,nor,only,own,same," +
  "so,than,too,very,just,into,over,after,before,between,through,during,out,up," +
  "down,about,against,below,above,under,again,further,once,here,there,why,am," +
  "do,does,did,doing,i,you,he,she,we,they,me,him,her,us,them,my,your,his,its," +
  "our,their"
).split(","));

const TYPE_LABELS = { commit: "Commit", pr: "PR", issue: "Issue" };

const els = {
  form: document.getElementById("search-form"),
  input: document.getElementById("q"),
  button: document.getElementById("search-btn"),
  status: document.getElementById("status"),
  results: document.getElementById("results"),
  breakdownToggle: document.getElementById("breakdown-toggle"),
  repoFilter: document.getElementById("repo-filter"),
  typeFilter: document.getElementById("type-filter"),
  viewRadios: document.querySelectorAll('input[name="view"]'),
  statRepos: document.getElementById("stat-repos"),
  statCommits: document.getElementById("stat-commits"),
  statPrs: document.getElementById("stat-prs"),
  statIssues: document.getElementById("stat-issues"),
  statDocuments: document.getElementById("stat-documents"),
  statGenerated: document.getElementById("stat-generated"),
};

let index = null;        // parsed index.json
let docNorms = [];       // TF-IDF vector norm per document, computed at load
let lastOutcome = null;  // last search outcome, for view/breakdown re-render
let lastQuery = "";

/* ------------------------------------------------------------------ */
/* Tokenisation — must match retrieval.tokenize exactly.               */
/* ------------------------------------------------------------------ */

// Camel-case / acronym / digit-run splitter for one underscore-free piece:
// "CampfireCooking" -> Campfire, Cooking; "HTTPServer" -> HTTP, Server;
// "sha256" -> sha, 256. Identical pattern to the Python core.
const SUB_TOKEN_RE = /[A-Z]+(?=[A-Z][a-z])|[A-Z][a-z]+|[a-z]+|[0-9]+/g;

function keepToken(tok) {
  return tok.length >= 2 && !STOPWORDS.has(tok) && /[a-z0-9]/.test(tok);
}

function tokenize(text) {
  const tokens = [];
  const rawTokens = String(text || "").match(/[A-Za-z0-9_]+/g) || [];
  for (const raw of rawTokens) {
    const whole = raw.toLowerCase();
    if (keepToken(whole)) tokens.push(whole);
    for (const piece of raw.split("_")) {
      if (!piece) continue;
      for (const sub of piece.match(SUB_TOKEN_RE) || []) {
        const lowered = sub.toLowerCase();
        if (lowered !== whole && keepToken(lowered)) tokens.push(lowered);
      }
    }
  }
  return tokens;
}

/* ------------------------------------------------------------------ */
/* Index loading                                                       */
/* ------------------------------------------------------------------ */

function setStatus(html) {
  els.status.innerHTML = html;
}

function fmtNum(v) {
  return typeof v === "number" ? v.toLocaleString("en-US") : "–";
}

function validateIndex(data) {
  if (!data || typeof data !== "object") return false;
  if (data.version !== 1) return false;
  if (!Array.isArray(data.documents)) return false;
  if (!data.df || typeof data.df !== "object") return false;
  return true;
}

async function fetchIndex(url) {
  const res = await fetch(url);
  if (!res.ok) throw new Error("index returned HTTP " + res.status);

  // Stream the body so a large real index shows download progress
  // instead of a frozen page.
  let text;
  if (res.body && res.body.getReader) {
    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    const parts = [];
    let received = 0;
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      received += value.length;
      parts.push(decoder.decode(value, { stream: true }));
      setStatus('<span class="spinner"></span>Loading index… ' +
                (received / 1048576).toFixed(1) + " MB");
    }
    parts.push(decoder.decode());
    text = parts.join("");
  } else {
    text = await res.text();
  }

  setStatus('<span class="spinner"></span>Parsing index…');
  // Yield once so the loading state actually paints before JSON.parse.
  await new Promise((r) => setTimeout(r, 0));
  const data = JSON.parse(text);
  if (!validateIndex(data)) throw new Error("index is not valid (schema v1)");
  return data;
}

function prepareIndex(data) {
  index = data;
  const n = data.documents.length;
  // TF-IDF document norms over each document's full term vector.
  docNorms = data.documents.map((doc) => {
    let sum = 0;
    for (const term in doc.tf) {
      const df = data.df[term] || 0;
      if (df === 0) continue;
      const w = (1 + Math.log(doc.tf[term])) * (Math.log((1 + n) / (1 + df)) + 1);
      sum += w * w;
    }
    return Math.sqrt(sum);
  });

  const stats = data.stats || {};
  els.statRepos.textContent = fmtNum(stats.repos);
  els.statCommits.textContent = fmtNum(stats.commits);
  els.statPrs.textContent = fmtNum(stats.prs);
  els.statIssues.textContent = fmtNum(stats.issues);
  els.statDocuments.textContent = fmtNum(
    stats.documents != null ? stats.documents : n);
  els.statGenerated.textContent = data.generated
    ? String(data.generated).slice(0, 10) : "–";

  populateRepoFilter(data.documents);
}

function populateRepoFilter(documents) {
  const counts = new Map();
  for (const doc of documents) {
    if (doc.repo) counts.set(doc.repo, (counts.get(doc.repo) || 0) + 1);
  }
  const repos = [...counts.keys()].sort((a, b) => a.localeCompare(b));
  for (const repo of repos) {
    const opt = document.createElement("option");
    opt.value = repo;
    opt.textContent = repo + " (" + counts.get(repo).toLocaleString("en-US") + ")";
    els.repoFilter.appendChild(opt);
  }
}

async function loadIndex() {
  els.button.disabled = true;
  setStatus('<span class="spinner"></span>Loading index…');
  try {
    prepareIndex(await fetchIndex(INDEX_URL));
  } catch (err) {
    showError(err);
    return;
  }
  els.button.disabled = false;
  setStatus(fmtNum(index.documents.length) + " documents indexed — ask away.");

  // Restore state from the URL so searches are shareable.
  const params = new URLSearchParams(location.search);
  const view = params.get("view");
  if (view === "timeline" || view === "ranked") setView(view);
  const repo = params.get("repo");
  if (repo && [...els.repoFilter.options].some((o) => o.value === repo)) {
    els.repoFilter.value = repo;
  }
  const type = params.get("type");
  if (type && TYPE_LABELS[type]) els.typeFilter.value = type;

  const q = params.get("q");
  if (q) {
    els.input.value = q;
    runSearch(q);
  } else {
    showEmptyState();
  }
}

function showError(err) {
  els.button.disabled = true;
  setStatus("Index failed to load.");
  els.results.innerHTML =
    '<div class="error-state">' +
    "<p><strong>Could not load the history index.</strong></p>" +
    "<p>Tried <code>../data/index.json</code> (" + escapeHtml(err.message) + ").</p>" +
    "<p>If you opened this file directly from disk, browsers block the fetch — " +
    "serve the repo root instead: <code>python3 -m http.server</code>, then open " +
    "<code>http://localhost:8000/web/</code>. If the index has not been built yet, " +
    "run the ingest pipeline first (see the README).</p>" +
    "</div>";
}

/* ------------------------------------------------------------------ */
/* Retrieval: BM25 + TF-IDF cosine                                     */
/* ------------------------------------------------------------------ */

function currentFilters() {
  return { repo: els.repoFilter.value, type: els.typeFilter.value };
}

function search(query) {
  const queryTokens = tokenize(query);
  const qtf = new Map();
  for (const t of queryTokens) qtf.set(t, (qtf.get(t) || 0) + 1);
  const terms = [...qtf.keys()];
  if (terms.length === 0) {
    return { terms, results: [], totalMatches: 0, lowConfidence: true, reason: "no-terms" };
  }

  const n = index.documents.length;
  const avgLen = index.avg_len || 1;
  const filters = currentFilters();

  // Per-term weights, computed once.
  const termInfo = terms.map((term) => {
    const df = index.df[term] || 0;
    return {
      term,
      df,
      bm25Idf: df ? Math.log(1 + (n - df + 0.5) / (df + 0.5)) : 0,
      tfidfIdf: df ? Math.log((1 + n) / (1 + df)) + 1 : 0,
      qWeight: 0, // filled below
    };
  });
  let qNormSq = 0;
  for (const info of termInfo) {
    info.qWeight = (1 + Math.log(qtf.get(info.term))) * info.tfidfIdf;
    qNormSq += info.qWeight * info.qWeight;
  }
  const qNorm = Math.sqrt(qNormSq);

  const scored = [];
  let totalMatches = 0; // matches before repo/type filters
  for (let i = 0; i < n; i++) {
    const doc = index.documents[i];
    let bm25 = 0;
    let dot = 0;
    const matched = [];
    for (const info of termInfo) {
      const tf = doc.tf[info.term];
      if (!tf) continue;
      matched.push(info.term);
      bm25 += info.bm25Idf *
        (tf * (K1 + 1)) / (tf + K1 * (1 - B + B * (doc.len / avgLen)));
      dot += info.qWeight * (1 + Math.log(tf)) * info.tfidfIdf;
    }
    if (matched.length === 0) continue;
    totalMatches++;
    if (filters.repo && doc.repo !== filters.repo) continue;
    if (filters.type && doc.type !== filters.type) continue;
    const cosine = qNorm > 0 && docNorms[i] > 0 ? dot / (qNorm * docNorms[i]) : 0;
    scored.push({ doc, bm25, cosine, matched });
  }

  if (scored.length === 0) {
    return {
      terms, results: [], totalMatches, lowConfidence: true,
      reason: totalMatches > 0 ? "filtered-out" : "no-matches",
    };
  }

  const maxBm25 = Math.max(...scored.map((s) => s.bm25));
  for (const s of scored) {
    s.normBm25 = maxBm25 > 0 ? s.bm25 / maxBm25 : 0;
    s.combined = W_BM25 * s.normBm25 + W_COSINE * s.cosine;
  }
  scored.sort((a, b) => b.combined - a.combined || b.cosine - a.cosine);
  const results = scored.slice(0, MAX_TIMELINE);

  const top = results[0];
  const coverage = top.matched.length / terms.length;
  const lowConfidence = top.cosine < MIN_COSINE || coverage < MIN_COVERAGE;

  return {
    terms, results, totalMatches, filteredMatches: scored.length,
    lowConfidence, reason: lowConfidence ? "weak" : null, coverage,
  };
}

/* ------------------------------------------------------------------ */
/* Rendering                                                           */
/* ------------------------------------------------------------------ */

function escapeHtml(s) {
  return String(s == null ? "" : s)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

function highlight(escapedText, terms) {
  if (terms.length === 0) return escapedText;
  const pattern = terms
    .slice()
    .sort((a, b) => b.length - a.length)
    .map((t) => t.replace(/[.*+?^${}()|[\]\\]/g, "\\$&"))
    .join("|");
  // Highlight whole words and snake_case sub-tokens, not substrings of
  // longer alphanumeric words (so "app" does not light up "application").
  const re = new RegExp("(?<![A-Za-z0-9])(" + pattern + ")(?![A-Za-z0-9])", "gi");
  return escapedText.replace(re, "<mark>$1</mark>");
}

function docYear(doc) {
  const m = /^(\d{4})/.exec(String(doc.date || ""));
  return m ? m[1] : null;
}

function formatDate(doc) {
  const raw = String(doc.date || "");
  const d = new Date(raw);
  if (!raw || Number.isNaN(d.getTime())) return raw || "undated";
  return d.toLocaleDateString("en-GB", {
    day: "numeric", month: "short", year: "numeric", timeZone: "UTC",
  });
}

function docRef(doc) {
  if (doc.type === "commit" && doc.sha) return String(doc.sha).slice(0, 7);
  if (doc.number != null) return "#" + doc.number;
  return "";
}

function safeUrl(doc) {
  const url = String(doc.url || "");
  return /^https:\/\//.test(url) ? url : null;
}

function breakdownHtml(r) {
  const bm25Part = W_BM25 * r.normBm25;
  const cosinePart = W_COSINE * r.cosine;
  return (
    '<div class="breakdown">' +
      '<div class="bar-row">' +
        '<span class="bar-label">BM25 × ' + W_BM25 + "</span>" +
        '<span class="bar-track"><span class="bar-fill bm25" style="display:block;width:' +
          (r.normBm25 * 100).toFixed(1) + '%"></span></span>' +
        '<span class="bar-value">raw ' + r.bm25.toFixed(3) +
          " · norm " + r.normBm25.toFixed(3) +
          " · +" + bm25Part.toFixed(3) + "</span>" +
      "</div>" +
      '<div class="bar-row">' +
        '<span class="bar-label">TF-IDF cos × ' + W_COSINE + "</span>" +
        '<span class="bar-track"><span class="bar-fill cosine" style="display:block;width:' +
          (Math.min(r.cosine, 1) * 100).toFixed(1) + '%"></span></span>' +
        '<span class="bar-value">cosine ' + r.cosine.toFixed(3) +
          " · +" + cosinePart.toFixed(3) + "</span>" +
      "</div>" +
      '<p class="breakdown-note">combined = ' + W_BM25 + " × " + r.normBm25.toFixed(3) +
        " + " + W_COSINE + " × " + r.cosine.toFixed(3) + " = <strong>" +
        r.combined.toFixed(3) + "</strong>. BM25 is normalised by the best BM25 " +
        "in this (filtered) result set; cosine is absolute (0–1).</p>" +
    "</div>"
  );
}

function resultHtml(r, terms, weak, rank) {
  const doc = r.doc;
  const type = TYPE_LABELS[doc.type] ? doc.type : "commit";
  const full = doc.text || "";
  const truncated = full.length > TRUNCATE_AT;
  const shown = truncated ? full.slice(0, TRUNCATE_AT).trimEnd() + " …" : full;
  const url = safeUrl(doc);
  const ref = docRef(doc);
  const files = Array.isArray(doc.files) ? doc.files : [];

  let filesHtml = "";
  if (files.length) {
    const listed = files.slice(0, MAX_FILES_SHOWN)
      .map((f) => "<code>" + escapeHtml(f) + "</code>").join(" ");
    const more = files.length > MAX_FILES_SHOWN
      ? ' <span class="files-more">+' + (files.length - MAX_FILES_SHOWN) + " more</span>"
      : "";
    filesHtml = '<p class="files"><span class="files-label">Files:</span> ' +
      listed + more + "</p>";
  }

  const citation = url
    ? '<a class="citation" href="' + escapeHtml(url) + '" target="_blank" rel="noopener">' +
      "View " + TYPE_LABELS[type].toLowerCase() + " on GitHub" +
      (ref ? " (" + escapeHtml(ref) + ")" : "") + " ↗</a>"
    : '<span class="citation-missing">No GitHub link in index</span>';

  return (
    '<article class="result type-' + type + (weak ? " weak" : "") + '">' +
      '<div class="result-head">' +
        (rank != null ? '<span class="rank">#' + rank + "</span>" : "") +
        '<span class="badge badge-' + type + '">' + TYPE_LABELS[type] + "</span>" +
        '<span class="repo">' + escapeHtml(doc.repo || "") + "</span>" +
        '<time class="date" datetime="' + escapeHtml(doc.date || "") + '">' +
          escapeHtml(formatDate(doc)) + "</time>" +
        (doc.author
          ? '<span class="author">by ' + escapeHtml(doc.author) + "</span>" : "") +
        (weak ? '<span class="weak-badge">weak match</span>' : "") +
        '<span class="combined" title="Combined score: ' + W_BM25 +
          ' × normalised BM25 + ' + W_COSINE + ' × TF-IDF cosine">' +
          r.combined.toFixed(3) + "</span>" +
      "</div>" +
      '<h3 class="result-title">' +
        highlight(escapeHtml(doc.title || "(untitled)"), terms) + "</h3>" +
      (full
        ? '<p class="excerpt" data-full="' + escapeHtml(full) + '">' +
          highlight(escapeHtml(shown), terms) + "</p>"
        : "") +
      (truncated
        ? '<button type="button" class="expand-btn">Show full excerpt (' +
          full.length.toLocaleString("en-US") + " chars)</button>"
        : "") +
      filesHtml +
      '<div class="result-foot">' + citation +
        '<span class="matched">matched: ' +
          r.matched.map((t) => "<code>" + escapeHtml(t) + "</code>").join(" ") +
        "</span>" +
      "</div>" +
      (els.breakdownToggle.checked ? breakdownHtml(r) : "") +
    "</article>"
  );
}

function timelineHtml(results, terms, weak) {
  // Same hits, oldest first, grouped into yearly "layers". Undated
  // documents go in a final layer rather than being dropped.
  const sorted = results.slice().sort((a, b) => {
    const da = String(a.doc.date || "");
    const db = String(b.doc.date || "");
    if (!da && !db) return b.combined - a.combined;
    if (!da) return 1;
    if (!db) return -1;
    return da < db ? -1 : da > db ? 1 : b.combined - a.combined;
  });

  let html = "";
  let openYear; // undefined = no layer open yet
  for (const r of sorted) {
    const year = docYear(r.doc) || "Undated";
    if (year !== openYear) {
      if (openYear !== undefined) html += "</div></section>";
      const count = sorted.filter((s) => (docYear(s.doc) || "Undated") === year).length;
      html += '<section class="layer" aria-label="Layer ' + escapeHtml(year) + '">' +
        '<h2 class="layer-title"><span class="layer-year">' + escapeHtml(year) +
        '</span><span class="layer-count">' + count +
        (count === 1 ? " find" : " finds") + "</span></h2>" +
        '<div class="layer-body">';
      openYear = year;
    }
    html += resultHtml(r, terms, weak, null);
  }
  if (openYear !== undefined) html += "</div></section>";
  return html;
}

function showEmptyState() {
  els.results.innerHTML =
    '<div class="empty-state">' +
    "<p><strong>Every line of code has a past. Dig for it.</strong></p>" +
    "<p>Results are the commits, PRs and issues that best explain your question, " +
    "each linked to GitHub. Try an example above, or name a repo, a file, a feature " +
    "or a decision — identifiers work well because <code>snake_case</code> and " +
    "<code>camelCase</code> are split into searchable parts. Switch to " +
    "<strong>Excavation layers</strong> to read the finds oldest-first, year by year.</p>" +
    '<p class="hint">Keyboard: Enter to search, <kbd>/</kbd> to jump back to the search box.</p>' +
    "</div>";
}

function currentView() {
  const checked = document.querySelector('input[name="view"]:checked');
  return checked ? checked.value : "ranked";
}

function setView(view) {
  for (const radio of els.viewRadios) radio.checked = radio.value === view;
}

function render(query, outcome) {
  const { terms, results, lowConfidence, reason } = outcome;
  lastOutcome = outcome;
  lastQuery = query;

  if (reason === "no-terms") {
    setStatus("No searchable terms in that query.");
    els.results.innerHTML =
      '<div class="empty-state"><p><strong>That query has no searchable terms</strong> — ' +
      "it was empty, or only stopwords and single letters. Try naming a repo, file, " +
      "feature or decision.</p></div>";
    return;
  }

  if (results.length === 0 && reason === "filtered-out") {
    setStatus("0 results after filters for “" + query + "”");
    els.results.innerHTML =
      '<div class="low-confidence"><h2>The filters hid every find.</h2>' +
      "<p>" + outcome.totalMatches.toLocaleString("en-US") +
      " document(s) match, but none in the selected repo/type. " +
      '<button type="button" class="clear-filters-btn">Clear filters</button></p></div>';
    return;
  }

  if (results.length === 0) {
    setStatus("0 results for “" + query + "”");
    els.results.innerHTML =
      '<div class="low-confidence"><h2>The history doesn’t seem to cover that.</h2>' +
      "<p>No indexed commit, PR or issue contains " +
      terms.map((t) => "<code>" + escapeHtml(t) + "</code>").join(", ") +
      ". This is keyword retrieval over what was written down, so try the words " +
      "the history itself would use — a repo name, a file name, or an identifier.</p></div>";
    return;
  }

  const view = currentView();
  const shown = view === "timeline" ? results : results.slice(0, MAX_RANKED);
  const filters = currentFilters();
  const filterNote = (filters.repo || filters.type)
    ? " · filtered" : "";
  setStatus(
    "Showing " + shown.length + " of " +
    outcome.filteredMatches.toLocaleString("en-US") + " matching documents for “" +
    query + "”" + filterNote +
    (view === "timeline" ? " · oldest first" : ""));

  let html = "";
  if (lowConfidence) {
    html +=
      '<div class="low-confidence"><h2>Low confidence — the history doesn’t seem to cover this well.</h2>' +
      "<p>The closest matches are below, labelled weak. Best TF-IDF cosine " +
      results[0].cosine.toFixed(3) + " (threshold " + MIN_COSINE.toFixed(2) +
      "), top document contains " + results[0].matched.length + " of " + terms.length +
      " query terms. Treat these as starting points, not answers — or rephrase with " +
      "the vocabulary the commits use.</p></div>";
  }

  html += view === "timeline"
    ? timelineHtml(shown, terms, lowConfidence)
    : shown.map((r, i) => resultHtml(r, terms, lowConfidence, i + 1)).join("");
  els.results.innerHTML = html;
}

/* ------------------------------------------------------------------ */
/* Wiring                                                              */
/* ------------------------------------------------------------------ */

function syncUrl(query) {
  const url = new URL(location.href);
  if (query) url.searchParams.set("q", query);
  else url.searchParams.delete("q");
  const view = currentView();
  if (view !== "ranked") url.searchParams.set("view", view);
  else url.searchParams.delete("view");
  const filters = currentFilters();
  if (filters.repo) url.searchParams.set("repo", filters.repo);
  else url.searchParams.delete("repo");
  if (filters.type) url.searchParams.set("type", filters.type);
  else url.searchParams.delete("type");
  history.replaceState(null, "", url);
}

function runSearch(query) {
  const q = query.trim();
  if (!index) return;
  if (!q) {
    lastOutcome = null;
    lastQuery = "";
    setStatus(fmtNum(index.documents.length) + " documents indexed — ask away.");
    showEmptyState();
    syncUrl("");
    return;
  }
  render(q, search(q));
  syncUrl(q);
}

els.form.addEventListener("submit", (e) => {
  e.preventDefault();
  runSearch(els.input.value);
});

document.querySelectorAll(".chip").forEach((chip) => {
  chip.addEventListener("click", () => {
    els.input.value = chip.textContent.trim();
    runSearch(els.input.value);
    els.input.focus();
  });
});

// View / breakdown changes only re-render the current outcome; filter
// changes re-run retrieval because they change the normalised result set.
for (const radio of els.viewRadios) {
  radio.addEventListener("change", () => {
    if (lastOutcome && lastOutcome.results.length) render(lastQuery, lastOutcome);
    syncUrl(lastQuery);
  });
}

els.breakdownToggle.addEventListener("change", () => {
  if (lastOutcome && lastOutcome.results.length) render(lastQuery, lastOutcome);
});

for (const select of [els.repoFilter, els.typeFilter]) {
  select.addEventListener("change", () => {
    if (els.input.value.trim()) runSearch(els.input.value);
    else syncUrl("");
  });
}

els.results.addEventListener("click", (e) => {
  const clearBtn = e.target.closest(".clear-filters-btn");
  if (clearBtn) {
    els.repoFilter.value = "";
    els.typeFilter.value = "";
    runSearch(els.input.value);
    return;
  }
  const btn = e.target.closest(".expand-btn");
  if (!btn) return;
  const excerpt = btn.parentElement.querySelector(".excerpt");
  const terms = lastOutcome && lastOutcome.terms ? lastOutcome.terms : [];
  excerpt.innerHTML = highlight(escapeHtml(excerpt.dataset.full), terms);
  btn.remove();
});

document.addEventListener("keydown", (e) => {
  if (e.key === "/" && !e.metaKey && !e.ctrlKey && !e.altKey) {
    const tag = document.activeElement && document.activeElement.tagName;
    if (tag !== "INPUT" && tag !== "TEXTAREA" && tag !== "SELECT") {
      e.preventDefault();
      els.input.focus();
      els.input.select();
    }
  }
});

loadIndex();
