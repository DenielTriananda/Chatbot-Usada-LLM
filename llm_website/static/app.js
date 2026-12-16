/* Usada AI — UI chat RAG (tanpa framework) */
(() => {
  "use strict";
  const $ = (s, el = document) => el.querySelector(s);
  const app = $("#app"), thread = $("#thread"), scroller = $("#scroller"), input = $("#input");
  const btnSend = $("#btnSend");

  const ICON = {
    copy: '<svg viewBox="0 0 20 20"><rect x="7" y="7" width="9.5" height="9.5" rx="2"/><path d="M13 7V5a1.5 1.5 0 0 0-1.5-1.5h-6A1.5 1.5 0 0 0 4 5v6.5A1.5 1.5 0 0 0 5.5 13H7"/></svg>',
    check: '<svg viewBox="0 0 20 20"><path d="M4.5 10.5l3.5 3.5 7.5-8"/></svg>',
    retry: '<svg viewBox="0 0 20 20"><path d="M16 10a6 6 0 1 1-1.8-4.3M16 3.5v3.5h-3.5"/></svg>',
    up: '<svg viewBox="0 0 20 20"><path d="M6.5 9l3-5.5c1.2 0 2 .9 2 2V8h3.6a1.5 1.5 0 0 1 1.5 1.8l-1 5a1.5 1.5 0 0 1-1.5 1.2H6.5zM6.5 9H4v7h2.5"/></svg>',
    down: '<svg viewBox="0 0 20 20"><path d="M13.5 11l-3 5.5c-1.2 0-2-.9-2-2V12H4.9a1.5 1.5 0 0 1-1.5-1.8l1-5A1.5 1.5 0 0 1 5.9 4h7.6zM13.5 11H16V4h-2.5"/></svg>',
    trash: '<svg viewBox="0 0 20 20"><path d="M4 6h12M8 6V4.5h4V6M6 6l.7 10h6.6L14 6"/></svg>',
    chev: '<svg class="chev" viewBox="0 0 20 20"><path d="M7.5 5l5 5-5 5"/></svg>',
    search: '<svg viewBox="0 0 20 20"><circle cx="9" cy="9" r="5.5"/><path d="M13 13l3.5 3.5"/></svg>',
    book: '<svg viewBox="0 0 20 20"><path d="M5 3.5h8.5a1.5 1.5 0 0 1 1.5 1.5v11.5H6.5A1.5 1.5 0 0 1 5 15zM5 15a1.5 1.5 0 0 1 1.5-1.5H15"/></svg>',
    warn: '<svg viewBox="0 0 20 20"><path d="M10 3.5l7 12.5H3zM10 8.5v3.5M10 14.2v.1"/></svg>',
    pdf: '<svg viewBox="0 0 20 20"><path d="M5.5 2.5h6l4 4v10a1 1 0 0 1-1 1h-9a1 1 0 0 1-1-1v-13a1 1 0 0 1 1-1z"/><path d="M11.5 2.5v4h4"/></svg>',
    ext: '<svg viewBox="0 0 20 20"><path d="M11 3.5h5.5V9M16.5 3.5L9 11M14 12v3.5a1 1 0 0 1-1 1H4.5a1 1 0 0 1-1-1V7a1 1 0 0 1 1-1H8"/></svg>',
    dl: '<svg viewBox="0 0 20 20"><path d="M10 3.5v9M6 8.5l4 4 4-4M4 16.5h12"/></svg>',
    leaf: '<svg viewBox="0 0 20 20"><path d="M4 16c0-7 4-11.5 12-12-.5 8-5 12-12 12zM4 16l6-6"/></svg>',
  };

  const SUGGESTIONS = [
    "Ramuan apa saja untuk mengobati sakit perut?",
    "Apa isi lontar Taru Pramana?",
    "Bagaimana Usada Rare menangani anak yang demam?",
    "Tanaman apa yang dipakai sebagai penawar racun?",
  ];

  // ---------------- state ----------------
  const LS = { chats: "usada.chats", filter: "usada.filter", sb: "usada.sb" };
  const load = (k, d) => { try { return JSON.parse(localStorage.getItem(k)) ?? d; } catch { return d; } };
  const save = (k, v) => { try { localStorage.setItem(k, JSON.stringify(v)); } catch {} };

  let chats = load(LS.chats, []);
  let current = null;             // chat aktif
  let streaming = null;           // AbortController
  let info = { documents: [] };
  let filter = new Set(load(LS.filter, []));
  const panel = { mode: null, pid: null, tab: "id", data: null, terms: [], srcEl: null, back: null };

  const uid = () => Math.random().toString(36).slice(2, 10) + Date.now().toString(36);
  const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  const persist = () => save(LS.chats, chats.slice(0, 100));

  function toast(msg) {
    const t = $("#toast"); t.textContent = msg; t.hidden = false;
    clearTimeout(toast._t); toast._t = setTimeout(() => (t.hidden = true), 1800);
  }

  // ---------------- init ----------------
  function greeting() {
    const h = new Date().getHours();
    const waktu = h < 11 ? "pagi" : h < 15 ? "siang" : h < 18 ? "sore" : "malam";
    return `Selamat ${waktu}, Om Swastyastu`;
  }

  async function init() {
    $("#greetText").textContent = greeting();
    if (load(LS.sb, false) || innerWidth <= 760) app.classList.add("sb-collapsed");
    renderSuggestions();
    renderChatList();
    newChat(true);
    try {
      info = await (await fetch("/api/info")).json();
      document.title = info.app;
      $("#brandName").textContent = info.app;
      $("#modelInfo").innerHTML = info.llm_enabled
        ? `<b>Chatbot LLM</b><br>`
        : `<b>Mode kutipan</b> (LLM belum diatur)<br>${info.jumlah_page} paragraf · ${info.documents.length} lontar`;
      const names = new Set(info.documents.map((d) => d.dokumen));
      filter = new Set([...filter].filter((d) => names.has(d)));
      renderFilter();
    } catch (e) {
      $("#modelInfo").textContent = "Server tidak terhubung";
    }
    route();
  }

  function renderSuggestions() {
    $("#suggestions").innerHTML = SUGGESTIONS.map((s) => `<button class="suggestion">${ICON.leaf}<span>${esc(s)}</span></button>`).join("");
    $("#suggestions").onclick = (e) => {
      const b = e.target.closest(".suggestion"); if (!b) return;
      input.value = b.textContent.trim(); autosize(); send();
    };
  }

  // ---------------- sidebar / riwayat ----------------
  function renderChatList() {
    const list = $("#chatList");
    const items = chats.filter((c) => c.messages.length);
    if (!items.length) { list.innerHTML = '<div class="chat-empty">Belum ada percakapan</div>'; return; }
    list.innerHTML = items.map((c) => `
      <div class="chat-item ${current && c.id === current.id ? "active" : ""}" data-id="${c.id}">
        <span class="t">${esc(c.title)}</span>
        <button class="icon-btn del" title="Hapus" data-del="${c.id}">${ICON.trash}</button>
      </div>`).join("");
  }
  $("#chatList").onclick = (e) => {
    const del = e.target.closest("[data-del]");
    if (del) {
      e.stopPropagation();
      chats = chats.filter((c) => c.id !== del.dataset.del); persist();
      if (current && current.id === del.dataset.del) newChat(); else renderChatList();
      return;
    }
    const it = e.target.closest(".chat-item");
    if (it) { openChat(it.dataset.id); if (innerWidth <= 760) setSidebar(false); }
  };

  function setSidebar(open) {
    app.classList.toggle("sb-collapsed", !open);
    if (innerWidth > 760) save(LS.sb, !open);
  }
  $("#btnCollapse").onclick = () => setSidebar(false);
  $("#btnOpenSb").onclick = () => setSidebar(true);
  $("#scrim").onclick = () => setSidebar(false);
  $("#btnNew").onclick = $("#btnNew2").onclick = () => { newChat(false); if (innerWidth <= 760) setSidebar(false); };
  $("#btnTheme").onclick = () => {
    const cur = document.documentElement.dataset.theme || (matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light");
    const next = cur === "dark" ? "light" : "dark";
    document.documentElement.dataset.theme = next;
    try { localStorage.setItem("usada.theme", next); } catch {}
  };

  function newChat(keepRoute = false) {
    if (streaming) streaming.abort();
    current = { id: uid(), title: "Percakapan baru", created: Date.now(), messages: [] };
    chats.unshift(current);
    chats = chats.filter((c) => c === current || c.messages.length);
    if (keepRoute) { renderThread(); renderChatList(); return; }
    if (location.hash) history.replaceState(null, "", location.pathname);
    renderThread(); renderChatList(); setView("chat"); input.focus();
  }

  function openChat(id) {
    if (streaming) streaming.abort();
    const c = chats.find((x) => x.id === id); if (!c) return;
    chats = chats.filter((x) => x.messages.length || x === c);
    current = c;
    if (location.hash) history.replaceState(null, "", location.pathname);
    renderThread(); renderChatList(); setView("chat");
  }

  // ---------------- render thread ----------------
  function renderThread() {
    thread.innerHTML = "";
    app.classList.toggle("empty", !current.messages.length);
    $("#chatTitle").textContent = current.messages.length ? current.title : "";
    current.messages.forEach((m, i) => {
      if (m.role === "user") thread.appendChild(userEl(m));
      else thread.appendChild(assistantEl(m, i));
    });
    requestAnimationFrame(() => (scroller.scrollTop = scroller.scrollHeight));
  }

  function userEl(m) {
    const d = document.createElement("div");
    d.className = "msg user";
    const note = m.filter?.length ? `<span class="filter-note">Dibatasi ke: ${esc(m.filter.join(", "))}</span>` : "";
    d.innerHTML = `<div class="bubble">${esc(m.content)}${note}</div>`;
    return d;
  }

  function assistantEl(m, idx) {
    const d = document.createElement("div");
    d.className = "msg assistant";
    d.innerHTML = `<div class="steps-slot"></div><div class="md"></div><div class="sources"></div><div class="actions"></div>`;
    d._msg = m;
    fillAssistant(d, m, idx, false);
    return d;
  }

  function fillAssistant(el, m, idx, live) {
    const md = $(".md", el);
    if (m.error) md.innerHTML = `<div class="err">${esc(m.error)}</div>`;
    else md.innerHTML = renderMarkdown(m.content || "", m.sources || [], live);
    renderSteps(el, m);
    if (!live) { renderSources(el, m); renderActions(el, m, idx); }
  }

  function renderSteps(el, m) {
    const slot = $(".steps-slot", el);
    if (!m.sources?.length) { slot.innerHTML = ""; return; }
    const docs = [...new Set(m.sources.map((s) => s.dokumen))];
    const rewritten = m.query && m.query !== m.question;
    slot.innerHTML = `
      <details class="steps">
        <summary>${ICON.search}<span>Membaca ${m.sources.length} paragraf dari ${docs.length} lontar</span>${ICON.chev}</summary>
        <div class="steps-body">
          ${m.pipeline || m.store ? `Pencarian makna: <code>FAISS</code> · data paragraf: <code>ChromaDB</code> · kata kunci: <code>BM25</code> (LangChain), digabung RRF<br>` : ""}
          ${rewritten ? `Kueri pencarian: <code>${esc(m.query)}</code><br>` : ""}
          ${m.sources.map((s) => `[${s.n}] ${esc(s.dokumen)} · lembar ${esc(s.folio || "-")}` +
            (s.similarity != null ? ` · kemiripan ${s.similarity.toFixed(2)}` : "") +
            (s.bm25_rank ? ` · kata kunci #${s.bm25_rank}` : "")).join("<br>")}
        </div>
      </details>`;
  }

  // [1] / [1, 2] / [1][3] -> chip sitasi
  // [1], [1, 2], dan gaya model lain: 【1】, 【1†sumber】, ［1］
  const CITE_RE = /[\[【［]\s*(\d{1,2}(?:\s*[,;、]\s*\d{1,2})*)\s*(?:†[^\]】］]*)?[\]】］](?!\()/g;
  function renderMarkdown(text, sources, live) {
    const prepped = text.replace(CITE_RE, (_, g) => g.split(/[,;、]/).map((n) => `⁣C${n.trim()}⁣`).join(""));
    let html;
    if (window.marked && window.DOMPurify) {
      html = DOMPurify.sanitize(marked.parse(prepped, { breaks: false, gfm: true }));
    } else {
      html = prepped.split(/\n{2,}/).map((p) => `<p>${esc(p).replace(/\n/g, "<br>")}</p>`).join("");
    }
    const nums = new Set(sources.map((s) => s.n));
    html = html.replace(/⁣C(\d+)⁣/g, (_, n) => {
      n = +n;
      return nums.has(n) ? `<button class="cite" data-n="${n}">${n}</button>` : `<span class="cite missing">${n}</span>`;
    });
    if (live) {
      html = html.replace(/(<\/(?:p|li|h\d|blockquote|td)>\s*(?:<\/(?:ul|ol|table|tbody|tr)>\s*)*)$/, '<span class="caret"></span>$1');
      if (!html.includes("caret")) html += '<span class="caret"></span>';
    }
    return html;
  }

  function citedNums(m) {
    const s = new Set();
    for (const x of (m.content || "").matchAll(CITE_RE)) x[1].split(/[,;、]/).forEach((n) => s.add(+n));
    return s;
  }

  function srcCard(s) {
    return `<button class="src-card" data-n="${s.n}" data-pid="${esc(s.id)}">
      <div class="top"><span class="num">${s.n}</span><span class="doc">${esc(s.dokumen)}</span></div>
      <div class="meta">Lembar ${esc(s.folio || "-")} · Paragraf ${s.page}${s.machine_translated ? '<span class="badge">terjemahan mesin</span>' : ""}</div>
      <div class="snip">${esc(s.snippet)}</div>
    </button>`;
  }

  function renderSources(el, m) {
    const box = $(".sources", el);
    if (!m.sources?.length || m.error) { box.innerHTML = ""; return; }
    const cited = citedNums(m);
    const main = m.sources.filter((s) => cited.has(s.n));
    const rest = m.sources.filter((s) => !cited.has(s.n));
    if (!main.length) {
      // jawaban tidak merujuk sumber (mis. "tidak ditemukan di korpus"): jangan tampilkan seolah-olah sumber
      box.innerHTML = `<button class="src-more">Tampilkan ${rest.length} paragraf yang dibaca (tidak dirujuk)</button>
        <div class="src-grid extra" hidden>${rest.map(srcCard).join("")}</div>`;
      const mb = $(".src-more", box);
      mb.onclick = () => { const g = $(".src-grid.extra", box); g.hidden = !g.hidden; mb.textContent = g.hidden ? `Tampilkan ${rest.length} paragraf yang dibaca (tidak dirujuk)` : "Sembunyikan"; };
      return;
    }
    box.innerHTML = `
      <div class="src-head">${ICON.book}<span>Sumber${cited.size ? " yang dirujuk" : ""}</span></div>
      <div class="src-grid">${main.map(srcCard).join("")}</div>
      ${rest.length ? `<button class="src-more">+ ${rest.length} paragraf lain yang dibaca</button>
        <div class="src-grid extra" hidden>${rest.map(srcCard).join("")}</div>` : ""}`;
    const more = $(".src-more", box);
    if (more) more.onclick = () => { const g = $(".src-grid.extra", box); g.hidden = !g.hidden; more.textContent = g.hidden ? `+ ${rest.length} paragraf lain yang dibaca` : "Sembunyikan"; };
  }

  function renderActions(el, m, idx) {
    const box = $(".actions", el);
    if (m.error) {
      box.innerHTML = `<button class="icon-btn" data-act="retry" title="Coba lagi">${ICON.retry}</button>`;
    } else {
      const isLast = idx === current.messages.length - 1;
      box.innerHTML = `
        <button class="icon-btn" data-act="copy" title="Salin">${ICON.copy}</button>
        ${isLast ? `<button class="icon-btn" data-act="retry" title="Buat ulang">${ICON.retry}</button>` : ""}
        <button class="icon-btn ${m.feedback === 1 ? "on" : ""}" data-act="up" title="Jawaban bagus">${ICON.up}</button>
        <button class="icon-btn ${m.feedback === -1 ? "on" : ""}" data-act="down" title="Jawaban kurang tepat">${ICON.down}</button>
        ${m.ms ? `<span class="meta-time">${(m.ms / 1000).toFixed(1)} dtk</span>` : ""}`;
    }
    box.onclick = (e) => {
      const b = e.target.closest("[data-act]"); if (!b) return;
      const act = b.dataset.act;
      if (act === "copy") {
        const txt = (m.content || "") + (m.sources?.length ? "\n\nSumber:\n" + m.sources.map((s) => `[${s.n}] ${s.dokumen}, lembar ${s.folio || "-"} (paragraf ${s.page})`).join("\n") : "");
        navigator.clipboard?.writeText(txt).then(() => { b.innerHTML = ICON.check; setTimeout(() => (b.innerHTML = ICON.copy), 1400); });
      } else if (act === "retry") {
        regenerate(idx);
      } else {
        const v = act === "up" ? 1 : -1;
        m.feedback = m.feedback === v ? 0 : v; persist();
        renderActions(el, m, idx);
        if (m.feedback) {
          fetch("/api/feedback", { method: "POST", headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ rating: v, question: m.question || "", answer: m.content || "", sources: (m.sources || []).map((s) => s.id) }) }).catch(() => {});
          toast("Terima kasih atas masukannya");
        }
      }
    };
  }

  // ---------------- kirim & streaming ----------------
  function autosize() {
    input.style.height = "auto";
    input.style.height = Math.min(input.scrollHeight, 220) + "px";
    btnSend.disabled = !streaming && !input.value.trim();
  }
  input.addEventListener("input", autosize);
  input.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey && !e.isComposing) { e.preventDefault(); if (!streaming) send(); }
  });
  $("#composer").onsubmit = (e) => { e.preventDefault(); streaming ? streaming.abort() : send(); };

  function setStreaming(ctrl) {
    streaming = ctrl;
    btnSend.classList.toggle("stop", !!ctrl);
    btnSend.title = ctrl ? "Hentikan" : "Kirim (Enter)";
    autosize();
  }

  function send() {
    const q = input.value.trim();
    if (!q || streaming) return;
    input.value = ""; autosize();
    if (!current.messages.length) current.title = q.length > 60 ? q.slice(0, 57) + "…" : q;
    current.messages.push({ role: "user", content: q, filter: filter.size ? [...filter] : undefined });
    chats = [current, ...chats.filter((c) => c !== current)];
    persist();
    renderThread(); renderChatList();
    ask();
  }

  function regenerate(idx) {
    if (streaming) return;
    current.messages.splice(idx);
    persist(); renderThread(); ask();
  }

  async function ask() {
    const history = current.messages.map((m) => ({ role: m.role, content: m.content || "" }));
    const lastUser = current.messages[current.messages.length - 1];
    const m = { role: "assistant", content: "", question: lastUser.content };
    current.messages.push(m);
    const idx = current.messages.length - 1;
    const el = assistantEl(m, idx);
    $(".md", el).innerHTML = `<div class="status"><span class="spinner"></span><span>Mencari di ${info.documents.length || 30} lontar…</span></div>`;
    $(".actions", el).innerHTML = "";
    thread.appendChild(el);
    scrollToBottom(true);

    const ctrl = new AbortController();
    setStreaming(ctrl);
    let raf = 0;
    const paint = () => { raf = 0; fillAssistant(el, m, idx, true); scrollToBottom(); };

    try {
      const res = await fetch("/api/chat", {
        method: "POST", signal: ctrl.signal, headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ messages: history, dokumen: lastUser.filter || null }),
      });
      if (!res.ok) throw new Error(`Server membalas ${res.status}`);
      const reader = res.body.getReader(), dec = new TextDecoder();
      let buf = "";
      while (true) {
        const { value, done } = await reader.read();
        if (done) break;
        buf += dec.decode(value, { stream: true });
        let cut;
        while ((cut = buf.indexOf("\n\n")) >= 0) {
          const block = buf.slice(0, cut); buf = buf.slice(cut + 2);
          const ev = /^event: (.+)$/m.exec(block)?.[1];
          const data = /^data: (.*)$/m.exec(block)?.[1];
          if (!ev || data == null) continue;
          const d = JSON.parse(data);
          if (ev === "sources") {
            m.sources = d.sources; m.query = d.query; m.pipeline = d.pipeline;
            $(".md", el).innerHTML = `<div class="status"><span class="spinner"></span><span>Menyusun jawaban…</span></div>`;
            renderSteps(el, m);
          } else if (ev === "token") {
            m.content += d.t;
            if (!raf) raf = requestAnimationFrame(paint);
          } else if (ev === "done") {
            m.ms = d.ms;
          } else if (ev === "error") {
            m.error = d.message;
          }
        }
      }
    } catch (e) {
      if (e.name !== "AbortError") m.error = "Gagal terhubung: " + e.message;
      else if (!m.content) m.content = "_Dihentikan._";
    } finally {
      cancelAnimationFrame(raf);
      setStreaming(null);
      if (!m.content && !m.error) m.error = "Tidak ada jawaban dari model.";
      persist();
      fillAssistant(el, m, idx, false);
      // perbarui tombol "buat ulang" pada jawaban sebelumnya
      [...thread.querySelectorAll(".msg.assistant")].forEach((x) => { if (x !== el && x._msg) renderActions(x, x._msg, current.messages.indexOf(x._msg)); });
    }
  }

  function scrollToBottom(force) {
    const near = scroller.scrollHeight - scroller.scrollTop - scroller.clientHeight < 160;
    if (force || near) scroller.scrollTop = scroller.scrollHeight;
  }

  // ---------------- interaksi sitasi ----------------
  function sourceFromEvent(target) {
    const msgEl = target.closest(".msg.assistant");
    if (!msgEl || !msgEl._msg?.sources) return null;
    const n = +target.dataset.n;
    return { msgEl, src: msgEl._msg.sources.find((s) => s.n === n), msg: msgEl._msg };
  }

  thread.addEventListener("click", (e) => {
    const t = e.target.closest(".cite[data-n], .src-card");
    if (!t) return;
    const r = sourceFromEvent(t);
    if (!r?.src) return;
    hideTooltip();
    openPassage(r.src.id, { terms: termsOf(r.msg.question || ""), msgEl: r.msgEl, n: r.src.n });
  });

  const tip = $("#tooltip");
  thread.addEventListener("mouseover", (e) => {
    const t = e.target.closest(".cite[data-n]");
    if (!t) return;
    const r = sourceFromEvent(t); if (!r?.src) return;
    const s = r.src;
    $$(`.src-card[data-n="${s.n}"]`, r.msgEl).forEach((c) => c.classList.add("lit"));
    tip.innerHTML = `<div class="tt-doc">[${s.n}] ${esc(s.dokumen)}</div>
      <div class="tt-meta">Lembar ${esc(s.folio || "-")} · Paragraf ${s.page}${s.machine_translated ? " · terjemahan mesin" : ""}</div>
      <div class="tt-snip">${esc(s.snippet)}</div>`;
    tip.hidden = false;
    const b = t.getBoundingClientRect(), w = tip.offsetWidth, h = tip.offsetHeight;
    tip.style.left = Math.max(8, Math.min(innerWidth - w - 8, b.left + b.width / 2 - w / 2)) + "px";
    tip.style.top = (b.top - h - 8 < 8 ? b.bottom + 8 : b.top - h - 8) + "px";
  });
  thread.addEventListener("mouseout", (e) => { if (e.target.closest(".cite")) hideTooltip(); });
  function hideTooltip() { tip.hidden = true; $$(".src-card.lit").forEach((c) => c.classList.remove("lit")); }
  function $$(s, el = document) { return [...el.querySelectorAll(s)]; }

  function termsOf(q) {
    const stop = new Set("yang dan di ke dari untuk dengan pada adalah itu ini apa saja bagaimana menurut tentang apakah jelaskan sebutkan isi cara untuk".split(" "));
    return [...new Set(q.toLowerCase().match(/[a-zà-ɏ]{3,}/g) || [])].filter((w) => !stop.has(w));
  }

  // ---------------- panel dokumen ----------------
  function openPanel() { app.classList.add("panel-open"); $("#panel").setAttribute("aria-hidden", "false"); }
  function closePanel() {
    app.classList.remove("panel-open"); $("#panel").setAttribute("aria-hidden", "true");
    $$(".src-card.current").forEach((c) => c.classList.remove("current"));
    panel.mode = null;
  }
  $("#pClose").onclick = closePanel;
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape") { if (!$("#filterPop").hidden) toggleFilter(false); else if (panel.mode) closePanel(); }
  });

  async function openPassage(pid, opts = {}) {
    if (opts.terms) panel.terms = opts.terms;
    if (opts.msgEl) {
      $$(".src-card.current").forEach((c) => c.classList.remove("current"));
      $$(`.src-card[data-n="${opts.n}"]`, opts.msgEl).forEach((c) => c.classList.add("current"));
    }
    panel.back = opts.back || null;
    panel.mode = "passage"; panel.pid = pid;
    openPanel();
    $("#pBack").hidden = !panel.back;
    $("#pFoot").hidden = false;
    $("#pBody").className = "panel-body"; $("#pBody").innerHTML = '<div class="status"><span class="spinner"></span>Memuat…</div>';
    try {
      const res = await fetch("/api/passage/" + encodeURIComponent(pid));
      if (!res.ok) throw new Error(res.status);
      panel.data = await res.json();
    } catch (e) {
      $("#pBody").innerHTML = `<div class="err">Gagal memuat paragraf (${esc(e.message)})</div>`; return;
    }
    panel.data.pdf_view = panel.data.asli_url || panel.data.pdf_url;
    renderPassage();
  }

  function highlight(text, terms) {
    let html = esc(text);
    if (!terms?.length) return html;
    const re = new RegExp("(" + terms.map((t) => t.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")).join("|") + ")", "gi");
    return html.replace(re, "<mark>$1</mark>");
  }

  function renderPassage() {
    // panel sumber = PDF asli lontar, langsung di halaman tempat paragraf itu berada
    const d = panel.data;
    const hal = (d.halaman_pdf || [])[0];
    $("#pTitle").textContent = d.dokumen;
    $("#pSub").textContent = `Lembar ${d.folio || "-"}` + (d.asli_url && hal ? ` · halaman ${hal}` : "");
    $("#pPos").textContent = d.asli_url && hal ? `Halaman ${hal}` : `${d.page} / ${d.total}`;
    const open = $("#pOpen");
    open.hidden = !d.pdf_view; if (d.pdf_view) open.href = d.pdf_view;
    $("#pPrev").disabled = !d.prev_id; $("#pNext").disabled = !d.next_id;
    const body = $("#pBody");
    if (!d.pdf_view) {
      body.className = "panel-body";
      body.innerHTML = `<div class="callout">${ICON.warn}<div>PDF asli lontar ini tidak ditemukan. Pastikan folder <b>Dataset</b> berisi PDF
        <b>${esc(d.dokumen)}.pdf</b>.</div></div>`;
      return;
    }
    body.className = "panel-body pdf";
    body.innerHTML = (d.asli_url ? "" : `<div class="pdf-note">PDF asli tidak ditemukan di folder Dataset, jadi yang ditampilkan PDF hasil korpus.</div>`) +
      `<iframe title="PDF ${esc(d.dokumen)}" src="${esc(d.pdf_view)}"></iframe>`;
  }

  $("#pPrev").onclick = () => panel.data?.prev_id && openPassage(panel.data.prev_id, { back: panel.back });
  $("#pNext").onclick = () => panel.data?.next_id && openPassage(panel.data.next_id, { back: panel.back });
  $("#pBack").onclick = () => panel.back && panel.back();

  // ---------------- filter lontar ----------------
  function renderFilter() {
    const lbl = $("#filterLabel"), btn = $("#btnFilter");
    if (!filter.size) { lbl.textContent = "Semua lontar"; btn.classList.remove("on"); }
    else { lbl.textContent = filter.size === 1 ? [...filter][0] : `${filter.size} lontar dipilih`; btn.classList.add("on"); }
    const q = $("#filterSearch").value.toLowerCase();
    $("#filterList").innerHTML = (info.documents || []).filter((d) => d.dokumen.toLowerCase().includes(q)).map((d) => `
      <label><input type="checkbox" value="${esc(d.dokumen)}" ${filter.has(d.dokumen) ? "checked" : ""}>
      <span>${esc(d.dokumen)}</span><span class="n">${d.jumlah_page}</span></label>`).join("");
  }
  function toggleFilter(show) {
    const pop = $("#filterPop");
    pop.hidden = show === undefined ? !pop.hidden : !show;
    if (!pop.hidden) { $("#filterSearch").value = ""; renderFilter(); $("#filterSearch").focus(); }
  }
  $("#btnFilter").onclick = (e) => { e.stopPropagation(); toggleFilter(); };
  $("#filterSearch").oninput = renderFilter;
  $("#filterList").onchange = (e) => {
    const v = e.target.value; e.target.checked ? filter.add(v) : filter.delete(v);
    save(LS.filter, [...filter]); renderFilter();
  };
  $("#filterAll").onclick = () => { filter.clear(); save(LS.filter, []); renderFilter(); };
  document.addEventListener("click", (e) => { if (!e.target.closest("#filterPop, #btnFilter")) $("#filterPop").hidden = true; });

  // =====================================================================
  //  JELAJAHI: Tanaman & bahan obat, Pustaka lontar  (routing via hash)
  // =====================================================================
  const explore = $("#explore");
  const cache = {};
  const JENIS_LABEL = { tanaman: "Tanaman", hewan: "Hewan", mineral: "Mineral", olahan: "Olahan", lain: "Lainnya" };
  const exState = { q: "", jenis: "tanaman", sort: "n", sifat: false };
  const enc = encodeURIComponent;

  async function getJSON(url) {
    if (!cache[url]) cache[url] = fetch(url).then((r) => { if (!r.ok) throw new Error(r.status); return r.json(); });
    try { return await cache[url]; } catch (e) { delete cache[url]; throw e; }
  }

  function setView(name) {
    const chat = name === "chat";
    explore.hidden = chat;
    scroller.hidden = !chat;
    $("#composerWrap").hidden = !chat;
    app.classList.toggle("empty", chat && !current.messages.length);
    $$(".sb-item.nav").forEach((b) => b.classList.toggle("active", !chat && location.hash.startsWith(b.dataset.route)));
    $$(".chat-item").forEach((c) => c.classList.toggle("active", chat && c.dataset.id === current.id));
    if (chat) $("#chatTitle").textContent = current.messages.length ? current.title : "";
  }

  function route() {
    const pm = location.hash.match(/^#\/pustaka(?:\/([^/]+)(?:\/(\d+))?)?$/);
    if (pm) {
      setView("explore");
      explore.scrollTop = 0;
      $("#chatTitle").textContent = "Pustaka lontar";
      pm[1] ? renderViewer(decodeURIComponent(pm[1]), +pm[2] || 1) : renderPustaka();
      return;
    }
    const tm = location.hash.match(/^#\/tanaman(?:\/(.+))?$/);
    if (!tm) { setView("chat"); return; }
    setView("explore");
    explore.classList.remove("viewer");
    explore.scrollTop = 0;
    $("#chatTitle").textContent = "Tanaman & bahan obat";
    if (!info.indeks?.ready) return renderNotReady();
    tm[1] ? renderDetail(decodeURIComponent(tm[1])) : renderList();
  }

  // ---------- Pustaka lontar: PDF asli (folder Dataset) ----------
  const fmtKB = (kb) => (kb >= 1024 ? (kb / 1024).toFixed(1) + " MB" : kb + " KB");
  const pustakaState = { q: "", sort: "az" };

  async function renderPustaka() {
    explore.classList.remove("viewer");
    explore.innerHTML = `<div class="ex-wrap"><div class="status"><span class="spinner"></span>Memuat…</div></div>`;
    const d = await getJSON("/api/pustaka");
    if (!d.items.length) {
      explore.innerHTML = `<div class="ex-wrap"><div class="ex-empty">
        <h2>PDF asli belum ditemukan</h2>
        <p>Pustaka membaca PDF asli lontar dari folder:</p><pre>${esc(d.folder)}</pre>
        <p>Salin folder <b>Dataset</b> (berisi 30 PDF lontar) ke dalam folder Project,
        atau isi <code>ASLI_PDF_DIR</code> di file <code>.env</code> dengan lokasinya. Setelah itu muat ulang halaman ini.</p>
      </div></div>`;
      delete cache["/api/pustaka"];
      return;
    }
    const st = pustakaState;
    const totalHal = d.items.reduce((a, x) => a + (x.halaman || 0), 0);
    explore.innerHTML = `<div class="ex-wrap">
      <header class="ex-head"><h1>Pustaka lontar</h1>
        <p>${d.items.length} naskah PDF asli${totalHal ? ` · ${totalHal.toLocaleString("id-ID")} halaman` : ""}. Klik judul untuk membuka PDF.</p></header>
      <div class="ex-tools">
        <div class="ex-search">${ICON.search}<input type="search" id="pkQ" placeholder="Cari judul lontar…" value="${esc(st.q)}"></div>
        <select id="pkSort"><option value="az">Judul A–Z</option><option value="tahun">Tahun terbaru</option><option value="hal">Halaman terbanyak</option></select>
      </div>
      <div class="pk-list">
        <div class="pk-row pk-headrow"><span>Judul</span><span>Tahun</span><span>Halaman</span><span>Ukuran</span><span></span></div>
        <div id="pkList"></div>
      </div>
    </div>`;
    $("#pkSort").value = st.sort;
    const draw = () => {
      const q = st.q.toLowerCase();
      const list = d.items.filter((x) => x.nama.toLowerCase().includes(q));
      list.sort(st.sort === "tahun" ? (a, b) => (b.tahun || 0) - (a.tahun || 0) || a.judul.localeCompare(b.judul)
              : st.sort === "hal" ? (a, b) => (b.halaman || 0) - (a.halaman || 0) : (a, b) => a.nama.localeCompare(b.nama, "id"));
      $("#pkList").innerHTML = list.length ? list.map((x, i) => `
        <div class="pk-row" data-nama="${esc(x.nama)}" tabindex="0" role="link">
          <span class="pk-title"><span class="pk-no">${i + 1}</span><span class="pk-ic">${ICON.pdf}</span><span class="pk-name">${esc(x.judul)}</span></span>
          <span class="pk-c">${x.tahun || "–"}</span>
          <span class="pk-c">${x.halaman ?? "–"}</span>
          <span class="pk-c">${fmtKB(x.ukuran_kb)}</span>
          <span class="pk-act">
            <a class="icon-btn" href="${esc(x.url)}" target="_blank" rel="noopener" title="Buka di tab baru">${ICON.ext}</a>
            <a class="icon-btn" href="${esc(x.url)}" download title="Unduh PDF">${ICON.dl}</a>
          </span>
        </div>`).join("") : `<p class="ex-none" style="padding:14px">Tidak ada lontar “${esc(st.q)}”.</p>`;
    };
    $("#pkQ").oninput = (e) => { st.q = e.target.value; draw(); };
    $("#pkSort").onchange = (e) => { st.sort = e.target.value; draw(); };
    const open = (row) => { location.hash = `#/pustaka/${enc(row.dataset.nama)}`; };
    $("#pkList").onclick = (e) => { if (e.target.closest(".pk-act")) return; const r = e.target.closest(".pk-row"); if (r) open(r); };
    $("#pkList").onkeydown = (e) => { const r = e.target.closest(".pk-row"); if (r && e.key === "Enter") open(r); };
    draw();
  }

  async function renderViewer(nama, page) {
    const d = await getJSON("/api/pustaka");
    const x = d.items.find((i) => i.nama === nama);
    if (!x) { explore.classList.remove("viewer"); explore.innerHTML = `<div class="ex-wrap"><a class="ex-back" href="#/pustaka">← Pustaka lontar</a><p class="ex-none">PDF “${esc(nama)}” tidak ditemukan.</p></div>`; return; }
    explore.classList.add("viewer");
    $("#chatTitle").textContent = x.nama;
    explore.innerHTML = `
      <div class="pv-bar">
        <a class="icon-btn" href="#/pustaka" title="Kembali ke Pustaka"><svg viewBox="0 0 20 20"><path d="M12 4.5L6.5 10l5.5 5.5"/></svg></a>
        <div class="pv-t"><div class="pv-title">${esc(x.judul)}</div>
          <div class="pv-sub">${x.tahun ? `${x.tahun} · ` : ""}${x.halaman ? `${x.halaman} halaman · ` : ""}${fmtKB(x.ukuran_kb)}</div></div>
        <form class="pv-go" id="pvGo">Halaman <input type="number" min="1" ${x.halaman ? `max="${x.halaman}"` : ""} value="${page}" id="pvPage">${x.halaman ? `<span>/ ${x.halaman}</span>` : ""}</form>
        <a class="icon-btn" href="${esc(x.url)}#page=${page}" target="_blank" rel="noopener" title="Buka di tab baru" id="pvOpen"><svg viewBox="0 0 20 20"><path d="M11 3.5h5.5V9M16.5 3.5L9 11M14 12v3.5a1 1 0 0 1-1 1H4.5a1 1 0 0 1-1-1V7a1 1 0 0 1 1-1H8"/></svg></a>
        <a class="icon-btn" href="${esc(x.url)}" download title="Unduh PDF"><svg viewBox="0 0 20 20"><path d="M10 3.5v9M6 8.5l4 4 4-4M4 16.5h12"/></svg></a>
      </div>
      <iframe class="pv-frame" id="pvFrame" title="${esc(x.nama)}" src="${esc(x.url)}#page=${page}"></iframe>`;
    $("#pvGo").onsubmit = (e) => {
      e.preventDefault();
      const n = Math.max(1, Math.min(+$("#pvPage").value || 1, x.halaman || 1e6));
      history.replaceState(null, "", `#/pustaka/${enc(x.nama)}/${n}`);
      const fr = $("#pvFrame");                                 // kosongkan dulu: viewer PDF tidak bereaksi bila hanya #page berubah
      fr.src = "about:blank"; setTimeout(() => (fr.src = `${x.url}#page=${n}`), 30);
      $("#pvOpen").href = `${x.url}#page=${n}`;
    };
  }

  window.addEventListener("hashchange", route);
  $$(".sb-item.nav").forEach((b) => (b.onclick = () => { location.hash = b.dataset.route; if (innerWidth <= 760) setSidebar(false); }));

  function renderNotReady() {
    explore.innerHTML = `<div class="ex-wrap"><div class="ex-empty">
      <h2>Data belum ditemukan</h2>
      <p>Halaman ini membaca file <code>bahan.json</code> dari folder
      <code>data</code> di dalam folder proyek. Pastikan folder itu ikut tersalin dari zip, lalu jalankan ulang <code>python run.py</code>.</p>
    </div></div>`;
  }

  const exNote = () => `<p class="ex-note">${ICON.warn}<span>Disusun otomatis dari teks terjemahan lontar. Nama bahan bisa keliru, jadi selalu cek paragraf sumbernya.</span></p>`;
  const SIFAT_LABEL = { panas: "panas", sejuk: "sejuk", sedang: "sedang (tidak panas, tidak sejuk)", hangat: "hangat" };
  const sifatChip = (v) => `<span class="sf sf-${esc(v)}">${esc(SIFAT_LABEL[v] || v)}</span>`;

  // ---------- daftar ----------
  async function renderList() {
    explore.innerHTML = `<div class="ex-wrap"><div class="status"><span class="spinner"></span>Memuat…</div></div>`;
    const items = await getJSON("/api/bahan");
    const st = exState;
    const counts = {};
    items.forEach((b) => (counts[b.jenis] = (counts[b.jenis] || 0) + 1));
    explore.innerHTML = `<div class="ex-wrap">
      <header class="ex-head">
        <h1>Tanaman &amp; bahan obat</h1>
        <p>${counts.tanaman || 0} tanaman dan ${items.length - (counts.tanaman || 0)} bahan lain yang disebut dalam lontar Usada,
        ${info.indeks.bersifat} di antaranya dengan keterangan sifat (panas, sejuk, sedang).</p>
      </header>
      ${exNote()}
      <div class="ex-tools">
        <div class="ex-search">${ICON.search}<input type="search" id="exQ" placeholder="Cari nama tanaman, termasuk nama Bali…" value="${esc(st.q)}"></div>
        <div class="seg" id="exJenis">${["tanaman", "hewan", "mineral", "olahan", "lain", "semua"].filter((j) => j === "semua" || counts[j])
            .map((j) => `<button data-v="${j}" class="${st.jenis === j ? "on" : ""}">${j === "semua" ? "Semua" : JENIS_LABEL[j]} <span>${j === "semua" ? items.length : counts[j]}</span></button>`).join("")}</div>
        <label class="ex-check"><input type="checkbox" id="exSifat" ${st.sifat ? "checked" : ""}> Punya keterangan sifat</label>
        <select id="exSort"><option value="n">Paling sering disebut</option><option value="az">A–Z</option></select>
      </div>
      <div id="exList"></div>
    </div>`;
    $("#exSort").value = st.sort;
    const draw = () => {
      const q = st.q.toLowerCase();
      const list = items.filter((x) => (st.jenis === "semua" || x.jenis === st.jenis) && (!st.sifat || Object.keys(x.sifat || {}).length)
        && (!q || [x.nama, ...(x.alias || [])].join(" ").toLowerCase().includes(q)));
      list.sort(st.sort === "az" ? (a, b) => a.nama.localeCompare(b.nama, "id") : (a, b) => b.jumlah_sebutan - a.jumlah_sebutan || a.nama.localeCompare(b.nama, "id"));
      $("#exList").innerHTML = list.length ? `<div class="ex-grid">${list.map(bahanCard).join("")}</div>`
        : `<p class="ex-none">Tidak ada yang cocok dengan “${esc(st.q)}”.</p>`;
    };
    $("#exQ").oninput = (e) => { st.q = e.target.value; draw(); };
    $("#exSort").onchange = (e) => { st.sort = e.target.value; draw(); };
    $("#exSifat").onchange = (e) => { st.sifat = e.target.checked; draw(); };
    $("#exJenis").onclick = (e) => { const b = e.target.closest("button"); if (!b) return; st.jenis = b.dataset.v; $$("#exJenis button").forEach((x) => x.classList.toggle("on", x === b)); draw(); };
    draw();
  }

  function bahanCard(b) {
    const bag = Object.keys(b.bagian || {}).slice(0, 3);
    const sf = Object.entries(b.sifat || {}).slice(0, 2);
    return `<a class="ex-card" href="#/tanaman/${enc(b.key)}">
      <div class="ex-card-top"><span class="ex-name">${esc(b.nama)}</span><span class="ex-n" title="Disebut dalam ${b.jumlah_sebutan} paragraf">${b.jumlah_sebutan}</span></div>
      ${b.alias?.length ? `<div class="ex-alias">di lontar: ${esc(b.alias.slice(0, 3).join(", "))}</div>` : ""}
      ${bag.length ? `<div class="ex-tags">${bag.map((x) => `<span>${esc(x)}</span>`).join("")}</div>` : ""}
      ${sf.length ? `<div class="ex-sub">${sf.map(([bg, v]) => `${esc(bg)} <b class="sft sf-${esc(v)}">${esc(v)}</b>`).join(" · ")}</div>`
                  : `<div class="ex-sub muted">Disebut di ${b.jumlah_lontar} lontar</div>`}
    </a>`;
  }

  // ---------- detail ----------
  function bars(obj) {
    const ent = Object.entries(obj || {}); if (!ent.length) return "";
    const max = Math.max(...ent.map(([, n]) => n));
    return `<div class="bars">${ent.map(([k, n]) => `<div class="bar"><span class="bl">${esc(k)}</span><span class="bt"><i style="width:${(n / max) * 100}%"></i></span><span class="bn">${n}</span></div>`).join("")}</div>`;
  }

  function deskripsi(d) {
    const jenis = { tanaman: "tanaman", hewan: "bahan hewani", mineral: "bahan mineral", olahan: "bahan olahan", lain: "bahan" }[d.jenis] || "bahan";
    const bag = Object.keys(d.bagian || {}).slice(0, 2);
    const pakai = Object.keys(d.cara_pakai || {})[0];
    const teman = (d.teman || []).slice(0, 3).map((t) => t.nama.toLowerCase());
    let s = `<b>${esc(d.nama)}</b> adalah ${jenis} yang disebut dalam ${d.jumlah_sebutan} paragraf dari ${d.jumlah_lontar} lontar Usada.`;
    if (d.alias?.length) s += ` Di lontar ditulis sebagai <i>${esc(d.alias.slice(0, 4).join(", "))}</i>.`;
    if (bag.length) s += ` Bagian yang paling sering disebut: ${esc(bag.join(" dan "))}.`;
    if (pakai) s += ` Ramuannya umumnya ${esc(pakai)}.`;
    if (teman.length) s += ` Sering diramu bersama ${esc(teman.join(", "))}.`;
    return s;
  }

  async function renderDetail(key) {
    explore.innerHTML = `<div class="ex-wrap"><div class="status"><span class="spinner"></span>Memuat…</div></div>`;
    let d;
    try { d = await getJSON(`/api/bahan/${enc(key)}`); }
    catch { explore.innerHTML = `<div class="ex-wrap"><a class="ex-back" href="#/tanaman">← Kembali</a><p class="ex-none">Tidak ditemukan.</p></div>`; return; }
    const terms = [d.nama.toLowerCase(), ...(d.alias || [])].slice(0, 6).join("|");
    const tanya = `Apa yang disebutkan lontar Usada tentang ${d.nama.toLowerCase()}?`;
    const sifatEnt = Object.entries(d.sifat || {});
    explore.innerHTML = `<div class="ex-wrap">
      <a class="ex-back" href="#/tanaman">← Tanaman &amp; bahan obat</a>
      <header class="ex-dhead">
        <div>
          <div class="ex-kicker">${JENIS_LABEL[d.jenis] || "Bahan"}</div>
          <h1>${esc(d.nama)}</h1>
          <div class="ex-stats"><span><b>${d.jumlah_sebutan}</b> paragraf</span><span><b>${d.jumlah_lontar}</b> lontar</span></div>
        </div>
        <button class="btn" id="exAsk">${ICON.search}<span>Tanyakan ke chatbot</span></button>
      </header>
      <p class="ex-desc">${deskripsi(d)}</p>
      ${sifatEnt.length ? `<section class="ex-sifat"><h4>Sifat menurut lontar</h4>
        <div class="sf-grid">${sifatEnt.map(([bg, v]) => `<div class="sf-row"><span class="sf-bag">${esc(bg)}</span>${sifatChip(v)}</div>`).join("")}</div>
        <p class="ex-mini">Menurut ${esc((d.sifat_sumber || []).join(", ") || "lontar")}, yang menggolongkan tiap bagian tumbuhan sebagai panas, sejuk, atau sedang.</p></section>` : ""}
      <div class="ex-cols">
        <div class="ex-main"><h4>Disebut dalam ${d.sebutan.length} paragraf</h4>
          ${Object.entries(d.sebutan.reduce((g, m) => ((g[m.dokumen] ||= []).push(m), g), {})).map(([doc, ms]) => `
            <div class="mention-group">
              <div class="mention-h">${ICON.book}<span>${esc(doc)}</span><small>${ms.length} paragraf</small></div>
              <div class="chips">${ms.map((m) => `<button class="chip rc-src" data-pid="${esc(m.id)}" data-terms="${esc(terms)}" title="Buka paragraf sumber">lembar ${esc(m.folio || "-")}${m.machine_translated ? " *" : ""}</button>`).join("")}</div>
            </div>`).join("")}
          ${d.sebutan.some((m) => m.machine_translated) ? `<p class="ex-mini">* terjemahan mesin</p>` : ""}
        </div>
        <aside class="ex-side">
          ${d.teman.length ? `<section><h4>Sering diramu bersama</h4><div class="chips">${d.teman.map((t) => `<a class="chip" href="#/tanaman/${enc(t.key)}">${esc(t.nama)}<small> ${t.n}</small></a>`).join("")}</div></section>` : ""}
          ${Object.keys(d.bagian).length ? `<section><h4>Bagian yang disebut</h4>${bars(d.bagian)}</section>` : ""}
          ${Object.keys(d.cara_pakai || {}).length ? `<section><h4>Cara pakai</h4>${bars(d.cara_pakai)}</section>` : ""}
          <section><h4>Ditemukan di</h4>${bars(Object.fromEntries(d.lontar.map((l) => [l.dokumen, l.n])))}</section>
        </aside>
      </div>
      ${exNote()}
    </div>`;
    $("#exAsk").onclick = () => { location.hash = ""; newChat(); input.value = tanya; autosize(); send(); };
  }

  explore.addEventListener("click", (e) => {
    const b = e.target.closest(".rc-src"); if (!b) return;
    openPassage(b.dataset.pid, { terms: b.dataset.terms.split("|").filter(Boolean) });
  });

  init();
})();
