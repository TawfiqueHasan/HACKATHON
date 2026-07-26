/* Study Abroad Navigator — chat page interactions */
(function () {
  "use strict";

  const $ = (sel) => document.querySelector(sel);

  const chatWindow = $("#chatWindow");
  const composer = $("#composer");
  const msgInput = $("#msgInput");
  const sendBtn = $("#sendBtn");
  const rating = $("#rating");
  const fbMsg = $("#fbMsg");
  const sidebar = $("#sidebar");
  const sidebarToggle = $("#sidebarToggle");

  if (!chatWindow || !composer) return; // not on chat page

  // ----- helpers -----

  function scrollToBottom() {
    chatWindow.scrollTop = chatWindow.scrollHeight;
  }

  function makeSource(chip) {
    const el = document.createElement(chip.url ? "a" : "span");
    el.className = "source-chip";
    if (chip.url) {
      el.href = chip.url;
      el.target = "_blank";
      el.rel = "noopener";
    }
    el.textContent = chip.name || "সোর্স";
    return el;
  }

  function appendMsg(role, text, sources) {
    const wrap = document.createElement("div");
    wrap.className = "msg " + role;
    const bubble = document.createElement("div");
    bubble.className = "msg-bubble";
    bubble.textContent = text;
    wrap.appendChild(bubble);
    if (sources && sources.length) {
      const sw = document.createElement("div");
      sw.className = "msg-sources";
      sources.forEach((s) => sw.appendChild(makeSource(s)));
      wrap.appendChild(sw);
    }
    chatWindow.appendChild(wrap);
    scrollToBottom();
    return wrap;
  }

  function appendCard(html) {
    const wrap = document.createElement("div");
    wrap.className = "msg bot";
    const bubble = document.createElement("div");
    bubble.className = "msg-bubble";
    bubble.innerHTML = html; // trusted server output (our own endpoints)
    wrap.appendChild(bubble);
    chatWindow.appendChild(wrap);
    scrollToBottom();
    return wrap;
  }

  function appendTyping() {
    const wrap = document.createElement("div");
    wrap.className = "msg bot typing-wrap";
    const t = document.createElement("div");
    t.className = "typing";
    t.innerHTML = "<span></span><span></span><span></span>";
    wrap.appendChild(t);
    chatWindow.appendChild(wrap);
    scrollToBottom();
    return wrap;
  }

  function escapeHTML(s) {
    return String(s)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  // ----- chat submission -----

  async function sendMessage(text) {
    const query = (text ?? msgInput.value).trim();
    if (!query) return;
    if (query.length > 2000) {
      alert("প্রশ্ন খুব দীর্ঘ (২০০০ অক্ষরের মধ্যে রাখুন)।");
      return;
    }
    appendMsg("user", query, null);
    msgInput.value = "";
    msgInput.style.height = "auto";
    sendBtn.disabled = true;
    const typing = appendTyping();

    try {
      const resp = await fetch("/api/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ message: query }),
      });
      const data = await resp.json();
      typing.remove();
      if (!resp.ok) {
        const msg =
          data.error === "rate_limited"
            ? "একটু ধীরে - অনেক অনুরোধ। কিছুক্ষণ পর আবার চেষ্টা করুন।"
            : "সার্ভার সাড়া দেয়নি। আবার চেষ্টা করুন।";
        appendMsg("bot", msg, null);
      } else {
        appendMsg("bot", data.answer || "কোনো উত্তর পাওয়া যায়নি।", data.sources || []);
      }
    } catch (err) {
      typing.remove();
      appendMsg("bot", "নেটওয়ার্ক ত্রুটি হয়েছে। আবার চেষ্টা করুন।", null);
    } finally {
      sendBtn.disabled = false;
      msgInput.focus();
    }
  }

  composer.addEventListener("submit", (ev) => {
    ev.preventDefault();
    sendMessage();
  });

  msgInput.addEventListener("keydown", (ev) => {
    if (ev.key === "Enter" && !ev.shiftKey) {
      ev.preventDefault();
      sendMessage();
    }
  });

  msgInput.addEventListener("input", () => {
    msgInput.style.height = "auto";
    msgInput.style.height = Math.min(msgInput.scrollHeight, 140) + "px";
  });

  // ----- quick actions -----

  document.querySelectorAll(".chip").forEach((chip) => {
    chip.addEventListener("click", async () => {
      const action = chip.dataset.action;
      const ask = chip.dataset.ask;
      if (ask) {
        sendMessage(ask);
        return;
      }
      if (action === "budget") await showBudget();
      else if (action === "scholarships") await showScholarships();
      else if (action === "timeline") await showTimeline();
    });
  });

  async function showBudget() {
    appendMsg("user", "বাজেট হিসাব দেখান", null);
    const t = appendTyping();
    try {
      const r = await fetch("/api/budget_estimate");
      const d = await r.json();
      t.remove();
      if (!r.ok) return appendMsg("bot", "বাজেট আনতে সমস্যা হয়েছে।", null);

      let rows = "";
      d.rows.forEach((row) => {
        rows += `<tr><td>${escapeHTML(row.item)}</td><td>${escapeHTML(row.amount_bn)}</td></tr>`;
      });
      const html = `
        <div class="data-card">
          <h4>${escapeHTML(d.country)} - প্রথম বছরের আনুমানিক খরচ</h4>
          <table class="budget">
            <thead><tr><th>খাত</th><th>পরিমাণ</th></tr></thead>
            <tbody>${rows}</tbody>
            <tfoot><tr><td>মোট</td><td>${escapeHTML(d.total_bn)}</td></tr></tfoot>
          </table>
          <p style="font-size:12.5px;color:var(--muted);margin-top:8px">${escapeHTML(d.notes)}</p>
        </div>`;
      appendCard(html);
    } catch (e) {
      t.remove();
      appendMsg("bot", "বাজেট আনতে ত্রুটি হয়েছে।", null);
    }
  }

  async function showScholarships() {
    appendMsg("user", "আমার জন্য স্কলারশিপ দেখান", null);
    const t = appendTyping();
    try {
      const r = await fetch("/api/scholarships");
      const d = await r.json();
      t.remove();
      if (!r.ok) return appendMsg("bot", "স্কলারশিপ আনতে সমস্যা হয়েছে।", null);

      const items = d.scholarships.map((s) => `
        <div class="scholar-item">
          <h5>${escapeHTML(s.name)} — ${escapeHTML(s.country)}</h5>
          <p><strong>পরিমাণ:</strong> ${escapeHTML(s.amount)}</p>
          <p><strong>ডেডলাইন:</strong> ${escapeHTML(s.deadline)}</p>
          <p><strong>যোগ্যতা:</strong> ${escapeHTML(s.eligibility)}</p>
          <p><a href="${escapeHTML(s.link)}" target="_blank" rel="noopener">অফিসিয়াল লিংক →</a></p>
        </div>`).join("");
      appendCard(`<div class="data-card"><h4>আপনার প্রোফাইল অনুযায়ী স্কলারশিপ</h4>
                  <div class="scholar-list">${items}</div></div>`);
    } catch (e) {
      t.remove();
      appendMsg("bot", "স্কলারশিপ আনতে ত্রুটি হয়েছে।", null);
    }
  }

  async function showTimeline() {
    appendMsg("user", "আবেদনের টাইমলাইন দেখান", null);
    const t = appendTyping();
    try {
      const r = await fetch("/api/timeline");
      const d = await r.json();
      t.remove();
      if (!r.ok) return appendMsg("bot", "টাইমলাইন আনতে সমস্যা হয়েছে।", null);
      const steps = d.steps.map((s) =>
        `<li><strong>${escapeHTML(s.month)}:</strong> ${escapeHTML(s.task)}</li>`
      ).join("");
      appendCard(`<div class="data-card">
        <h4>${escapeHTML(d.country)} - আবেদন টাইমলাইন</h4>
        <ul class="timeline-list">${steps}</ul>
        <p style="font-size:12.5px;color:var(--muted);margin-top:6px">${escapeHTML(d.note)}</p>
      </div>`);
    } catch (e) {
      t.remove();
      appendMsg("bot", "টাইমলাইন আনতে ত্রুটি হয়েছে।", null);
    }
  }

  // ----- reset -----
  const btnReset = document.getElementById("btnReset");
  if (btnReset) {
    btnReset.addEventListener("click", async () => {
      if (!confirm("সব সংলাপ মুছে ফেলবেন?")) return;
      await fetch("/api/reset", { method: "POST" });
      chatWindow.innerHTML = "";
      appendMsg("bot", "সংলাপ রিসেট করা হয়েছে। নতুন প্রশ্ন করুন।", null);
    });
  }

  // ----- feedback stars -----
  if (rating) {
    const stars = rating.querySelectorAll(".star");
    stars.forEach((star) => {
      star.addEventListener("click", async () => {
        const val = parseInt(star.dataset.val, 10);
        stars.forEach((s, i) => {
          const on = i < val;
          s.textContent = on ? "★" : "☆";
          s.classList.toggle("on", on);
        });
        try {
          const r = await fetch("/api/feedback", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ rating: val, comment: "" }),
          });
          if (r.ok) fbMsg.textContent = "ধন্যবাদ! মতামত সংরক্ষণ হয়েছে।";
          else fbMsg.textContent = "মতামত পাঠাতে সমস্যা হয়েছে।";
        } catch {
          fbMsg.textContent = "নেটওয়ার্ক ত্রুটি।";
        }
      });
    });
  }

  // ----- voice-to-text (Web Speech API) -----
  const micBtn = document.getElementById("micBtn");
  const micStatus = document.getElementById("micStatus");
  const SR = window.SpeechRecognition || window.webkitSpeechRecognition;

  function showMicStatus(text, isError) {
    if (!micStatus) return;
    micStatus.hidden = !text;
    micStatus.textContent = text || "";
    micStatus.classList.toggle("error", !!isError);
  }

  if (micBtn) {
    if (!SR) {
      micBtn.classList.add("unsupported");
      micBtn.title = "এই ব্রাউজারে ভয়েস সাপোর্ট নেই - Chrome/Edge/Safari ব্যবহার করুন";
      micBtn.addEventListener("click", () => {
        showMicStatus("এই ব্রাউজারে ভয়েস ইনপুট সমর্থিত নয়। Chrome, Edge, বা Safari ব্যবহার করুন।", true);
      });
    } else {
      const recog = new SR();
      recog.lang = "bn-BD";        // Bangla (Bangladesh); falls back to bn-IN if unsupported
      recog.interimResults = true;
      recog.continuous = false;
      recog.maxAlternatives = 1;

      let listening = false;
      let baseText = "";   // what was already in the box before recording

      const start = () => {
        try {
          baseText = msgInput.value;
          recog.start();
        } catch (e) {
          showMicStatus("ভয়েস চালু করা যায়নি। আবার চেষ্টা করুন।", true);
        }
      };
      const stop = () => { try { recog.stop(); } catch (_) {} };

      micBtn.addEventListener("click", () => {
        if (listening) stop(); else start();
      });

      recog.addEventListener("start", () => {
        listening = true;
        micBtn.classList.add("listening");
        micBtn.setAttribute("aria-pressed", "true");
        showMicStatus("শুনছি… বাংলায় বলুন। থামাতে আবার মাইক চাপুন।");
      });

      recog.addEventListener("result", (ev) => {
        let interim = "", finalText = "";
        for (let i = ev.resultIndex; i < ev.results.length; i++) {
          const t = ev.results[i][0].transcript;
          if (ev.results[i].isFinal) finalText += t;
          else interim += t;
        }
        const sep = baseText && !baseText.endsWith(" ") ? " " : "";
        msgInput.value = (baseText + sep + finalText + interim).trimStart();
        msgInput.style.height = "auto";
        msgInput.style.height = Math.min(msgInput.scrollHeight, 140) + "px";
        if (finalText) baseText = msgInput.value;
      });

      recog.addEventListener("error", (ev) => {
        const map = {
          "no-speech": "কোনো কথা শোনা যায়নি। আবার চেষ্টা করুন।",
          "not-allowed": "মাইক্রোফোন অনুমতি নেই। ব্রাউজার সেটিংস চেক করুন।",
          "audio-capture": "মাইক্রোফোন পাওয়া যায়নি।",
          "network": "নেটওয়ার্ক সমস্যা - ভয়েস রিকগনিশন কাজ করছে না।",
          "language-not-supported": "এই ব্রাউজারে বাংলা ভয়েস সমর্থিত নয়।",
        };
        showMicStatus(map[ev.error] || "ভয়েস ইনপুটে ত্রুটি: " + ev.error, true);
      });

      recog.addEventListener("end", () => {
        listening = false;
        micBtn.classList.remove("listening");
        micBtn.setAttribute("aria-pressed", "false");
        // Keep the last status message briefly, then clear if no error class.
        setTimeout(() => {
          if (micStatus && !micStatus.classList.contains("error")) {
            showMicStatus("");
          }
        }, 1500);
        msgInput.focus();
      });
    }
  }

  // ----- sidebar toggle (mobile) -----
  if (sidebarToggle && sidebar) {
    sidebarToggle.addEventListener("click", () => {
      sidebar.classList.toggle("collapsed");
    });
    if (window.innerWidth < 720) sidebar.classList.add("collapsed");
  }

  scrollToBottom();
  if (msgInput) msgInput.focus();
})();
