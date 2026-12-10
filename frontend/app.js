/* ==========================================================================
   Folio — Local RAG Workbench Client
   Handles document ingestion, ChromaDB inspection, and live SSE streaming.
   ========================================================================== */

(() => {
  'use strict';

  const state = {
    documents: [],
    selectedDocIds: new Set(),
    messages: [],
    turnsById: new Map(),
    activeTurnId: null,
    previewDocId: null,
    isStreaming: false,
    health: null,
    evidenceOpen: window.innerWidth > 1180,
  };

  // DOM References
  const el = {
    workbench: document.getElementById('workbench'),
    vaultSidebar: document.getElementById('vaultSidebar'),
    evidenceDrawer: document.getElementById('evidenceDrawer'),
    drawerBackdrop: document.getElementById('drawerBackdrop'),
    openVaultBtn: document.getElementById('openVaultBtn'),
    closeVaultBtn: document.getElementById('closeVaultBtn'),
    toggleEvidenceBtn: document.getElementById('toggleEvidenceBtn'),
    closeEvidenceBtn: document.getElementById('closeEvidenceBtn'),
    evidenceBadge: document.getElementById('evidenceBadge'),
    evidenceTitle: document.getElementById('evidenceTitle'),
    evidenceMeta: document.getElementById('evidenceMeta'),
    evidenceBody: document.getElementById('evidenceBody'),

    ollamaStatusPill: document.getElementById('ollamaStatusPill'),
    ollamaStatusText: document.getElementById('ollamaStatusText'),
    systemBanner: document.getElementById('systemBanner'),
    systemBannerText: document.getElementById('systemBannerText'),
    retryHealthBtn: document.getElementById('retryHealthBtn'),
    modelSelect: document.getElementById('modelSelect'),
    topKSelect: document.getElementById('topKSelect'),
    newChatBtn: document.getElementById('newChatBtn'),
    embedModelFoot: document.getElementById('embedModelFoot'),

    statDocCount: document.getElementById('statDocCount'),
    statChunkCount: document.getElementById('statChunkCount'),
    dropzone: document.getElementById('dropzone'),
    fileInput: document.getElementById('fileInput'),
    ingestProgress: document.getElementById('ingestProgress'),
    ingestProgressText: document.getElementById('ingestProgressText'),
    loadSamplesBtn: document.getElementById('loadSamplesBtn'),
    clearAllDocsBtn: document.getElementById('clearAllDocsBtn'),
    docList: document.getElementById('docList'),
    scopeHint: document.getElementById('scopeHint'),
    scopeBar: document.getElementById('scopeBar'),
    scopeBarText: document.getElementById('scopeBarText'),
    resetScopeBtn: document.getElementById('resetScopeBtn'),

    chatScroll: document.getElementById('chatScroll'),
    emptyStage: document.getElementById('emptyStage'),
    messageThread: document.getElementById('messageThread'),
    starterGrid: document.getElementById('starterGrid'),
    chatForm: document.getElementById('chatForm'),
    questionInput: document.getElementById('questionInput'),
    sendBtn: document.getElementById('sendBtn'),

    noteModal: document.getElementById('noteModal'),
    openNoteModalBtn: document.getElementById('openNoteModalBtn'),
    closeNoteModalBtn: document.getElementById('closeNoteModalBtn'),
    cancelNoteBtn: document.getElementById('cancelNoteBtn'),
    noteForm: document.getElementById('noteForm'),
    noteTitleInput: document.getElementById('noteTitleInput'),
    noteContentInput: document.getElementById('noteContentInput'),
    saveNoteBtn: document.getElementById('saveNoteBtn'),

    toastRegion: document.getElementById('toastRegion'),
  };

  /* ------------------------------------------------------------------------
     Helpers: Escaping, Safe Markdown + Interactive Citations, Toasts
     ------------------------------------------------------------------------ */

  function escapeHtml(str) {
    return String(str)
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;')
      .replace(/'/g, '&#39;');
  }

  function renderMarkdown(rawText, turnId, sourceCount) {
    if (!rawText) return '';

    // Extract fenced code blocks before escaping inline content
    const codeBlocks = [];
    const placeholderText = rawText.replace(/```(\w*)\n([\s\S]*?)```/g, (_, _lang, code) => {
      const idx = codeBlocks.length;
      codeBlocks.push(`<pre><code>${escapeHtml(code.trimEnd())}</code></pre>`);
      return `@@CODEBLOCK_${idx}@@`;
    });

    const lines = placeholderText.split('\n');
    const htmlParts = [];
    let inUl = false;
    let inOl = false;

    const closeLists = () => {
      if (inUl) {
        htmlParts.push('</ul>');
        inUl = false;
      }
      if (inOl) {
        htmlParts.push('</ol>');
        inOl = false;
      }
    };

    const formatInline = (line) => {
      let safe = escapeHtml(line);
      // Inline code
      safe = safe.replace(/`([^`]+)`/g, '<code>$1</code>');
      // Bold
      safe = safe.replace(/\*\*([^*]+)\*\*/g, '<strong>$1</strong>');
      // Italic
      safe = safe.replace(/(^|[^*])\*([^*]+)\*(?!\*)/g, '$1<em>$2</em>');
      // Interactive citation pills [1], [2], ...
      if (sourceCount > 0) {
        safe = safe.replace(/\[(\d{1,2})\]/g, (match, numStr) => {
          const rank = Number(numStr);
          if (rank >= 1 && rank <= sourceCount) {
            return `<button type="button" class="cite-pill" data-turn-id="${escapeHtml(turnId)}" data-rank="${rank}" title="Inspect source excerpt #${rank}">${rank}</button>`;
          }
          return match;
        });
      }
      return safe;
    };

    for (const rawLine of lines) {
      const trimmed = rawLine.trim();

      if (!trimmed) {
        closeLists();
        continue;
      }

      const codeMatch = trimmed.match(/^@@CODEBLOCK_(\d+)@@$/);
      if (codeMatch) {
        closeLists();
        htmlParts.push(codeBlocks[Number(codeMatch[1])]);
        continue;
      }

      const h3Match = trimmed.match(/^###\s+(.+)$/);
      if (h3Match) {
        closeLists();
        htmlParts.push(`<h4>${formatInline(h3Match[1])}</h4>`);
        continue;
      }

      const h2Match = trimmed.match(/^##?\s+(.+)$/);
      if (h2Match) {
        closeLists();
        htmlParts.push(`<h3>${formatInline(h2Match[1])}</h3>`);
        continue;
      }

      const ulMatch = trimmed.match(/^[-*]\s+(.+)$/);
      if (ulMatch) {
        if (inOl) {
          htmlParts.push('</ol>');
          inOl = false;
        }
        if (!inUl) {
          htmlParts.push('<ul>');
          inUl = true;
        }
        htmlParts.push(`<li>${formatInline(ulMatch[1])}</li>`);
        continue;
      }

      const olMatch = trimmed.match(/^\d+\.\s+(.+)$/);
      if (olMatch) {
        if (inUl) {
          htmlParts.push('</ul>');
          inUl = false;
        }
        if (!inOl) {
          htmlParts.push('<ol>');
          inOl = true;
        }
        htmlParts.push(`<li>${formatInline(olMatch[1])}</li>`);
        continue;
      }

      closeLists();
      htmlParts.push(`<p>${formatInline(trimmed)}</p>`);
    }

    closeLists();
    return htmlParts.join('');
  }

  function showToast(message, variant = 'default') {
    const toast = document.createElement('div');
    toast.className = `toast ${variant === 'error' ? 'is-error' : variant === 'ok' ? 'is-ok' : ''}`;
    toast.textContent = message;
    el.toastRegion.appendChild(toast);
    setTimeout(() => {
      toast.style.opacity = '0';
      toast.style.transform = 'translateY(6px)';
      setTimeout(() => toast.remove(), 220);
    }, 3600);
  }

  function formatCompactNumber(n) {
    if (n >= 1000) return `${(n / 1000).toFixed(1)}k`;
    return String(n);
  }

  /* ------------------------------------------------------------------------
     Responsive Drawers & Panel State
     ------------------------------------------------------------------------ */

  function isOverlayViewport() {
    return window.innerWidth <= 1180;
  }

  function setEvidenceOpen(open) {
    state.evidenceOpen = open;
    el.toggleEvidenceBtn.setAttribute('aria-expanded', String(open));

    if (isOverlayViewport()) {
      el.evidenceDrawer.classList.toggle('is-open', open);
      syncBackdrop();
    } else {
      el.workbench.classList.toggle('evidence-collapsed', !open);
      el.evidenceDrawer.classList.remove('is-open');
    }
  }

  function setVaultOpen(open) {
    el.vaultSidebar.classList.toggle('is-open', open);
    el.openVaultBtn.setAttribute('aria-expanded', String(open));
    syncBackdrop();
  }

  function syncBackdrop() {
    const anyOpen =
      el.vaultSidebar.classList.contains('is-open') ||
      (isOverlayViewport() && el.evidenceDrawer.classList.contains('is-open'));
    el.drawerBackdrop.classList.toggle('is-open', anyOpen);
  }

  function closeAllDrawers() {
    el.vaultSidebar.classList.remove('is-open');
    el.openVaultBtn.setAttribute('aria-expanded', 'false');
    if (isOverlayViewport()) {
      el.evidenceDrawer.classList.remove('is-open');
      state.evidenceOpen = false;
      el.toggleEvidenceBtn.setAttribute('aria-expanded', 'false');
    }
    syncBackdrop();
  }

  /* ------------------------------------------------------------------------
     Health & Ollama Status
     ------------------------------------------------------------------------ */

  async function refreshHealth() {
    try {
      const resp = await fetch('/api/health');
      const data = await resp.json();
      state.health = data;

      el.statDocCount.textContent = String(data.document_count ?? 0);
      el.statChunkCount.textContent = String(data.chunk_count ?? 0);
      el.embedModelFoot.textContent = `${data.embed_model} → ChromaDB`;

      // Populate chat model selector
      const models = data.available_chat_models?.length
        ? data.available_chat_models
        : [data.chat_model];
      const currentVal = el.modelSelect.value || data.chat_model;
      el.modelSelect.innerHTML = models
        .map((m) => `<option value="${escapeHtml(m)}">${escapeHtml(m)}</option>`)
        .join('');
      el.modelSelect.value = models.includes(currentVal) ? currentVal : models[0];

      if (data.status === 'ready') {
        el.ollamaStatusPill.className = 'status-pill is-ready';
        el.ollamaStatusText.textContent = 'Ollama Ready';
        el.systemBanner.classList.add('hidden');
      } else {
        el.ollamaStatusPill.className = 'status-pill is-warn';
        if (!data.ollama_connected) {
          el.ollamaStatusText.textContent = 'Ollama Offline';
          el.systemBannerText.textContent = `Cannot reach Ollama at ${data.ollama_url}. Start Ollama locally and click Recheck.`;
        } else if (!data.embed_model_ready) {
          el.ollamaStatusText.textContent = 'Embed Model Missing';
          el.systemBannerText.textContent = `Embedding model "${data.embed_model}" is not installed. Run: ollama pull ${data.embed_model}`;
        } else {
          el.ollamaStatusText.textContent = 'Chat Model Missing';
          el.systemBannerText.textContent = `Chat model "${data.chat_model}" is not installed. Run: ollama pull ${data.chat_model}`;
        }
        el.systemBanner.classList.remove('hidden');
      }
    } catch (err) {
      el.ollamaStatusPill.className = 'status-pill is-warn';
      el.ollamaStatusText.textContent = 'Backend Unreachable';
      el.systemBannerText.textContent = 'Unable to contact the Folio FastAPI server.';
      el.systemBanner.classList.remove('hidden');
    }
  }

  /* ------------------------------------------------------------------------
     Document Vault: List, Upload, Paste Note, Scope Filter, Preview, Delete
     ------------------------------------------------------------------------ */

  async function refreshDocuments() {
    try {
      const resp = await fetch('/api/documents');
      const data = await resp.json();
      state.documents = data.documents || [];
      el.statDocCount.textContent = String(data.document_count ?? state.documents.length);
      el.statChunkCount.textContent = String(data.chunk_count ?? 0);

      // Prune deleted doc IDs from active scope filter
      const validIds = new Set(state.documents.map((d) => d.doc_id));
      for (const id of [...state.selectedDocIds]) {
        if (!validIds.has(id)) state.selectedDocIds.delete(id);
      }

      renderDocuments();
      updateScopeUI();
    } catch {
      showToast('Failed to load indexed documents.', 'error');
    }
  }

  function renderDocuments() {
    el.clearAllDocsBtn.classList.toggle('hidden', state.documents.length === 0);

    if (state.documents.length === 0) {
      el.docList.innerHTML = `
        <div class="doc-empty">
          <p style="margin:0 0 6px;font-weight:600;color:var(--ink-primary);">Vault is empty</p>
          <p style="margin:0;">Drop PDF, MD, or TXT files above, paste a note, or click <strong>Load Samples</strong>.</p>
        </div>
      `;
      return;
    }

    el.docList.innerHTML = state.documents
      .map((doc) => {
        const isScoped = state.selectedDocIds.has(doc.doc_id);
        const typeClass = doc.file_type === 'pdf' ? 'type-pdf' : doc.file_type === 'md' ? 'type-md' : '';
        return `
          <article class="doc-card ${isScoped ? 'is-scoped' : ''}" role="listitem" data-doc-id="${escapeHtml(doc.doc_id)}">
            <div class="doc-card-top">
              <span class="doc-type-badge ${typeClass}">${escapeHtml(doc.file_type)}</span>
              <span class="doc-name" title="${escapeHtml(doc.filename)}">${escapeHtml(doc.filename)}</span>
            </div>
            <div class="doc-card-meta">
              <span>${doc.chunk_count} chunk${doc.chunk_count === 1 ? '' : 's'} &middot; ${formatCompactNumber(doc.char_count)} chars</span>
            </div>
            <div class="doc-card-actions">
              <button
                type="button"
                class="doc-action-btn ${isScoped ? 'is-active' : ''}"
                data-action="scope"
                data-doc-id="${escapeHtml(doc.doc_id)}"
                title="Filter search to this document"
              >${isScoped ? 'Scoped' : 'Filter'}</button>
              <button
                type="button"
                class="doc-action-btn"
                data-action="preview"
                data-doc-id="${escapeHtml(doc.doc_id)}"
                data-filename="${escapeHtml(doc.filename)}"
                title="View chunks stored in ChromaDB"
              >Chunks</button>
              <button
                type="button"
                class="doc-action-btn is-delete"
                data-action="delete"
                data-doc-id="${escapeHtml(doc.doc_id)}"
                data-filename="${escapeHtml(doc.filename)}"
                title="Remove from vector database"
                aria-label="Delete ${escapeHtml(doc.filename)}"
              >Remove</button>
            </div>
          </article>
        `;
      })
      .join('');
  }

  function updateScopeUI() {
    const count = state.selectedDocIds.size;
    if (count === 0) {
      el.scopeHint.textContent = 'All active';
      el.scopeBar.classList.add('hidden');
    } else {
      el.scopeHint.textContent = `${count} filtered`;
      const names = state.documents
        .filter((d) => state.selectedDocIds.has(d.doc_id))
        .map((d) => d.filename);
      el.scopeBarText.textContent =
        names.length === 1
          ? `Searching only: ${names[0]}`
          : `Searching ${names.length} selected documents`;
      el.scopeBar.classList.remove('hidden');
    }
  }

  function setIngestBusy(busy, label = '') {
    el.ingestProgress.classList.toggle('hidden', !busy);
    if (label) el.ingestProgressText.textContent = label;
    el.loadSamplesBtn.disabled = busy;
    el.openNoteModalBtn.disabled = busy;
  }

  async function uploadFiles(fileList) {
    const files = Array.from(fileList || []);
    if (!files.length) return;

    const formData = new FormData();
    files.forEach((f) => formData.append('files', f));

    setIngestBusy(true, `Embedding ${files.length} file${files.length > 1 ? 's' : ''} into ChromaDB…`);
    try {
      const resp = await fetch('/api/documents/upload', {
        method: 'POST',
        body: formData,
      });
      const data = await resp.json();
      if (!resp.ok) {
        throw new Error(data.detail || 'Upload failed.');
      }

      const ingested = data.ingested || [];
      const totalChunks = ingested.reduce((sum, item) => sum + item.document.chunk_count, 0);
      showToast(
        `Indexed ${ingested.length} document${ingested.length === 1 ? '' : 's'} (${totalChunks} vector chunk${totalChunks === 1 ? '' : 's'}).`,
        'ok'
      );
      if (data.errors?.length) {
        data.errors.forEach((e) => showToast(`${e.filename}: ${e.error}`, 'error'));
      }
      await refreshDocuments();
    } catch (err) {
      showToast(err.message || 'Could not index file.', 'error');
    } finally {
      setIngestBusy(false);
      el.fileInput.value = '';
    }
  }

  async function handleAddNote(event) {
    event.preventDefault();
    const title = el.noteTitleInput.value.trim();
    const content = el.noteContentInput.value.trim();
    if (!title || content.length < 10) return;

    el.saveNoteBtn.disabled = true;
    el.saveNoteBtn.textContent = 'Embedding…';
    try {
      const resp = await fetch('/api/documents/note', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ title, content }),
      });
      const data = await resp.json();
      if (!resp.ok) throw new Error(data.detail || 'Could not store note.');

      closeNoteModal();
      showToast(
        `Stored "${data.document.filename}" (${data.document.chunk_count} chunk${data.document.chunk_count === 1 ? '' : 's'} · ${data.metrics.embed_ms} ms).`,
        'ok'
      );
      await refreshDocuments();
    } catch (err) {
      showToast(err.message || 'Failed to store note.', 'error');
    } finally {
      el.saveNoteBtn.disabled = false;
      el.saveNoteBtn.textContent = 'Embed & Store';
    }
  }

  async function loadSampleDocs() {
    setIngestBusy(true, 'Embedding sample documents…');
    try {
      const resp = await fetch('/api/documents/load-samples', { method: 'POST' });
      const data = await resp.json();
      if (!resp.ok) throw new Error(data.detail || 'Could not load samples.');
      showToast(`Indexed ${data.ingested.length} sample documents into ChromaDB.`, 'ok');
      await refreshDocuments();
    } catch (err) {
      showToast(err.message || 'Failed to load samples.', 'error');
    } finally {
      setIngestBusy(false);
    }
  }

  function renderEmptyEvidence() {
    state.previewDocId = null;
    el.evidenceTitle.textContent = 'Retrieval Inspector';
    el.evidenceBadge.textContent = '0';
    el.evidenceMeta.classList.add('hidden');
    el.evidenceBody.scrollTop = 0;
    el.evidenceBody.innerHTML = `
      <div class="evidence-empty">
        <p class="evidence-empty-title">No chunks inspected yet</p>
        <p class="evidence-empty-desc">Ask a question to inspect the exact ChromaDB chunks and cosine similarity scores sent to your Ollama model, or click any file in the vault to preview its stored chunks.</p>
      </div>
    `;
  }

  async function deleteDocument(docId, filename) {
    try {
      const resp = await fetch(`/api/documents/${encodeURIComponent(docId)}`, { method: 'DELETE' });
      if (!resp.ok) throw new Error('Delete failed.');
      state.selectedDocIds.delete(docId);
      if (state.previewDocId === docId) {
        if (state.activeTurnId) {
          renderEvidenceForTurn(state.activeTurnId);
        } else {
          renderEmptyEvidence();
        }
      }
      showToast(`Removed "${filename}" from vector database.`);
      await refreshDocuments();
    } catch (err) {
      showToast(err.message || 'Could not delete document.', 'error');
    }
  }

  async function clearAllDocuments() {
    try {
      const resp = await fetch('/api/documents', { method: 'DELETE' });
      if (!resp.ok) throw new Error('Failed to clear vault.');
      state.selectedDocIds.clear();
      if (state.previewDocId) {
        renderEmptyEvidence();
      }
      showToast('Cleared all vectors from ChromaDB.');
      await refreshDocuments();
    } catch (err) {
      showToast(err.message || 'Could not clear database.', 'error');
    }
  }

  async function previewDocumentChunks(docId, filename) {
    try {
      const resp = await fetch(`/api/documents/${encodeURIComponent(docId)}/chunks`);
      const data = await resp.json();
      if (!resp.ok) throw new Error(data.detail || 'Unable to load chunks.');

      state.previewDocId = docId;
      el.evidenceTitle.textContent = filename;
      el.evidenceBadge.textContent = String(data.chunks.length);
      el.evidenceMeta.classList.remove('hidden');
      el.evidenceMeta.innerHTML = `<span>Stored Document Preview</span><span>${data.chunks.length} chunk${data.chunks.length === 1 ? '' : 's'} in ChromaDB</span>`;
      el.evidenceBody.scrollTop = 0;

      el.evidenceBody.innerHTML = data.chunks
        .map(
          (chunk) => `
          <article class="evidence-card">
            <div class="evidence-card-head">
              <div class="evidence-rank">
                <span class="rank-badge">${chunk.chunk_index + 1}</span>
                <span class="evidence-source-name">Chunk #${chunk.chunk_index + 1}</span>
              </div>
              <span class="evidence-loc">${chunk.page ? `Page ${chunk.page}` : `${chunk.text.length} chars`}</span>
            </div>
            <p class="evidence-text">${escapeHtml(chunk.text)}</p>
          </article>
        `
        )
        .join('');

      setEvidenceOpen(true);
      if (window.innerWidth <= 900) {
        setVaultOpen(false);
      }
    } catch (err) {
      showToast(err.message || 'Could not inspect document chunks.', 'error');
    }
  }

  /* ------------------------------------------------------------------------
     Vector Evidence Inspector Rendering
     ------------------------------------------------------------------------ */

  function renderEvidenceForTurn(turnId, highlightRank = null) {
    const turn = state.turnsById.get(turnId);
    if (!turn) return;

    state.activeTurnId = turnId;
    state.previewDocId = null;
    const sources = turn.sources || [];
    const metrics = turn.metrics || {};

    el.evidenceTitle.textContent = 'Retrieval Inspector';
    el.evidenceBadge.textContent = String(sources.length);
    el.evidenceBody.scrollTop = 0;

    if (!sources.length) {
      el.evidenceMeta.classList.add('hidden');
      el.evidenceBody.innerHTML = `
        <div class="evidence-empty">
          <p class="evidence-empty-title">No vector matches retrieved</p>
          <p class="evidence-empty-desc">Upload documents or load the sample vault to enable cosine similarity retrieval.</p>
        </div>
      `;
      return;
    }

    el.evidenceMeta.classList.remove('hidden');
    el.evidenceMeta.innerHTML = `
      <span>Embed: <strong>${metrics.embed_ms ?? 0} ms</strong></span>
      <span>Cosine Search: <strong>${metrics.search_ms ?? 0} ms</strong></span>
      <span>Pool: <strong>${metrics.total_chunks_searched ?? 0} chunks</strong></span>
    `;

    el.evidenceBody.innerHTML = sources
      .map((src) => {
        const pct = Math.round(src.similarity * 100);
        const scoreClass = src.similarity >= 0.72 ? '' : src.similarity >= 0.5 ? 'score-mid' : 'score-low';
        const fillClass = src.similarity >= 0.72 ? 'fill-high' : src.similarity < 0.5 ? 'fill-low' : '';
        const loc = src.page ? `Page ${src.page} · Chunk #${src.chunk_index + 1}` : `Chunk #${src.chunk_index + 1}`;
        const highlighted = highlightRank === src.rank ? 'is-highlighted' : '';
        return `
          <article class="evidence-card ${highlighted}" data-evidence-rank="${src.rank}">
            <div class="evidence-card-head">
              <div class="evidence-rank">
                <span class="rank-badge">${src.rank}</span>
                <span class="evidence-source-name" title="${escapeHtml(src.source)}">${escapeHtml(src.source)}</span>
              </div>
              <span class="evidence-score ${scoreClass}" title="Cosine similarity ${src.similarity.toFixed(4)}">${pct}% (${src.similarity.toFixed(2)})</span>
            </div>
            <div class="sim-track" aria-hidden="true">
              <div class="sim-fill ${fillClass}" data-scale="${src.similarity.toFixed(4)}"></div>
            </div>
            <div class="evidence-loc">${escapeHtml(loc)}</div>
            <p class="evidence-text">${escapeHtml(src.text)}</p>
          </article>
        `;
      })
      .join('');

    // Animate precision cosine bars smoothly using transform: scaleX
    requestAnimationFrame(() => {
      el.evidenceBody.querySelectorAll('.sim-fill').forEach((bar) => {
        const scale = Math.max(0.04, Math.min(1, Number(bar.dataset.scale || 0)));
        bar.style.transform = `scaleX(${scale})`;
      });
    });

    if (highlightRank !== null) {
      const target = el.evidenceBody.querySelector(`[data-evidence-rank="${highlightRank}"]`);
      if (target) {
        target.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
      }
    }
  }

  /* ------------------------------------------------------------------------
     Chat & Live SSE Streaming Pipeline
     ------------------------------------------------------------------------ */

  function autoResizeTextarea() {
    el.questionInput.style.height = 'auto';
    el.questionInput.style.height = `${Math.min(el.questionInput.scrollHeight, 150)}px`;
  }

  function scrollChatToBottom() {
    el.chatScroll.scrollTop = el.chatScroll.scrollHeight;
  }

  function resetChatThread() {
    if (state.isStreaming) return;
    state.messages = [];
    state.turnsById.clear();
    state.activeTurnId = null;
    el.messageThread.innerHTML = '';
    el.messageThread.classList.add('hidden');
    el.emptyStage.classList.remove('hidden');
    renderEmptyEvidence();
    el.questionInput.focus();
  }

  async function sendQuestion(questionText) {
    const question = questionText.trim();
    if (!question || state.isStreaming) return;

    state.isStreaming = true;
    el.sendBtn.disabled = true;
    el.emptyStage.classList.add('hidden');
    el.messageThread.classList.remove('hidden');

    const turnId = `turn-${Date.now()}-${Math.random().toString(16).slice(2, 6)}`;
    const turnData = {
      id: turnId,
      question,
      answer: '',
      sources: [],
      metrics: {},
    };
    state.turnsById.set(turnId, turnData);

    // Build turn DOM
    const turnEl = document.createElement('div');
    turnEl.className = 'turn';
    turnEl.dataset.turnId = turnId;
    turnEl.innerHTML = `
      <div class="msg-user">${escapeHtml(question)}</div>
      <div class="msg-assistant">
        <div class="telemetry-strip">
          <div class="telemetry-phases">
            <span class="phase-chip is-active" data-phase="embed">1. Embedding</span>
            <span class="phase-chip" data-phase="search">2. Cosine Search</span>
            <span class="phase-chip" data-phase="generate">3. Synthesizing</span>
          </div>
          <button type="button" class="inspect-trigger hidden" data-inspect-turn="${turnId}">Inspect sources</button>
        </div>
        <div class="msg-body"><span class="spinner" style="display:inline-block;vertical-align:middle;margin-right:8px;"></span><span style="color:var(--ink-muted);font-size:0.9rem;">Searching vector database…</span></div>
        <div class="msg-sources-bar hidden"></div>
      </div>
    `;
    el.messageThread.appendChild(turnEl);
    scrollChatToBottom();

    const phaseEmbed = turnEl.querySelector('[data-phase="embed"]');
    const phaseSearch = turnEl.querySelector('[data-phase="search"]');
    const phaseGen = turnEl.querySelector('[data-phase="generate"]');
    const inspectBtn = turnEl.querySelector('.inspect-trigger');
    const bodyEl = turnEl.querySelector('.msg-body');
    const sourcesBar = turnEl.querySelector('.msg-sources-bar');

    const historyPayload = state.messages.slice(-6);
    const bodyPayload = {
      question,
      top_k: Number(el.topKSelect.value || 4),
      model: el.modelSelect.value || undefined,
      doc_ids: state.selectedDocIds.size > 0 ? Array.from(state.selectedDocIds) : undefined,
      history: historyPayload,
    };

    try {
      const resp = await fetch('/api/chat', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(bodyPayload),
      });

      if (!resp.ok || !resp.body) {
        throw new Error(`Server returned HTTP ${resp.status}`);
      }

      const reader = resp.body.getReader();
      const decoder = new TextDecoder('utf-8');
      let buffer = '';

      while (true) {
        const { done, value } = await reader.read();
        if (done) break;

        buffer += decoder.decode(value, { stream: true });
        const frames = buffer.split('\n\n');
        buffer = frames.pop() || '';

        for (const frame of frames) {
          if (!frame.trim()) continue;
          let eventName = 'message';
          let dataLine = '';

          for (const line of frame.split('\n')) {
            if (line.startsWith('event:')) {
              eventName = line.slice(6).trim();
            } else if (line.startsWith('data:')) {
              dataLine += line.slice(5).trim();
            }
          }

          if (!dataLine) continue;
          const payload = JSON.parse(dataLine);

          if (eventName === 'retrieval') {
            turnData.sources = payload.sources || [];
            turnData.metrics = payload.metrics || {};

            phaseEmbed.className = 'phase-chip is-done';
            phaseEmbed.textContent = `Embed ${turnData.metrics.embed_ms ?? 0}ms`;

            phaseSearch.className = 'phase-chip is-done';
            const topSim = turnData.sources.length
              ? ` · Top ${Math.round(turnData.sources[0].similarity * 100)}%`
              : '';
            phaseSearch.textContent = `Search ${turnData.metrics.search_ms ?? 0}ms${topSim}`;

            phaseGen.className = 'phase-chip is-active';
            phaseGen.textContent = `Streaming ${payload.model}`;

            if (turnData.sources.length > 0) {
              inspectBtn.classList.remove('hidden');
              inspectBtn.textContent = `Inspect ${turnData.sources.length} chunks`;

              sourcesBar.classList.remove('hidden');
              sourcesBar.innerHTML = turnData.sources
                .map(
                  (s) => `
                  <button type="button" class="source-chip" data-turn-id="${turnId}" data-rank="${s.rank}">
                    <span>[${s.rank}] ${escapeHtml(s.source)}${s.page ? ` p.${s.page}` : ''}</span>
                    <span class="source-chip-score">${Math.round(s.similarity * 100)}%</span>
                  </button>
                `
                )
                .join('');
            }

            renderEvidenceForTurn(turnId);
            bodyEl.innerHTML = '<span style="color:var(--ink-muted);font-size:0.9rem;">Synthesizing grounded response…</span>';
          } else if (eventName === 'token') {
            turnData.answer += payload.delta || '';
            bodyEl.innerHTML = renderMarkdown(turnData.answer, turnId, turnData.sources.length);
            scrollChatToBottom();
          } else if (eventName === 'done') {
            turnData.metrics = { ...turnData.metrics, ...(payload.metrics || {}) };
            phaseGen.className = 'phase-chip is-done';
            const sec = ((turnData.metrics.generate_ms || 0) / 1000).toFixed(1);
            phaseGen.textContent = `Answered in ${sec}s`;
          } else if (eventName === 'error') {
            throw new Error(payload.message || 'Streaming error from Ollama.');
          }
        }
      }

      if (!turnData.answer.trim()) {
        bodyEl.innerHTML = '<p>No response was generated by the model.</p>';
      }

      state.messages.push({ role: 'user', content: question });
      state.messages.push({ role: 'assistant', content: turnData.answer });
    } catch (err) {
      phaseGen.className = 'phase-chip';
      phaseGen.textContent = 'Error';
      const errDiv = document.createElement('div');
      errDiv.className = 'msg-error';
      errDiv.textContent = err.message || 'Could not complete RAG request.';
      turnEl.querySelector('.msg-assistant').appendChild(errDiv);
      if (!turnData.answer) {
        bodyEl.innerHTML = '<p style="color:var(--ink-muted);">Request interrupted before completion.</p>';
      }
      showToast(err.message || 'RAG request failed.', 'error');
    } finally {
      state.isStreaming = false;
      el.sendBtn.disabled = false;
      scrollChatToBottom();
    }
  }

  /* ------------------------------------------------------------------------
     Modal Controls
     ------------------------------------------------------------------------ */

  function openNoteModal() {
    el.noteModal.classList.remove('hidden');
    el.noteTitleInput.focus();
  }

  function closeNoteModal() {
    el.noteModal.classList.add('hidden');
    el.noteForm.reset();
  }

  /* ------------------------------------------------------------------------
     Event Wiring
     ------------------------------------------------------------------------ */

  function wireEvents() {
    // Drawers
    el.openVaultBtn.addEventListener('click', () => setVaultOpen(true));
    el.closeVaultBtn.addEventListener('click', () => setVaultOpen(false));
    el.toggleEvidenceBtn.addEventListener('click', () => setEvidenceOpen(!state.evidenceOpen));
    el.closeEvidenceBtn.addEventListener('click', () => setEvidenceOpen(false));
    el.drawerBackdrop.addEventListener('click', closeAllDrawers);

    window.addEventListener('resize', () => {
      if (!isOverlayViewport()) {
        el.vaultSidebar.classList.remove('is-open');
        el.evidenceDrawer.classList.remove('is-open');
        el.drawerBackdrop.classList.remove('is-open');
        el.workbench.classList.toggle('evidence-collapsed', !state.evidenceOpen);
      }
    });

    // Health & Topbar actions
    el.retryHealthBtn.addEventListener('click', refreshHealth);
    el.newChatBtn.addEventListener('click', resetChatThread);

    // Drag & drop + file picker
    el.dropzone.addEventListener('click', () => el.fileInput.click());
    el.dropzone.addEventListener('keydown', (e) => {
      if (e.key === 'Enter' || e.key === ' ') {
        e.preventDefault();
        el.fileInput.click();
      }
    });
    el.fileInput.addEventListener('change', (e) => uploadFiles(e.target.files));

    ['dragenter', 'dragover'].forEach((evt) => {
      el.dropzone.addEventListener(evt, (e) => {
        e.preventDefault();
        el.dropzone.classList.add('is-dragover');
      });
    });
    ['dragleave', 'drop'].forEach((evt) => {
      el.dropzone.addEventListener(evt, (e) => {
        e.preventDefault();
        el.dropzone.classList.remove('is-dragover');
      });
    });
    el.dropzone.addEventListener('drop', (e) => {
      uploadFiles(e.dataTransfer?.files);
    });

    // Vault actions
    el.loadSamplesBtn.addEventListener('click', loadSampleDocs);
    el.clearAllDocsBtn.addEventListener('click', clearAllDocuments);
    el.resetScopeBtn.addEventListener('click', () => {
      state.selectedDocIds.clear();
      renderDocuments();
      updateScopeUI();
    });

    // Document ledger delegation
    el.docList.addEventListener('click', (e) => {
      const btn = e.target.closest('[data-action]');
      if (!btn) return;
      const action = btn.dataset.action;
      const docId = btn.dataset.docId;
      const filename = btn.dataset.filename;

      if (action === 'scope') {
        if (state.selectedDocIds.has(docId)) {
          state.selectedDocIds.delete(docId);
        } else {
          state.selectedDocIds.add(docId);
        }
        renderDocuments();
        updateScopeUI();
      } else if (action === 'preview') {
        previewDocumentChunks(docId, filename);
      } else if (action === 'delete') {
        deleteDocument(docId, filename);
      }
    });

    // Note Modal
    el.openNoteModalBtn.addEventListener('click', openNoteModal);
    el.closeNoteModalBtn.addEventListener('click', closeNoteModal);
    el.cancelNoteBtn.addEventListener('click', closeNoteModal);
    el.noteModal.addEventListener('click', (e) => {
      if (e.target === el.noteModal) closeNoteModal();
    });
    el.noteForm.addEventListener('submit', handleAddNote);

    // Starter prompts
    el.starterGrid.addEventListener('click', (e) => {
      const card = e.target.closest('.starter-card');
      if (!card) return;
      const prompt = card.dataset.prompt;
      if (prompt) {
        el.questionInput.value = '';
        autoResizeTextarea();
        sendQuestion(prompt);
      }
    });

    // Chat submission & keyboard ergonomics
    el.chatForm.addEventListener('submit', (e) => {
      e.preventDefault();
      const q = el.questionInput.value;
      el.questionInput.value = '';
      autoResizeTextarea();
      sendQuestion(q);
    });

    el.questionInput.addEventListener('input', autoResizeTextarea);
    el.questionInput.addEventListener('keydown', (e) => {
      if (e.key === 'Enter' && !e.shiftKey) {
        e.preventDefault();
        el.chatForm.requestSubmit();
      }
    });

    // Interactive citations & inspect triggers inside message thread
    el.messageThread.addEventListener('click', (e) => {
      const citeBtn = e.target.closest('.cite-pill, .source-chip');
      if (citeBtn) {
        const turnId = citeBtn.dataset.turnId;
        const rank = Number(citeBtn.dataset.rank);
        el.messageThread.querySelectorAll('.cite-pill.is-selected').forEach((p) => p.classList.remove('is-selected'));
        if (citeBtn.classList.contains('cite-pill')) {
          citeBtn.classList.add('is-selected');
        }
        renderEvidenceForTurn(turnId, rank);
        setEvidenceOpen(true);
        return;
      }

      const inspectBtn = e.target.closest('[data-inspect-turn]');
      if (inspectBtn) {
        renderEvidenceForTurn(inspectBtn.dataset.inspectTurn);
        setEvidenceOpen(true);
      }
    });

    // Global keyboard shortcuts
    document.addEventListener('keydown', (e) => {
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'k') {
        e.preventDefault();
        el.questionInput.focus();
      } else if (e.key === 'Escape') {
        if (!el.noteModal.classList.contains('hidden')) {
          closeNoteModal();
        } else {
          closeAllDrawers();
        }
      }
    });
  }

  /* ------------------------------------------------------------------------
     Boot
     ------------------------------------------------------------------------ */

  async function init() {
    wireEvents();
    setEvidenceOpen(window.innerWidth > 1180);
    await Promise.all([refreshHealth(), refreshDocuments()]);
  }

  init();
})();
