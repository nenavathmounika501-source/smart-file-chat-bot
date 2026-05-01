// PDF.js worker setup
pdfjsLib.GlobalWorkerOptions.workerSrc = 'https://cdnjs.cloudflare.com/ajax/libs/pdf.js/3.11.174/pdf.worker.min.js';

// State
let docs = [];
let pendingFiles = [];
let ollamaReady = false;

// ── Ollama Status Check ──────────────────────────────────────────────────────
async function checkOllama() {
  try {
    const r = await fetch('http://localhost:11434/api/tags');
    if (r.ok) {
      ollamaReady = true;
      document.getElementById('ollamaDot').className = 'dot ok';
      document.getElementById('ollamaText').innerHTML = '<span style="color:var(--accent2)">✓ Ollama is running</span>';
      document.getElementById('btnSend').disabled = false;
    } else {
      throw new Error();
    }
  } catch (e) {
    ollamaReady = false;
    document.getElementById('ollamaDot').className = 'dot err';
    document.getElementById('ollamaText').innerHTML = '<span style="color:var(--accent3)">✗ Run: ollama serve</span>';
    document.getElementById('btnSend').disabled = true;
  }
}

checkOllama();
setInterval(checkOllama, 5000);

// ── File Handling ────────────────────────────────────────────────────────────
document.getElementById('fileInput').addEventListener('change', function () {
  handleFiles(this.files);
});

document.getElementById('btnProcess').addEventListener('click', processFiles);
document.getElementById('btnClear').addEventListener('click', clearChat);
document.getElementById('btnSend').addEventListener('click', sendMessage);

document.getElementById('chatInput').addEventListener('keydown', function (e) {
  if (e.key === 'Enter' && !e.shiftKey) {
    e.preventDefault();
    sendMessage();
  }
});

document.getElementById('chatInput').addEventListener('input', function () {
  autoResize(this);
});

// Drag and drop
const zone = document.getElementById('uploadZone');
zone.addEventListener('dragover', function (e) {
  e.preventDefault();
  zone.style.borderColor = 'var(--accent)';
});
zone.addEventListener('dragleave', function () {
  zone.style.borderColor = '';
});
zone.addEventListener('drop', function (e) {
  e.preventDefault();
  zone.style.borderColor = '';
  handleFiles(e.dataTransfer.files);
});

function handleFiles(files) {
  pendingFiles = Array.from(files);
  document.getElementById('btnProcess').disabled = pendingFiles.length === 0;
}

// ── Text Extraction ──────────────────────────────────────────────────────────
async function extractText(file) {
  const ext = file.name.split('.').pop().toLowerCase();

  if (ext === 'txt') {
    return await file.text();
  }

  if (ext === 'pdf') {
    const buf = await file.arrayBuffer();
    const pdf = await pdfjsLib.getDocument({ data: new Uint8Array(buf) }).promise;
    let text = '';
    for (let i = 1; i <= pdf.numPages; i++) {
      const page = await pdf.getPage(i);
      const content = await page.getTextContent();
      let pageText = '';
      let lastY = null;
      for (const item of content.items) {
        if (!item.str) continue;
        if (lastY !== null && Math.abs(item.transform[5] - lastY) > 8) {
          pageText += '\n';
        }
        pageText += item.str + ' ';
        lastY = item.transform[5];
      }
      text += pageText.trim() + '\n\n';
    }
    return text.trim();
  }

  try {
    return await file.text();
  } catch (e) {
    return '';
  }
}

// ── Text Chunking ────────────────────────────────────────────────────────────
function chunkText(text, size = 600, overlap = 80) {
  const paras = text.split(/\n\n+/).filter(p => p.trim().length > 20);
  if (paras.length > 1) {
    const chunks = [];
    let current = '';
    for (const para of paras) {
      if ((current + para).length > size && current.length > 0) {
        chunks.push(current.trim());
        current = para + '\n\n';
      } else {
        current += para + '\n\n';
      }
    }
    if (current.trim()) chunks.push(current.trim());
    return chunks;
  }
  const chunks = [];
  let i = 0;
  while (i < text.length) {
    chunks.push(text.slice(i, i + size));
    i += size - overlap;
  }
  return chunks;
}

// ── Process Files ────────────────────────────────────────────────────────────
async function processFiles() {
  if (!pendingFiles.length) return;
  const btn = document.getElementById('btnProcess');
  btn.disabled = true;
  btn.innerHTML = '<span class="spinner"></span> Processing...';

  for (const file of pendingFiles) {
    try {
      const text = await extractText(file);
      const chunks = chunkText(text);
      docs = docs.filter(d => d.name !== file.name);
      docs.push({ name: file.name, chunks });
      addFileChip(file.name, chunks.length);
    } catch (e) {
      console.error(e);
    }
  }

  btn.innerHTML = '⚡ Process Files';
  btn.disabled = false;
  pendingFiles = [];
}

function addFileChip(name, count) {
  const welcome = document.getElementById('welcome');
  if (welcome) welcome.remove();

  const list = document.getElementById('filesList');
  const existing = list.querySelector(`[data-name="${name}"]`);
  if (existing) {
    existing.querySelector('.fchunks').textContent = count + ' chunks';
    return;
  }

  const div = document.createElement('div');
  div.className = 'file-chip';
  div.setAttribute('data-name', name);
  div.innerHTML = `<div class="fdot"></div><div class="fname">${name}</div><div class="fchunks">${count} chunks</div>`;
  list.appendChild(div);
}

// ── Retrieval ────────────────────────────────────────────────────────────────
function retrieve(query, k = 5) {
  if (!docs.length) return [];
  const queryWords = query.toLowerCase().split(/\s+/).filter(w => w.length > 2);
  const scored = [];

  for (const doc of docs) {
    for (const chunk of doc.chunks) {
      const lower = chunk.toLowerCase();
      let score = 0;
      for (const word of queryWords) {
        if (lower.includes(word)) score++;
      }
      scored.push({ text: chunk, source: doc.name, score });
    }
  }

  scored.sort((a, b) => b.score - a.score);
  const hits = scored.filter(s => s.score > 0).slice(0, k);
  return hits.length > 0 ? hits : scored.slice(0, k);
}

// ── Ollama API Call ──────────────────────────────────────────────────────────
async function callOllama(prompt) {
  const res = await fetch('http://localhost:11434/api/generate', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ model: 'llama3.2', prompt: prompt, stream: false })
  });
  if (!res.ok) throw new Error('Ollama error ' + res.status);
  const data = await res.json();
  return data.response.trim();
}

// ── Send Message ─────────────────────────────────────────────────────────────
async function sendMessage() {
  if (!ollamaReady) {
    alert('Ollama not running!\nOpen PowerShell and run: ollama serve');
    return;
  }

  const input = document.getElementById('chatInput');
  const question = input.value.trim();
  if (!question) return;

  input.value = '';
  input.style.height = 'auto';
  document.getElementById('btnSend').disabled = true;

  appendMessage('user', question);
  const typingEl = appendTyping();

  try {
    let answer;
    let source = null;

    if (docs.length > 0) {
      const chunks = retrieve(question);
      const context = chunks.map(c => c.text).join('\n\n---\n\n');
      const sources = [...new Set(chunks.map(c => c.source))];

      const prompt = `You are a helpful AI assistant.
Use the context below if it is relevant to the question. If relevant, answer from it.
If the context is NOT relevant, answer from your general knowledge.
Always be helpful and never refuse to answer.

Context:
${context}

Question: ${question}
Answer:`;

      answer = await callOllama(prompt);
      if (chunks[0]?.score > 0) source = sources.join(', ');
    } else {
      answer = await callOllama(question);
    }

    typingEl.remove();
    appendMessage('ai', answer, source);
  } catch (e) {
    typingEl.remove();
    appendMessage('ai', '⚠️ Error: ' + e.message + '\n\nMake sure ollama serve is running!');
  }

  document.getElementById('btnSend').disabled = false;
  input.focus();
}

// ── UI Helpers ────────────────────────────────────────────────────────────────
function appendMessage(role, text, source = null) {
  const messages = document.getElementById('messages');
  const div = document.createElement('div');
  div.className = 'msg ' + role;

  const avatar = role === 'ai' ? '🧠' : '👤';
  const sourceHtml = source
    ? `<div class="msg-source">📄 Source: ${source}</div>`
    : '';

  div.innerHTML = `
    <div class="msg-av">${avatar}</div>
    <div class="msg-body">
      <div class="msg-bubble">${text.replace(/\n/g, '<br>')}</div>
      ${sourceHtml}
    </div>`;

  messages.appendChild(div);
  messages.scrollTop = messages.scrollHeight;
}

function appendTyping() {
  const messages = document.getElementById('messages');
  const div = document.createElement('div');
  div.className = 'msg ai';
  div.innerHTML = `
    <div class="msg-av">🧠</div>
    <div class="msg-body">
      <div class="typing">
        <span></span><span></span><span></span>
      </div>
    </div>`;
  messages.appendChild(div);
  messages.scrollTop = messages.scrollHeight;
  return div;
}

function autoResize(el) {
  el.style.height = 'auto';
  el.style.height = Math.min(el.scrollHeight, 90) + 'px';
}

function clearChat() {
  document.getElementById('messages').innerHTML = '';
}
