import os, hashlib, tempfile, json, urllib.request
from flask import Flask, request, jsonify, render_template_string
import pypdf
import docx

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 50 * 1024 * 1024

OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL = "llama3.2"
STORE_FILE = "doc_store.json"

# ── Simple JSON-based document store ─────────────────────────────────────────
def load_store():
    if os.path.exists(STORE_FILE):
        with open(STORE_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    return []

def save_store(chunks):
    with open(STORE_FILE, "w", encoding="utf-8") as f:
        json.dump(chunks, f, ensure_ascii=False)

# ── Text extraction ───────────────────────────────────────────────────────────
def extract_text(file_bytes, filename):
    ext = filename.rsplit(".", 1)[-1].lower()
    if ext == "txt":
        return file_bytes.decode("utf-8", errors="ignore")
    elif ext == "pdf":
        with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
            tmp.write(file_bytes)
            tmp_path = tmp.name
        reader = pypdf.PdfReader(tmp_path)
        text = "\n".join(p.extract_text() or "" for p in reader.pages)
        os.unlink(tmp_path)
        return text
    elif ext in ("doc", "docx"):
        with tempfile.NamedTemporaryFile(suffix=".docx", delete=False) as tmp:
            tmp.write(file_bytes)
            tmp_path = tmp.name
        document = docx.Document(tmp_path)
        text = "\n".join(p.text for p in document.paragraphs if p.text.strip())
        os.unlink(tmp_path)
        return text
    return ""

# ── Chunking ──────────────────────────────────────────────────────────────────
def chunk_text(text, filename):
    words = text.split()
    chunks = []
    SIZE, OVERLAP = 400, 80
    for i in range(0, len(words), SIZE - OVERLAP):
        chunk = " ".join(words[i:i + SIZE])
        if len(chunk.strip()) > 20:
            chunks.append({"text": chunk, "source": filename})
        if i + SIZE >= len(words):
            break
    return chunks

# ── TF-IDF style keyword retrieval ───────────────────────────────────────────
def tokenize(text):
    return set(text.lower().replace(",", " ").replace(".", " ").split())

def score_chunk(query_tokens, chunk_text):
    chunk_tokens = tokenize(chunk_text)
    if not chunk_tokens:
        return 0
    return len(query_tokens & chunk_tokens) / len(query_tokens | chunk_tokens)

def retrieve(query, top_k=4):
    chunks = load_store()
    if not chunks:
        return []
    query_tokens = tokenize(query)
    scored = [(score_chunk(query_tokens, c["text"]), c) for c in chunks]
    scored.sort(key=lambda x: x[0], reverse=True)
    return [c for score, c in scored[:top_k] if score > 0.01]

# ── Ollama call ───────────────────────────────────────────────────────────────
def ask_ollama(query, chunks):
    if chunks:
        ctx = "\n\n---\n\n".join(f'[From: "{c["source"]}"]\n{c["text"]}' for c in chunks)
        prompt = (
            "You are a Smart-File AI Assistant.\n"
            "Answer using ONLY the document chunks below.\n"
            "Be accurate and concise.\n"
            "End your answer with: (Source: FILENAME) using the actual filename.\n"
            "If the answer is not in the chunks, say exactly: "
            "I could not find this information in the uploaded files.\n\n"
            f"Document context:\n{ctx}\n\nQuestion: {query}\nAnswer:"
        )
        mode = "document"
    else:
        prompt = (
            "You are a helpful AI Assistant.\n"
            "Answer the question using your general knowledge.\n"
            "Be helpful and concise.\n\n"
            f"Question: {query}\nAnswer:"
        )
        mode = "general"

    payload = json.dumps({"model": MODEL, "prompt": prompt, "stream": False}).encode()
    req = urllib.request.Request(
        OLLAMA_URL,
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST"
    )
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            data = json.loads(resp.read())
            return data.get("response", "No response."), mode
    except Exception as e:
        return f"Ollama error: {e}. Is Ollama running? Run: ollama serve", "error"

# ── Flask routes ──────────────────────────────────────────────────────────────
@app.route("/")
def index():
    return render_template_string(HTML)

@app.route("/upload", methods=["POST"])
def upload():
    try:
        if "file" not in request.files:
            return jsonify({"error": "No file sent"}), 400
        f = request.files["file"]
        raw = f.read()
        text = extract_text(raw, f.filename)
        if not text.strip():
            return jsonify({"error": f"No text found in {f.filename}"}), 400
        new_chunks = chunk_text(text, f.filename)
        all_chunks = [c for c in load_store() if c["source"] != f.filename]
        all_chunks.extend(new_chunks)
        save_store(all_chunks)
        return jsonify({"filename": f.filename, "chunks": len(new_chunks)})
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/delete", methods=["POST"])
def delete():
    fname = request.json.get("filename")
    chunks = [c for c in load_store() if c["source"] != fname]
    save_store(chunks)
    return jsonify({"ok": True})

@app.route("/files", methods=["GET"])
def list_files():
    chunks = load_store()
    files = list(set(c["source"] for c in chunks))
    return jsonify({"files": files})

@app.route("/chat", methods=["POST"])
def chat():
    try:
        query = request.json.get("query", "").strip()
        if not query:
            return jsonify({"error": "Empty question"}), 400
        chunks = retrieve(query)
        answer, mode = ask_ollama(query, chunks)
        sources = list(set(c["source"] for c in chunks))
        return jsonify({"answer": answer, "mode": mode, "sources": sources})
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/clear_chat", methods=["POST"])
def clear_chat():
    return jsonify({"ok": True})

# ── HTML UI ───────────────────────────────────────────────────────────────────
HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>Smart-File AI Assistant</title>
<style>
*{box-sizing:border-box;margin:0;padding:0}
body{font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',sans-serif;background:#f0f2f5;height:100vh;display:flex;flex-direction:column}
header{background:#1a1a2e;color:#fff;padding:14px 24px;display:flex;align-items:center;gap:12px;flex-shrink:0}
header h1{font-size:17px;font-weight:600}
.tag{margin-left:auto;background:#27ae60;color:#fff;font-size:11px;padding:4px 10px;border-radius:20px}
.layout{display:flex;flex:1;overflow:hidden}
aside{width:260px;background:#fff;border-right:1px solid #e0e0e0;display:flex;flex-direction:column;flex-shrink:0}
.aside-top{padding:16px;border-bottom:1px solid #f0f0f0}
.aside-top h3{font-size:11px;font-weight:600;color:#888;text-transform:uppercase;letter-spacing:.05em;margin-bottom:10px}
.model-box{background:#f0fff4;border:1px solid #b2dfdb;border-radius:8px;padding:10px 14px}
.model-box p{font-size:13px;color:#2e7d52;font-weight:500}
.model-box small{font-size:11px;color:#4caf7d}
.upload-box{margin:14px;border:2px dashed #ccc;border-radius:10px;padding:18px 12px;text-align:center;cursor:pointer;transition:.2s}
.upload-box:hover{border-color:#5c6bc0;background:#f5f3ff}
.upload-box .ico{font-size:28px;margin-bottom:6px}
.upload-box p{font-size:12px;color:#999;line-height:1.5}
#file-input{display:none}
#file-list{flex:1;overflow-y:auto;padding:0 10px}
.fchip{display:flex;align-items:center;gap:8px;padding:8px 10px;background:#fafafa;border-radius:7px;margin-bottom:6px;border:1px solid #eee}
.fchip .fname{font-size:12px;flex:1;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;color:#333}
.fchip .del{background:none;border:none;color:#ccc;cursor:pointer;font-size:15px;padding:0 3px}
.fchip .del:hover{color:#e53935}
.ext{font-size:9px;font-weight:700;padding:2px 5px;border-radius:3px;flex-shrink:0}
.e-pdf{background:#fde8e8;color:#c62828}
.e-txt{background:#e3f2fd;color:#1565c0}
.e-doc{background:#e8f5e9;color:#2e7d32}
.btns{padding:12px;display:flex;gap:8px;border-top:1px solid #f0f0f0}
.btns button{flex:1;padding:7px;font-size:11px;border:1px solid #ddd;background:#fff;border-radius:6px;cursor:pointer;color:#555}
.btns button:hover{background:#f5f5f5}
main{flex:1;display:flex;flex-direction:column;overflow:hidden}
#chatbox{flex:1;overflow-y:auto;padding:20px 24px;display:flex;flex-direction:column;gap:12px}
.bub{max-width:78%;padding:12px 16px;border-radius:14px;font-size:14px;line-height:1.65;white-space:pre-wrap;word-break:break-word}
.bub-user{align-self:flex-end;background:#1a1a2e;color:#fff;border-radius:14px 14px 3px 14px}
.bub-ai{align-self:flex-start;background:#fff;border:1px solid #e8e8e8;border-radius:14px 14px 14px 3px;color:#222}
.badge{display:inline-block;margin-top:8px;font-size:11px;padding:3px 10px;border-radius:20px;font-weight:500}
.b-src{background:#e8f5e9;color:#2e7d32}
.b-gen{background:#e3f2fd;color:#1565c0}
.b-warn{background:#fff8e1;color:#f57f17}
.b-err{background:#fde8e8;color:#c62828}
.sysmsg{align-self:center;font-size:12px;color:#bbb;padding:4px 14px;background:#f8f8f8;border-radius:20px}
.thinking{align-self:flex-start;color:#aaa;font-size:13px;font-style:italic;padding:6px 0}
#input-row{padding:14px 20px;border-top:1px solid #e8e8e8;display:flex;gap:10px;background:#fff;flex-shrink:0}
#msg-input{flex:1;padding:11px 16px;border:1px solid #ddd;border-radius:10px;font-size:14px;resize:none;font-family:inherit;outline:none;min-height:44px;max-height:120px;background:#fafafa}
#msg-input:focus{border-color:#5c6bc0;background:#fff}
#send-btn{padding:10px 22px;background:#1a1a2e;color:#fff;border:none;border-radius:10px;cursor:pointer;font-size:14px;font-weight:500;flex-shrink:0}
#send-btn:hover{background:#16213e}
#send-btn:disabled{opacity:.4;cursor:default}
</style>
</head>
<body>
<header>
  <span style="font-size:22px">📂</span>
  <h1>Smart-File AI Assistant</h1>
  <span class="tag">Free &amp; Local — No API Key</span>
</header>
<div class="layout">
  <aside>
    <div class="aside-top">
      <h3>AI Model</h3>
      <div class="model-box">
        <p>Llama 3.2 (Local)</p>
        <small>Running via Ollama — 100% free</small>
      </div>
    </div>
    <div class="upload-box" onclick="document.getElementById('file-input').click()">
      <div class="ico">📄</div>
      <p>Click to upload<br>PDF · TXT · DOC · DOCX</p>
    </div>
    <input type="file" id="file-input" multiple accept=".pdf,.txt,.doc,.docx" onchange="uploadFiles(this.files)">
    <div id="file-list"><p style="font-size:12px;color:#ccc;text-align:center;padding:16px 10px">No files yet</p></div>
    <div class="btns">
      <button onclick="clearChat()">Clear Chat</button>
      <button onclick="clearAll()">Clear Files</button>
    </div>
  </aside>
  <main>
    <div id="chatbox">
      <div class="sysmsg">Free local AI — no API key needed!</div>
      <div class="bub bub-ai">Hello! Upload files and ask questions, or just chat with me directly!<br><span class="badge b-gen">Local AI ready</span></div>
    </div>
    <div id="input-row">
      <textarea id="msg-input" placeholder="Ask anything..." onkeydown="handleKey(event)" oninput="autoResize(this)"></textarea>
      <button id="send-btn" onclick="send()">Send</button>
    </div>
  </main>
</div>
<script>
let files=new Set(),busy=false;

async function uploadFiles(list){
  for(const file of list){
    if(files.has(file.name)){sysmsg(file.name+' already uploaded');continue;}
    sysmsg('Uploading '+file.name+'...');
    const fd=new FormData();
    fd.append('file',file);
    try{
      const r=await fetch('/upload',{method:'POST',body:fd});
      const d=await r.json();
      if(d.error){sysmsg('Error: '+d.error);continue;}
      files.add(file.name);
      sysmsg('Done: '+file.name+' ('+d.chunks+' chunks)');
      renderFiles();
    }catch(e){sysmsg('Upload failed: '+e.message);}
  }
  document.getElementById('file-input').value='';
}

async function delFile(name){
  await fetch('/delete',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({filename:name})});
  files.delete(name);renderFiles();sysmsg('Removed '+name);
}

async function clearAll(){for(const f of [...files])await delFile(f);}

function renderFiles(){
  const el=document.getElementById('file-list');el.innerHTML='';
  if(!files.size){el.innerHTML='<p style="font-size:12px;color:#ccc;text-align:center;padding:16px 10px">No files yet</p>';return;}
  for(const name of files){
    const ext=name.split('.').pop().toLowerCase();
    const cls=ext==='pdf'?'e-pdf':ext==='txt'?'e-txt':'e-doc';
    const d=document.createElement('div');d.className='fchip';
    d.innerHTML='<span class="ext '+cls+'">'+ext.toUpperCase()+'</span>'
      +'<span class="fname" title="'+name+'">'+name+'</span>'
      +'<button class="del" onclick="delFile(\''+name+'\')">x</button>';
    el.appendChild(d);
  }
}

function sysmsg(t){
  const box=document.getElementById('chatbox');
  const el=document.createElement('div');el.className='sysmsg';el.textContent=t;
  box.appendChild(el);box.scrollTop=box.scrollHeight;
}

function bubble(role,html){
  const box=document.getElementById('chatbox');
  const el=document.createElement('div');
  el.className='bub '+(role==='user'?'bub-user':'bub-ai');
  el.innerHTML=html;box.appendChild(el);box.scrollTop=box.scrollHeight;
}

let thinkEl=null;
function showThink(){
  const box=document.getElementById('chatbox');
  thinkEl=document.createElement('div');thinkEl.className='thinking';
  thinkEl.textContent='Thinking... (may take a few seconds)';
  box.appendChild(thinkEl);box.scrollTop=box.scrollHeight;
}
function hideThink(){if(thinkEl){thinkEl.remove();thinkEl=null;}}

async function send(){
  if(busy)return;
  const inp=document.getElementById('msg-input');
  const q=inp.value.trim();if(!q)return;
  inp.value='';inp.style.height='';
  bubble('user',esc(q));
  busy=true;document.getElementById('send-btn').disabled=true;showThink();
  try{
    const r=await fetch('/chat',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({query:q})});
    const d=await r.json();hideThink();
    if(d.error){bubble('ai',esc(d.error)+'<br><span class="badge b-err">Error</span>');}
    else{renderAnswer(d.answer,d.mode,d.sources);}
  }catch(e){hideThink();bubble('ai','Error: '+esc(e.message));}
  busy=false;document.getElementById('send-btn').disabled=false;
  document.getElementById('msg-input').focus();
}

function renderAnswer(text,mode,sources){
  const notFound=text.toLowerCase().includes('could not find this information');
  const pat=/[(]Source:([^)]+)[)]/i;
  const m=text.match(pat);
  let body=esc(text),badge='';
  if(notFound){
    badge='<span class="badge b-warn">Not found in uploaded files</span>';
  }else if(m){
    body=esc(text.replace(m[0],'').trim());
    badge='<span class="badge b-src">Source: '+esc(m[1].trim())+'</span>';
  }else if(mode==='document'&&sources&&sources.length){
    badge='<span class="badge b-src">Source: '+esc(sources.join(', '))+'</span>';
  }else{
    badge='<span class="badge b-gen">General knowledge</span>';
  }
  bubble('ai',body+'<br>'+badge);
}

async function clearChat(){
  await fetch('/clear_chat',{method:'POST'});
  document.getElementById('chatbox').innerHTML='<div class="sysmsg">Chat cleared</div>';
}

function esc(s){return String(s).replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;').replace(/\n/g,'<br>');}
function handleKey(e){if(e.key==='Enter'&&!e.shiftKey){e.preventDefault();send();}}
function autoResize(el){el.style.height='';el.style.height=Math.min(el.scrollHeight,120)+'px';}
</script>
</body>
</html>"""

if __name__ == "__main__":
    print("\n Smart-File AI Assistant — No API Key, 100% Free")
    print(" Open http://localhost:5000 in your browser\n")
    app.run(debug=False, port=5000)
