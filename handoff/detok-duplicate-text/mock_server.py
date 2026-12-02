"""Fake /generate that echoes the target through the real DetokenizeState, with rows cut
like the scheduler cuts them (first token alone, then every stream_interval tokens).
No GPU needed; validates repro_client.py. Usage: python mock_server.py PORT [TOKENIZER]"""
import json, re, sys
from array import array
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from transformers import AutoTokenizer
from sglang.srt.managers.incremental_detokenize import DetokenizeHeader, DetokenizeState

TOK = AutoTokenizer.from_pretrained(sys.argv[2] if len(sys.argv) > 2 else "Qwen/Qwen3-0.6B")
EOS = TOK.convert_tokens_to_ids("<|im_end|>")

def trim(output, finished, no_stop_trim):
    if finished and isinstance(finished.get("matched"), int) and isinstance(output, list):
        return output[:-1]
    return output

def rows_for(n, stream, k):
    sizes, i = [], 0
    while i < n:
        s = (1 if i == 0 else k) if stream else 50
        sizes.append(min(s, n - i)); i += s
    return sizes

def generate(prompt, k, stream):
    target = re.search(r"：(.*?)<\|im_end\|>", prompt, re.S).group(1)
    ids = TOK.encode(target, add_special_tokens=False) + [EOS]
    header = DetokenizeHeader(prompt_tail_ids=array("q", TOK.encode(prompt)[-5:]), skip_special_tokens=True,
                              spaces_between_special_tokens=True, no_stop_trim=False, http_worker_ipc=None)
    s = DetokenizeState.from_header(header=header, vocab_size=None)
    text, sent, i = "", [], 0
    for size in rows_for(len(ids), stream, k):
        row = ids[i:i + size]; i += size
        fin = {"type": "stop", "matched": EOS} if i >= len(ids) else None
        s.append_row(rid="r", output_ids=row, completion_tokens=i, is_beam=False, vocab_size=None)
        read_ids, surr_ids = s.decode_inputs(finished_reason=fin, trim_matched_stop=trim)
        text += s.step(read_text=TOK.decode(read_ids, skip_special_tokens=True),
                       surr_text=TOK.decode(surr_ids, skip_special_tokens=True), finished_reason=fin, trim_matched_stop=trim)
        sent.append({"text": text, "output_ids": ids[:i], "meta_info": {"completion_tokens": i}})
    return sent

class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        chunks = generate(body["text"], body["sampling_params"].get("stream_interval") or 1, body.get("stream"))
        self.send_response(200); self.end_headers()
        if body.get("stream"):
            for c in chunks:
                self.wfile.write(b"data: " + json.dumps(c, ensure_ascii=False).encode() + b"\n\n")
            self.wfile.write(b"data: [DONE]\n\n")
        else:
            self.wfile.write(json.dumps(chunks[-1], ensure_ascii=False).encode())

ThreadingHTTPServer(("127.0.0.1", int(sys.argv[1])), H).serve_forever()
