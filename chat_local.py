"""Local text-completion interface for the project's own toy checkpoint."""
import argparse
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import math
from pathlib import Path
import socket

import torch
from train import GPT

BASE = Path(__file__).resolve().parent
ASSETS = BASE / "playground"
CHECKPOINT = BASE / "runs" / "smoke-01" / "model.pt"
ROUTES = {"/":("index.html","text/html"), "/style.css":("style.css","text/css"), "/app.js":("app.js","application/javascript")}

@torch.inference_mode()
def complete(text, length, temp, model, device):
    ids = list(text.encode("utf-8"))[-model.context:]
    truncated = len(text.encode("utf-8")) > model.context
    generated = bytearray()
    for _ in range(length):
        x = torch.tensor([ids[-model.context:]], device=device, dtype=torch.long)
        logits = model(x)[0, -1].float()
        new = int(logits.argmax().item() if temp == 0 else torch.multinomial((logits/temp).softmax(-1), 1).item())
        ids.append(new)
        generated.append(new)
    return {"continuation":generated.decode("utf-8",errors="replace"),"new_bytes":len(generated),"prompt_truncated":truncated,"device":"RTX 3080" if device=="cuda" else "CPU"}

class Handler(BaseHTTPRequestHandler):
    def setup(self):
        super().setup()
        self.connection.settimeout(12)

    def send_payload(self, status, data, media_type):
        self.send_response(status)
        self.send_header("Content-Type", media_type+"; charset=utf-8")
        self.send_header("Content-Length",str(len(data)))
        self.send_header("Cache-Control","no-store")
        self.send_header("X-Content-Type-Options","nosniff")
        self.send_header("Content-Security-Policy","default-src 'none'; script-src 'self'; style-src 'self'; connect-src 'self'; base-uri 'none'; frame-ancestors 'none'; form-action 'self'")
        self.end_headers()
        self.wfile.write(data)

    def send_json(self, status, data):
        self.send_payload(status,json.dumps(data).encode("utf-8"),"application/json")

    def local_request(self):
        host = self.headers.get("Host","")
        return host in self.server.allowed_hosts

    def do_GET(self):
        if not self.local_request():
            return self.send_json(403,{"error":"Local host required."})
        if self.path=="/health":
            return self.send_json(200,{"app":"phainon-tiny-gpt-playground","device":self.server.device,"context_bytes":self.server.model.context})
        asset=ROUTES.get(self.path)
        if not asset:
            return self.send_json(404,{"error":"Not found."})
        filename,kind=asset
        self.send_payload(200,(ASSETS/filename).read_bytes(),kind)

    def do_POST(self):
        if not self.local_request() or (self.headers.get("Origin") and self.headers["Origin"] not in self.server.allowed_origins):
            return self.send_json(403,{"error":"Open the local playground directly."})
        if self.path!="/complete":
            return self.send_json(404,{"error":"Not found."})
        if self.headers.get_content_type()!="application/json":
            return self.send_json(415,{"error":"JSON required."})
        try:
            size=int(self.headers.get("Content-Length","0"))
            if not 1 <= size <= 8192:
                return self.send_json(413,{"error":"Use a shorter prompt."})
            data=json.loads(self.rfile.read(size)); text=data["text"]; length=data["length"]; temp=data["temperature"]
            if not isinstance(text,str) or not text.strip() or len(text.encode("utf-8"))>2048:
                raise ValueError()
            if type(length) is not int or not 1<=length<=120:
                raise ValueError()
            if type(temp) not in (float,int) or not math.isfinite(temp) or not 0<=temp<=1.5:
                raise ValueError()
        except (ValueError,TypeError,KeyError,UnicodeError,socket.timeout):
            return self.send_json(400,{"error":"Enter a prompt, a length from 1 to 120 and a temperature from 0 to 1.5."})
        try:
            result=complete(text,length,temp,self.server.model,self.server.device)
        except RuntimeError:
            return self.send_json(503,{"error":"Model generation failed. Try a shorter completion."})
        self.send_json(200,result)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--port",type=int,default=8769)
    a=p.parse_args()
    if not 1024<=a.port<=65535:
        p.error("Choose a local port between 1024 and 65535")
    device="cuda" if torch.cuda.is_available() else "cpu"
    if device=="cpu":
        torch.set_num_threads(2)
    saved=torch.load(CHECKPOINT,map_location="cpu",weights_only=True)
    model=GPT(saved["preset"])
    model.load_state_dict(saved["model"])
    with HTTPServer(("127.0.0.1",a.port),Handler) as server:
        server.model=model.to(device).eval()
        server.device=device
        server.allowed_hosts={f"127.0.0.1:{a.port}",f"localhost:{a.port}"}
        server.allowed_origins={"http://"+v for v in server.allowed_hosts}
        print(f"Open http://127.0.0.1:{a.port}/ ({device}, local only)",flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass

if __name__=="__main__":
    main()
