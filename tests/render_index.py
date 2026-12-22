import re
import sys

sys.path.insert(0, ".")
import importlib

appmod = importlib.import_module("app.app")
from flask import render_template

with appmod.app.test_request_context("/"):
    html = render_template("index.html", asr_model="small", live_model="base", live_available=True)
inline = re.findall(r"<script>(.*?)</script>", html, re.S)
assert len(inline) == 1, "harus tepat satu <script> inline"
assert "socket.io.js" in html, "socket.io harus dimuat saat live_available"
open(sys.argv[1], "w", encoding="utf-8").write(inline[0])
print("OK ->", sys.argv[1])
