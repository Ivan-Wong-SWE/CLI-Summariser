"""Integration test for the URL path: a real local HTTP server and real
extraction/chunking/summarisation, with only the model-server transport faked."""

import http.server
import threading

from cli_summariser.summariser import summarise

HTML = (
    "<html><head><title>ignore me</title></head><body>"
    "<nav>menu</nav>"
    "<p>The Achilles tendon ruptures most often two to six centimetres "
    "proximal to its insertion.</p>"
    "<footer>copyright</footer>"
    "</body></html>"
)


class _Handler(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        body = HTML.encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


def test_a_url_source_flows_through_extraction_and_summarisation(
    fake_session, word_tokens
):
    server = http.server.HTTPServer(("127.0.0.1", 0), _Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        url = f"http://127.0.0.1:{server.server_port}/article"
        result = summarise(input=url, session=fake_session)
    finally:
        server.shutdown()
        thread.join(timeout=5)

    assert "Achilles tendon" in result.source
    assert "menu" not in result.source
    assert result.summary == "a chunk summary"
