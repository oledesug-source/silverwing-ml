"""Restricted, credential-free HTTP client for explicitly allowlisted hosts."""

from __future__ import annotations

import hashlib
import json
import ssl
import urllib.error
import urllib.parse
import urllib.request


class InternetEngine:
    name = "internet"
    version = "allowlist-http-v1"
    allowed_hosts = frozenset({"api.github.com", "github.com", "codeload.github.com", "registry.npmjs.org", "pypi.org", "files.pythonhosted.org"})

    def __init__(self, allowed_hosts=None, max_bytes: int = 1_000_000) -> None:
        self.allowed_hosts = frozenset(allowed_hosts or self.allowed_hosts)
        self.max_bytes = max_bytes

    def _validate(self, url: str) -> urllib.parse.SplitResult:
        parsed = urllib.parse.urlparse(url)
        if parsed.scheme != "https" or parsed.hostname not in self.allowed_hosts:
            raise ValueError(f"URL host/scheme is not allowlisted: {parsed.hostname!r}")
        if parsed.username or parsed.password:
            raise ValueError("credentials in URLs are not accepted")
        return parsed

    def execute(self, operation: str, **kwargs):
        if operation != "fetch":
            raise ValueError(f"unsupported internet operation: {operation}")
        url = kwargs["url"]
        self._validate(url)
        request = urllib.request.Request(url, headers={"User-Agent": "silverwing-swr02/1.0", "Accept": "application/json, text/plain"})
        context = ssl.create_default_context()
        try:
            with urllib.request.urlopen(request, timeout=float(kwargs.get("timeout_seconds", 15)), context=context) as response:
                # Redirects are not implicitly trusted: a allowlisted URL must
                # not become a credential-free client for an arbitrary host.
                self._validate(response.geturl())
                body = response.read(self.max_bytes + 1)
                if len(body) > self.max_bytes:
                    raise ValueError("response exceeds configured byte limit")
                return {
                    "status": int(response.status),
                    "url": response.geturl(),
                    "content_type": response.headers.get("Content-Type", ""),
                    "bytes": len(body),
                    "sha256": hashlib.sha256(body).hexdigest(),
                    "body": body.decode("utf-8", errors="replace"),
                }
        except urllib.error.HTTPError as exc:
            return {"status": int(exc.code), "url": url, "error": "HTTP error", "bytes": 0}
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise RuntimeError(f"network request failed: {type(exc).__name__}") from exc

    def fetch_json(self, url: str):
        result = self.execute("fetch", url=url)
        if result.get("status") != 200:
            raise RuntimeError(f"HTTP status {result.get('status')}")
        return json.loads(result["body"])
