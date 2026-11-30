import requests

#ApiError is raised when the API returns an error response (HTTP status code >= 400) or if there is a connection/timeout issue.
class ApiError(Exception):

    def __init__(self, message: str, status: int | None = None) -> None:
        super().__init__(message)
        self.status = status

#detail extracts a human-readable error message from the API response. It handles different formats of error messages, including JSON with a "detail" field, lists of validation errors, and plain text responses.
def _detail(resp) -> str:
    try:
        detail = resp.json().get("detail")
    except Exception:
        detail = None
    if isinstance(detail, str):
        return detail
    if isinstance(detail, list):  # request validation errors
        return "; ".join(str(d.get("msg", d)) if isinstance(d, dict) else str(d) for d in detail)
    return resp.text.strip()[:200] or f"HTTP {resp.status_code}"

#DocQAClient is a client for interacting with the DocQA API. It provides methods to check the health of the API, list documents, upload new documents, delete documents, and ask questions based on the uploaded documents.
class DocQAClient:
    def __init__(self, base_url: str = "http://127.0.0.1:8000") -> None:
        self._base = base_url.rstrip("/")

    def _request(self, method: str, path: str, timeout: int = 30, **kwargs):
        try:
            resp = requests.request(method, f"{self._base}{path}", timeout=timeout, **kwargs)
        except requests.ConnectionError as e:
            raise ApiError(f"Can't reach the API at {self._base}. Is the server running?") from e
        except requests.Timeout as e:
            raise ApiError(f"The API didn't answer within {timeout} seconds.") from e
        if resp.status_code >= 400:
            raise ApiError(_detail(resp), status=resp.status_code)
        return resp

    def health(self) -> dict:
        return self._request("GET", "/health").json()

    def documents(self) -> list[dict]:
        return self._request("GET", "/documents").json()

    def upload(self, name: str, data: bytes, force: bool = False) -> dict:
        resp = self._request(
            "POST", "/documents", timeout=900,  #OCR and embedding can take a while
            files={"file": (name, data, "application/pdf")},
            params={"force": "true"} if force else None,
        )
        return resp.json()

    def delete(self, doc_id: str) -> None:
        self._request("DELETE", f"/documents/{doc_id}")

    def ask(self, question: str, doc_ids: list[str] | None = None) -> dict:
        payload: dict = {"question": question}
        if doc_ids:
            payload["doc_ids"] = doc_ids
        return self._request("POST", "/ask", timeout=300, json=payload).json()