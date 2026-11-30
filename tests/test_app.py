from types import SimpleNamespace

import pytest
import requests

from docqa import api_client
from docqa.api_client import ApiError, DocQAClient


class FakeResponse:
    def __init__(self, data=None, status=200, text=""):
        self._data = data
        self.status_code = status
        self.text = text

    def json(self):
        if self._data is None:
            raise ValueError("no json")
        return self._data


@pytest.fixture
def http(monkeypatch):
    state = SimpleNamespace(calls=[], response=FakeResponse({}))

    def fake_request(method, url, **kwargs):
        state.calls.append(dict(method=method, url=url, **kwargs))
        if isinstance(state.response, Exception):
            raise state.response
        return state.response

    monkeypatch.setattr(api_client.requests, "request", fake_request)
    return state


def client():
    return DocQAClient("http://api:9000/")  #trailing slash on purpose


def test_documents_returns_the_list(http):
    http.response = FakeResponse([{"doc_id": "x", "source": "a.pdf", "chunks": 2}])
    assert client().documents()[0]["source"] == "a.pdf"
    assert http.calls[0]["url"] == "http://api:9000/documents"
    assert http.calls[0]["method"] == "GET"


def test_health(http):
    http.response = FakeResponse({"status": "ok"})
    assert client().health() == {"status": "ok"}


def test_upload_sends_the_file_with_its_name(http):
    http.response = FakeResponse({"status": "ingested"})
    client().upload("worksheet.pdf", b"%PDF-1.4 data")
    call = http.calls[0]
    assert call["method"] == "POST" and call["url"].endswith("/documents")
    assert call["files"]["file"] == ("worksheet.pdf", b"%PDF-1.4 data", "application/pdf")
    assert call["params"] is None
    assert call["timeout"] >= 600  # uploads can be slow


def test_upload_force_sets_the_query_parameter(http):
    http.response = FakeResponse({"status": "replaced"})
    client().upload("a.pdf", b"x", force=True)
    assert http.calls[0]["params"] == {"force": "true"}


def test_ask_omits_doc_ids_when_not_given(http):
    http.response = FakeResponse({"answer": "hi"})
    client().ask("What is the Isp?")
    assert http.calls[0]["json"] == {"question": "What is the Isp?"}


def test_ask_includes_doc_ids_when_given(http):
    http.response = FakeResponse({"answer": "hi"})
    client().ask("q", doc_ids=["a" * 16])
    assert http.calls[0]["json"] == {"question": "q", "doc_ids": ["a" * 16]}


def test_empty_doc_ids_means_all_documents(http):
    http.response = FakeResponse({"answer": "hi"})
    client().ask("q", doc_ids=[])
    assert "doc_ids" not in http.calls[0]["json"]


def test_delete_handles_empty_204_response(http):
    http.response = FakeResponse(None, status=204)
    assert client().delete("a" * 16) is None
    assert http.calls[0]["method"] == "DELETE"


def test_error_message_comes_from_detail(http):
    http.response = FakeResponse({"detail": "Not a PDF: notes.txt"}, status=422)
    with pytest.raises(ApiError, match="Not a PDF") as exc:
        client().upload("notes.txt", b"x")
    assert exc.value.status == 422


def test_validation_errors_are_joined(http):
    http.response = FakeResponse(
        {"detail": [{"msg": "String should have at least 1 character"}, {"msg": "second"}]},
        status=422,
    )
    with pytest.raises(ApiError, match="at least 1 character; second"):
        client().ask("q")


def test_non_json_error_falls_back_to_body_text(http):
    http.response = FakeResponse(None, status=500, text="Internal Server Error")
    with pytest.raises(ApiError, match="Internal Server Error"):
        client().documents()


def test_connection_error_says_to_start_the_server(http):
    http.response = requests.ConnectionError("refused")
    with pytest.raises(ApiError, match="Is the server running"):
        client().health()


def test_timeout_is_reported(http):
    http.response = requests.Timeout("slow")
    with pytest.raises(ApiError, match="didn't answer"):
        client().ask("q")