from bankbot.rag.retriever import HybridRetriever
from bankbot.rag.text import strip_diacritics, tokenize


def test_every_kb_file_produces_sections(chunks):
    assert len(chunks) >= 20
    assert len({c.chunk_id for c in chunks}) == len(chunks)
    assert all(c.text and c.section for c in chunks)


def test_tokenizer_adds_unaccented_tokens():
    toks = tokenize("Phí chuyển tiền")
    assert {"phí", "phi", "chuyển", "chuyen"} <= set(toks)
    assert strip_diacritics("Đường") == "Duong"


def test_bm25_finds_obvious_sections(retriever):
    assert retriever.search("phí thường niên thẻ gold")[0].chunk.chunk_id == "the_tin_dung#0"
    assert retriever.search("rút tiết kiệm trước hạn")[0].chunk.chunk_id == "lai_suat_tiet_kiem#2"


def test_bm25_works_without_diacritics(retriever):
    assert retriever.search("phi thuong nien the gold")[0].chunk.chunk_id == "the_tin_dung#0"


def test_empty_query_returns_nothing(retriever):
    assert retriever.search("???") == []


def test_hybrid_rrf_combines_rankings(retriever):
    class Reverse:
        def search(self, q, k=3):
            return list(reversed(retriever.search(q, k=k)))

    hybrid = HybridRetriever([retriever, Reverse()])
    hits = hybrid.search("phí chuyển tiền quốc tế", k=3)
    assert len(hits) == 3 and len({h.chunk.chunk_id for h in hits}) == 3


def test_doc_tool_returns_sources(registry):
    res = registry.execute("tra_cuu_tai_lieu", {"cau_hoi": "phí rút tiền mặt thẻ tín dụng"})
    assert res.ok and res.data["ket_qua"][0]["nguon"] == "the_tin_dung#2"
