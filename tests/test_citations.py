import httpx

from groundrag.config import Settings
from groundrag.eval.citations import score_answer
from groundrag.generate import ABSTAIN, LLMClient, Statement, build_prompt, is_abstention, parse_citations

P = ["Index funds have low fees.", "Bonds pay fixed coupons.", "The sky is blue."]


def fake_entails(premise: str, hypothesis: str) -> bool:
    """Entailed iff every content word of the hypothesis appears in the premise."""
    words = [w.strip(".").lower() for w in hypothesis.split() if len(w) > 3]
    return all(w in premise.lower() for w in words)


def test_parse_citations_per_sentence():
    sts = parse_citations("Index funds have low fees [1]. Bonds pay fixed coupons [2][2][7].", 3)
    assert [(s.text, s.citations) for s in sts] == [
        ("Index funds have low fees.", [1]),
        ("Bonds pay fixed coupons.", [2]),   # duplicate dropped, out-of-range [7] dropped
    ]


def test_parse_citations_attaches_trailing_marker_line():
    sts = parse_citations("Bonds pay fixed coupons.\n[2]", 3)
    assert [(s.text, s.citations) for s in sts] == [("Bonds pay fixed coupons.", [2])]


def test_abstention_detected():
    assert is_abstention(ABSTAIN) and not is_abstention("Bonds pay coupons [2].")


def test_prompt_numbers_sources():
    msgs = build_prompt("q?", ["alpha", "beta"])
    assert "[1] alpha" in msgs[-1]["content"] and "[2] beta" in msgs[-1]["content"]


def test_perfect_citations():
    sts = [Statement("Index funds have low fees.", [1]), Statement("Bonds pay fixed coupons.", [2])]
    s = score_answer(sts, P, fake_entails)
    assert (s.recall, s.precision) == (1.0, 1.0)


def test_uncited_and_wrongly_cited_statements():
    sts = [Statement("Index funds have low fees.", []), Statement("Bonds pay fixed coupons.", [3])]
    s = score_answer(sts, P, fake_entails)
    assert s.recall == 0.0 and s.precision == 0.0 and s.n_citations == 1


def test_redundant_citation_lowers_precision_only():
    # [1][3]: passage 1 supports it alone, 3 is irrelevant -> recall 1, precision 1/2
    s = score_answer([Statement("Index funds have low fees.", [1, 3])], P, fake_entails)
    assert s.recall == 1.0 and s.precision == 0.5


def test_jointly_needed_citations_are_both_precise():
    passages = ["Index funds have", "low fees."]
    s = score_answer([Statement("Index funds have low fees.", [1, 2])], passages, fake_entails)
    assert s.recall == 1.0 and s.precision == 1.0


def test_llm_client_parses_openai_response():
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path.endswith("/chat/completions")
        return httpx.Response(200, json={"choices": [{"message": {"content": "Bonds pay fixed coupons [2]."}}],
                                         "usage": {"completion_tokens": 7}})

    client = LLMClient(Settings(llm_base_url="http://llm/v1"), httpx.Client(transport=httpx.MockTransport(handler)))
    g = client.answer("What do bonds pay?", P)
    assert not g.abstained and g.statements[0].citations == [2] and g.usage["completion_tokens"] == 7


def test_parse_leading_markers_belong_to_their_sentence():
    ans = "[1] Losses can be carried forward. [2] An LLC should keep a separate account."
    sts = parse_citations(ans, 3)
    assert [(s.text, s.citations) for s in sts] == [
        ("Losses can be carried forward.", [1]),
        ("An LLC should keep a separate account.", [2]),
    ]


def test_parse_marker_only_answer_has_no_statements():
    assert parse_citations("[1] [3] [4]", 5) == []
