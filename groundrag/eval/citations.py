"""Citation recall and precision with an NLI model, following ALCE (Gao et al., EMNLP 2023).

For each answer statement s with cited passages C:
  * citation recall: s counts as supported if the concatenation of C entails s
    (a statement with no citation is unsupported).
  * citation precision: a citation c is irrelevant if c alone does not entail s and the remaining
    citations still entail s. Citations of an unsupported statement are all counted as imprecise.
Both scores are computed per answer and macro-averaged over answers, as in the ALCE reference code.
"""
from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

from ..generate import Statement

Entails = Callable[[str, str], bool]  # (premise, hypothesis) -> entailed?


@dataclass
class CitationScore:
    recall: float
    precision: float
    n_statements: int
    n_citations: int


def score_answer(statements: Sequence[Statement], passages: Sequence[str], entails: Entails) -> CitationScore:
    if not statements:
        return CitationScore(0.0, 0.0, 0, 0)
    supported = 0
    precise = 0
    total_cites = 0
    for st in statements:
        refs = st.citations
        total_cites += len(refs)
        joint = bool(refs) and entails("\n".join(passages[r - 1] for r in refs), st.text)
        supported += joint
        if joint and len(refs) > 1:
            for r in refs:
                if entails(passages[r - 1], st.text):
                    precise += 1
                    continue
                rest = [x for x in refs if x != r]
                if not entails("\n".join(passages[x - 1] for x in rest), st.text):
                    precise += 1  # needed jointly with the others
        else:
            precise += int(joint) * len(refs)
    return CitationScore(supported / len(statements), precise / total_cites if total_cites else 0.0,
                         len(statements), total_cites)


class NLIEntailment:
    """Cross-encoder NLI classifier; entailed if the entailment class has the highest probability."""

    def __init__(self, name: str = "cross-encoder/nli-deberta-v3-base", device: str | None = None):
        from sentence_transformers import CrossEncoder

        from ..models import pick_device
        self.model = CrossEncoder(name, device=pick_device(device), max_length=512)
        labels = {v.lower(): int(k) for k, v in self.model.config.id2label.items()}
        self.entail_idx = labels["entailment"]
        self._cache: dict[tuple[str, str], bool] = {}

    def __call__(self, premise: str, hypothesis: str) -> bool:
        key = (premise, hypothesis)
        if key not in self._cache:
            logits = self.model.predict([(premise, hypothesis)], show_progress_bar=False)[0]
            self._cache[key] = int(logits.argmax()) == self.entail_idx
        return self._cache[key]
