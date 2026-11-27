import hashlib
import json
import math
import re
from typing import Sequence

_TOKEN = re.compile(r"\w+", re.UNICODE)
_DIACRITICS = re.compile("[\u0610-\u061a\u064b-\u065f\u0670\u0640]")
_SENTENCE = re.compile(r"(?<=[.!?؟])\s+|\n+")
_BLOCK = re.compile(r"\[(\d+)\] \(source: (.+?)(?:, page (\d+))?\)\n(.*)", re.DOTALL)

STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "do", "does", "did", "of", "to", "in", "on", "at",
    "for", "and", "or", "what", "which", "who", "how", "when", "where", "why", "many", "much", "get",
    "with", "by", "from", "that", "this", "it", "its", "as", "per", "may", "can", "s", "me", "my",
    "في", "من", "على", "الى", "إلى", "عن", "ما", "ماذا", "هل", "كم", "هو", "هي", "هذا", "هذه", "ان",
    "أن", "او", "أو", "و", "مع", "كان", "ذلك", "التي", "الذي", "لا", "متى", "اين", "أين", "كيف",
}


def normalize_token(token: str) -> str:
    token = _DIACRITICS.sub("", token.lower())
    token = token.replace("أ", "ا").replace("إ", "ا").replace("آ", "ا").replace("ى", "ي").replace("ة", "ه")
    if token.startswith("ال") and len(token) > 4:
        token = token[2:]
    if token.isascii() and len(token) > 4:
        for suffix in ("ing", "ly", "ed"):
            if token.endswith(suffix) and len(token) - len(suffix) >= 3:
                token = token[: -len(suffix)]
                break
    if token.isascii() and len(token) > 3 and token.endswith("s") and not token.endswith("ss"):
        token = token[:-1]
    return token


def content_tokens(text: str) -> list[str]:
    tokens = []
    for raw in _TOKEN.findall(text):
        if raw in STOPWORDS or raw.lower() in STOPWORDS:
            continue
        token = normalize_token(raw)
        if (len(token) >= 2 or token.isdigit()) and token not in STOPWORDS:
            tokens.append(token)
    return tokens


class HashingEmbedder:
    def __init__(self, dim: int = 512) -> None:
        self._dim = dim

    def _vector(self, text: str) -> list[float]:
        vec = [0.0] * self._dim
        for token in content_tokens(text):
            index = int(hashlib.md5(token.encode("utf-8")).hexdigest(), 16) % (self._dim - 1)
            vec[index] += 1.0
        norm = math.sqrt(sum(v * v for v in vec))
        if norm == 0:
            vec[self._dim - 1] = 1.0
            return vec
        return [v / norm for v in vec]

    def embed_passages(self, texts: Sequence[str]) -> list[list[float]]:
        return [self._vector(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vector(text)


class ExtractiveLLM:
    def complete(self, messages, *, json_mode: bool = False, temperature: float | None = None) -> str:
        system = messages[0][1]
        user = messages[-1][1]
        if "TASK=condense_question" in system:
            return self._condense(user)
        if "TASK=rag_answer" in system:
            return json.dumps(self._answer(system, user), ensure_ascii=False)
        raise ValueError("unsupported task for ExtractiveLLM")

    @staticmethod
    def _condense(user: str) -> str:
        previous = re.findall(r"^User: (.+)$", user, re.MULTILINE)
        follow_up = user.rsplit("Follow-up question:", 1)[-1].strip()
        return f"{previous[-1]} {follow_up}" if previous else follow_up

    @staticmethod
    def _parse(user: str) -> tuple[list[dict], str]:
        context, _, question = user.partition("\n\nQuestion:")
        context = context.removeprefix("Context:\n")
        blocks = []
        for raw in re.split(r"\n\n(?=\[\d+\] \(source: )", context):
            match = _BLOCK.match(raw)
            if match:
                blocks.append(
                    {"id": int(match.group(1)), "source": match.group(2), "text": match.group(4).strip()}
                )
        return blocks, question.strip()

    def _answer(self, system: str, user: str) -> dict:
        arabic = "Write the answer in Arabic" in system
        blocks, question = self._parse(user)
        q_tokens = set(content_tokens(question))
        by_source: dict[str, list[tuple[int, int, int, str, set[str]]]] = {}
        for block in blocks:
            for order, sentence in enumerate(s.strip() for s in _SENTENCE.split(block["text"])):
                if not sentence:
                    continue
                tokens = set(content_tokens(sentence))
                overlap = len(q_tokens & tokens)
                if overlap:
                    by_source.setdefault(block["source"], []).append(
                        (overlap, block["id"], order, sentence, tokens)
                    )
        chosen: list[tuple[int, int, str, str, set[str]]] = []
        needed = 2 if len(q_tokens) > 1 else 1
        global_best = max((item[0] for items in by_source.values() for item in items), default=0)
        for source, items in by_source.items():
            best = max(item[0] for item in items)
            if best < max(needed, math.ceil(0.5 * global_best)):
                continue
            floor = max(needed, math.ceil(0.6 * best))
            for overlap, block_id, order, sentence, tokens in items:
                if overlap >= floor:
                    chosen.append((block_id, order, sentence, source, tokens))
        if not chosen:
            text = "لم أجد هذه المعلومة في المستندات." if arabic else "The documents do not contain this information."
            return {"answer": text, "citations": [], "abstained": True, "conflict": False}
        chosen.sort(key=lambda item: (item[0], item[1]))
        seen: set[str] = set()
        unique = []
        for item in chosen:
            if item[2] not in seen:
                seen.add(item[2])
                unique.append(item)
        unique = unique[:4]
        conflict = self._conflict(unique)
        body = " ".join(f"{sentence} [{block_id}]" for block_id, _, sentence, _, _ in unique)
        prefix = ""
        if conflict:
            prefix = "المستندات متعارضة: " if arabic else "The documents disagree: "
        elif arabic:
            prefix = "بحسب المستندات: "
        return {
            "answer": prefix + body,
            "citations": sorted({item[0] for item in unique}),
            "abstained": False,
            "conflict": conflict,
        }

    @staticmethod
    def _conflict(items) -> bool:
        for i, first in enumerate(items):
            for second in items[i + 1 :]:
                if first[3] == second[3]:
                    continue
                union = first[4] | second[4]
                if not union:
                    continue
                similarity = len(first[4] & second[4]) / len(union)
                digits_a = {t for t in first[4] if t.isdigit()}
                digits_b = {t for t in second[4] if t.isdigit()}
                if similarity >= 0.6 and digits_a != digits_b:
                    return True
        return False
