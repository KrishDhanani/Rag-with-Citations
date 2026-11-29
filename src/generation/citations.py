"""Structural citation checks shared by generation and verification."""
import re
import unicodedata


# Paragraph IDs such as "[1]:p13", "[1:p13]" or "[1] : p13" are internal
# evidence handles. In answer text they only mean "source [1]".
PARAGRAPH_REF = r"\[(\d+)\s*(?::\s*p\d+\s*\]|\]\s*:\s*p\d+)"


def normalize_citations(answer):
    answer = re.sub(PARAGRAPH_REF, r"[\1]", answer)
    return re.sub(
        r"\[([0-9]+(?:\s*,\s*[0-9]+)+)\]",
        lambda match: " ".join(f"[{number.strip()}]" for number in match[1].split(",")),
        answer,
    )


def citation_ids(answer):
    return list(dict.fromkeys(re.findall(r"\[[0-9]+\]", answer)))


def parse_passages(context):
    # Production headers are explicit. The fallback also supports plain tagged
    # passages used by callers of LLMClient without RetrievalEngine.
    pattern = r"(?m)^(\[\d+\]) Source:[^\n]*\n"
    matches = list(re.finditer(pattern, context))
    if not matches:
        matches = list(re.finditer(r"(?m)^(\[\d+\])[ \t]*", context))
    passages = {}
    for index, match in enumerate(matches):
        end = matches[index + 1].start() if index + 1 < len(matches) else len(context)
        label = match[1]
        if label in passages:
            return {}  # Ambiguous source identifiers cannot be verified.
        passages[label] = context[match.end():end].strip()
    return passages


def evidence_options(passages):
    """Give original paragraphs stable IDs so the model never retypes quotes."""
    options = {}
    for label, passage in passages.items():
        for index, paragraph in enumerate(re.split(r"\n\s*\n", passage), 1):
            quote = paragraph.strip()
            if quote:
                options[f"{label}:p{index}"] = {"citation_id": label, "quote": quote}
    return options


def resolve_evidence(verdict, options):
    if not isinstance(verdict, dict) or "evidence_ids" not in verdict:
        return verdict
    ids = verdict["evidence_ids"]
    if (not isinstance(ids, list) or not ids
            or any(not isinstance(key, str) or key not in options for key in ids)):
        return {}
    evidence = [options[key] for key in dict.fromkeys(ids)]
    answer = verdict.get("answer")
    if not isinstance(answer, str):
        return {}
    # Models sometimes put paragraph IDs inline as [2:p3] or [2]:p3.
    # Accept only aliases for selected, real evidence; unknown IDs stay invalid.
    selected = set(ids)
    invalid = False
    def paragraph_label(match):
        nonlocal invalid
        key = f"[{match[1]}]:p{match[2] or match[3]}"
        if key not in selected:
            invalid = True
            return match[0]
        return options[key]["citation_id"]
    paragraph_ref = r"\[\d+(?::p\d+\]|\]:p\d+)"
    # Separators in a list of evidence IDs are citation syntax, not answer prose.
    answer = re.sub(r"(" + paragraph_ref + r")\s*[,;]\s*(?=" + paragraph_ref + r")",
                    r"\1 ", answer)
    answer = re.sub(r"\[(\d+)(?::p(\d+)\]|\]:p(\d+))", paragraph_label, answer)
    if invalid:
        return {}
    # Citation-to-page mapping comes from source paragraph IDs, not model memory.
    answer = re.sub(r"\s+([.,;:!?])", r"\1", re.sub(r"\[[0-9]+\]", "", normalize_citations(answer)))
    answer = " ".join(answer.split())
    labels = list(dict.fromkeys(item["citation_id"] for item in evidence))
    punctuation = answer[-1] if answer[-1:] in (".", "!", "?") else ""
    body = answer[:-1].rstrip() if punctuation else answer
    return {**verdict, "answer": f"{body} {' '.join(labels)}{punctuation}", "evidence": evidence}


MIN_QUOTE_WORDS = 4


_UNITS = {w: i for i, w in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen "
    "fourteen fifteen sixteen seventeen eighteen nineteen".split())}
_TENS = {w: 10 * i for i, w in enumerate(
    "_ _ twenty thirty forty fifty sixty seventy eighty ninety".split()) if w != "_"}
_SCALES = {"hundred": 100, "thousand": 1000}


def _numbers_to_digits(words):
    """Write spelled-out numbers as digits: 'seven hundred and thirteen' -> '713',
    'twenty one' -> '21'. Separate numbers stay separate ('one two' -> '1 2');
    other words are unchanged."""
    out, i = [], 0
    while i < len(words):
        if words[i] not in _UNITS and words[i] not in _TENS:
            out.append(words[i])
            i += 1
            continue
        total, current, prev, j = 0, 0, None, i
        while j < len(words):
            w = words[j]
            if w in _UNITS and prev in (None, "scale", "and") or (
                    w in _UNITS and prev == "tens" and _UNITS[w] < 10):
                current += _UNITS[w]
                prev = "unit"
            elif w in _TENS and prev in (None, "scale", "and"):
                current += _TENS[w]
                prev = "tens"
            elif w in _SCALES and prev in ("unit", "tens"):
                current = current * _SCALES[w] if w == "hundred" else current
                if w == "thousand":
                    total, current = total + current * 1000, 0
                prev = "scale"
            elif (w == "and" and prev == "scale" and j + 1 < len(words)
                  and (words[j + 1] in _UNITS or words[j + 1] in _TENS)):
                prev = "and"
            else:
                break
            j += 1
        out.append(str(total + current))
        i = j
    return out


def _loose(text):
    """Text for quote matching: same words in the same order, ignoring case,
    punctuation, curly vs straight quotes, hyphens split across PDF lines, and
    whether numbers are written as words or digits."""
    text = unicodedata.normalize("NFKC", text).replace("\u00ad", "")
    text = re.sub(r"(\w)-\s+(\w)", r"\1\2", text)   # "Sorcer- er's" -> "Sorcerer's"
    text = re.sub(r"(?<=[a-z])-(?=[a-z])", " ", text.lower())  # "twenty-one" -> "twenty one"
    text = re.sub(r"[^\w\s]", "", text)
    return " ".join(_numbers_to_digits(text.split()))


MAX_GAP_WORDS = 5
NEGATIONS = {"not", "no", "never", "nor", "none", "nothing", "nobody", "cannot",
             "dont", "doesnt", "didnt", "isnt", "wasnt", "arent", "werent", "cant",
             "couldnt", "wont", "wouldnt", "shouldnt", "hasnt", "havent", "hadnt"}


def quote_in_passage(quote, passage):
    """True if the quote's words appear in the passage in the same order, either
    continuously or with one short interruption (e.g. a dialogue tag such as
    'she whispered'). The skipped words may not include a negation."""
    q, p = _loose(quote).split(), _loose(passage).split()
    if not q:
        return False
    if f" {' '.join(q)} " in f" {' '.join(p)} ":
        return True
    for start in range(len(p) - len(q) + 1):
        if p[start] != q[0]:
            continue
        for split in range(1, len(q)):          # q[:split] + gap + q[split:]
            head, tail = q[:split], q[split:]
            if p[start:start + split] != head:
                break
            after = start + split
            for gap in range(1, MAX_GAP_WORDS + 1):
                skipped = p[after:after + gap]
                if NEGATIONS.intersection(skipped):
                    break
                if p[after + gap:after + gap + len(tail)] == tail:
                    return True
    return False


def grounded_draft(draft, passages):
    """Accept the first answer without a verifier call when it is already grounded.

    Every evidence quote must appear in its own cited passage (same words in the
    same order, allowing one short interruption such as a dialogue tag;
    punctuation and letter case are ignored), be at least
    MIN_QUOTE_WORDS words long, and every citation in the answer must have such a
    quote. The answer text itself is never changed; missing [n] labels are added
    from the evidence. Returns the labelled answer, or None to fall back to the
    LLM verifier.
    """
    if not isinstance(draft, dict) or draft.get("status") != "answered":
        return None
    answer, evidence = draft.get("answer"), draft.get("evidence")
    if not isinstance(answer, str) or not answer.strip():
        return None
    if not isinstance(evidence, list) or not evidence:
        return None
    grounded = []
    for item in evidence:
        if not isinstance(item, dict):
            return None
        label, quote = item.get("citation_id"), item.get("quote")
        if not isinstance(label, str) or label not in passages or not isinstance(quote, str):
            return None
        if len(quote.split()) < MIN_QUOTE_WORDS:
            return None
        if not quote_in_passage(quote, passages[label]):
            return None
        grounded.append(label)
    grounded = list(dict.fromkeys(grounded))
    answer = normalize_citations(answer).strip()
    labels = citation_ids(answer)
    if labels:
        return answer if set(labels) == set(grounded) else None
    punctuation = answer[-1] if answer[-1:] in (".", "!", "?") else ""
    body = answer[:-1].rstrip() if punctuation else answer
    return f"{body} {' '.join(grounded)}{punctuation}"


def verified_answer(draft, verdict, passages):
    """Accept citation repairs only, backed by literal quotes from cited sources.

    Quote membership is structural grounding; the verifier must still judge
    whether each quote actually entails the corresponding answer claim.
    """
    if not isinstance(verdict, dict) or verdict.get("supported") is not True:
        return None
    answer = verdict.get("answer")
    evidence = verdict.get("evidence")
    if not isinstance(answer, str) or not answer.strip() or not isinstance(evidence, list):
        return None
    answer = normalize_citations(answer)
    def strip_labels(text):
        text = " ".join(re.sub(r"\[[0-9]+\]", "", text).split())
        return re.sub(r"\s+([.,;:!?])", r"\1", text)
    if strip_labels(answer) != strip_labels(normalize_citations(draft)):
        return None
    labels = citation_ids(answer)
    if not labels:
        # Models sometimes return the correct answer and evidence map but omit
        # inline tags. Build tags from that map, then validate every quote below.
        mapped = [item.get("citation_id") for item in evidence if isinstance(item, dict)]
        if not mapped or any(not isinstance(label, str) for label in mapped):
            return None
        labels = list(dict.fromkeys(mapped))
        punctuation = answer[-1] if answer[-1:] in (".", "!", "?") else ""
        body = answer[:-1].rstrip() if punctuation else answer.rstrip()
        answer = f"{body} {' '.join(labels)}{punctuation}"
    if not labels or any(label not in passages for label in labels):
        return None
    grounded = set()
    for item in evidence:
        if not isinstance(item, dict):
            return None
        label, quote = item.get("citation_id"), item.get("quote")
        if not isinstance(label, str) or label not in labels or not isinstance(quote, str):
            return None
        quote = " ".join(quote.split())
        if not quote or quote not in " ".join(passages[label].split()):
            return None
        grounded.add(label)
    return answer.strip() if grounded == set(labels) else None