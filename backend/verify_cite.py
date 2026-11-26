import json
import re

# ---------- config (module-level globals) ----------
MIN_QUOTE_WORDS = 4      # a shorter quote proves nothing ("studies show", "12%")

# Tavily snippets contain "[...]" gaps, so a quote may be several fragments.
ELLIPSIS_RE = re.compile(r"\[\s*\.\.\.\s*\]|\.\.\.|\u2026")
NUMBER_RE = re.compile(r"(?<![\w.])\d+(?:\.\d+)?%?")


def normalize(s):
    s = s.lower()
    s = s.replace("\u2018", "'").replace("\u2019", "'")
    s = s.replace("\u201c", '"').replace("\u201d", '"')
    s = s.replace("\u2013", "-").replace("\u2014", "-")
    s = re.sub(r"(?<=\d),(?=\d{3})", "", s)                    # 1,500 -> 1500
    s = re.sub(r"\s*(%|percent\b|per cent\b)", "%", s)         # "N percent" -> "N%"
    s = re.sub(r"\s+", " ", s).strip()
    return s


def norm_url(url):
    return url.strip().split("#")[0].rstrip("/").lower()


def build_sources(rows):
    # rows: (tool, args_json, result) from tool_calls. Returns {normalized_url: normalized_text},
    # so a quote can be checked against the page it claims to come from, not the whole debate.
    parts = {}
    for tool, args, result in rows:
        if tool == "fetch_page":
            try:
                url = json.loads(args).get("url", "")
            except (ValueError, AttributeError):
                continue
            parts.setdefault(norm_url(url), []).append(result)
        elif tool == "search_web":
            # search_web output: "n. title\n   url\n   snippet"
            for chunk in re.split(r"(?m)^\d+\. ", result)[1:]:
                lines = chunk.split("\n")
                if len(lines) < 2:
                    continue
                url = norm_url(lines[1])
                parts.setdefault(url, []).append(lines[0] + " " + " ".join(lines[2:]))
    return {u: normalize(" ".join(t)) for u, t in parts.items()}


def split_fragments(quote):
    frags = [normalize(p).strip(" \"'.,;:") for p in ELLIPSIS_RE.split(quote)]
    return [f for f in frags if f]


def verify_citation(c, sources):
    # Returns (ok, reason). The quote must appear in the text of the URL it cites.
    text = sources.get(norm_url(c["url"]))
    if text is None:
        return False, "that URL was never retrieved"
    frags = split_fragments(c["quote"])
    if sum(len(f.split()) for f in frags) < MIN_QUOTE_WORDS:
        return False, "quote too short to verify"
    pos = 0
    for f in frags:                       # fragments must appear in order
        i = text.find(f, pos)
        if i < 0:
            return False, "quote not found in that page's text"
        pos = i + len(f)
    return True, ""


def extract_numbers(text):
    # Percentages and numbers with 2+ digits (years included). Single digits are
    # usually structure ("3 reasons"), not facts.
    out = []
    for tok in NUMBER_RE.findall(normalize(text)):
        if "%" in tok or len(re.sub(r"\D", "", tok)) >= 2:
            if tok not in out:
                out.append(tok)
    return out


def find_unsupported_numbers(reply, sources, extra_text=""):
    # A figure is supported if it appears in any retrieved text or in the opponent's own messages.
    pool = normalize(" ".join(sources.values()) + " " + extra_text)
    bad = []
    for tok in extract_numbers(reply):
        if not re.search(r"(?<![\d.])" + re.escape(tok) + r"(?!\d|\.\d)", pool):
            bad.append(tok)
    return bad

# ---------- names and citation use ----------
CAP_RUN_RE = re.compile(r"[A-Z][A-Za-z0-9'’.-]*(?:\s+[A-Z][A-Za-z0-9'’.-]*)*")
SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")
WORD_RE = re.compile(r"[a-z0-9]+")

# Words that are capitalized only because they start a sentence.
STARTERS = {
    "the", "a", "an", "this", "that", "these", "those", "in", "on", "at", "for", "and", "but",
    "so", "yet", "or", "if", "when", "while", "even", "your", "you", "their", "our", "it", "its",
    "they", "we", "he", "she", "i", "as", "by", "with", "without", "there", "here", "then",
    "also", "instead", "meanwhile", "however", "moreover", "still", "because", "since", "after",
    "before", "why", "what", "how", "who", "which", "no", "not", "one", "most", "many", "some",
    "such", "both", "each", "every", "any", "all", "more", "less", "recent", "research", "studies",
}
STOP_WORDS = STARTERS | {
    "of", "to", "is", "are", "was", "were", "be", "been", "from", "into", "than", "about", "can",
    "will", "would", "should", "could", "may", "might", "has", "have", "had", "do", "does", "did",
    "very", "just", "only", "over", "under", "between", "through", "during", "against",
}
IGNORED_NAMES = {
    "monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday", "january",
    "february", "march", "april", "may", "june", "july", "august", "september", "october",
    "november", "december",
    "i", "im", "ill", "ive", "id",          # the pronoun, however it is contracted
}


def tokens(text):
    return WORD_RE.findall(normalize(text).replace("'", ""))


def find_unsupported_names(reply, pool_text):
    # Heuristic: every capitalized word (not just a sentence opener) in the reply must appear
    # somewhere in pool_text, which should be the text of the CITED pages plus the opponent's
    # messages and the topic. Catches a named study, company or place the sources never mention.
    pool = set(tokens(pool_text))
    bad = []
    for sentence in SENTENCE_SPLIT_RE.split(reply):
        for m in CAP_RUN_RE.finditer(sentence):
            words = m.group(0).split()
            if m.start() == 0 or sentence[:m.start()].strip(" \"'(“") == "":
                while words and words[0].lower().strip(".'’") in STARTERS:
                    words = words[1:]
                if len(words) == 1 and m.start() == 0 and m.group(0) == words[0]:
                    continue                      # a lone sentence-opening word
            for w in words:
                toks = [t for t in tokens(w.strip(".-")) if t not in IGNORED_NAMES]
                if toks and not all(t in pool for t in toks) and w not in bad:
                    bad.append(w)
    return bad


def content_words(text):
    return {t for t in tokens(text) if len(t) >= 4 and t not in STOP_WORDS}


MIN_SHARED_WORDS = 2


def citation_used(reply, quote):
    # The cited quote must share at least two content words with the reply. A real citation is
    # about the claim being made; one that shares nothing was attached to an unrelated sentence.
    return len(content_words(reply) & content_words(quote)) >= MIN_SHARED_WORDS