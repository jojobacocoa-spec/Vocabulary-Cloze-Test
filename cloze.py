import streamlit as st
from docx import Document
import nltk
from nltk import pos_tag, word_tokenize
from nltk.corpus import stopwords
from collections import Counter
import random
import re
import json
import datetime
import base64
import io

# ─────────────────────────────────────────────
#  NLTK 데이터 다운로드
# ─────────────────────────────────────────────
for resource, pkg in [
    ("tokenizers/punkt",                      "punkt"),
    ("tokenizers/punkt_tab",                  "punkt_tab"),
    ("taggers/averaged_perceptron_tagger",     "averaged_perceptron_tagger"),
    ("taggers/averaged_perceptron_tagger_eng", "averaged_perceptron_tagger_eng"),
    ("corpora/stopwords",                      "stopwords"),
]:
    try:
        nltk.data.find(resource)
    except LookupError:
        nltk.download(pkg, quiet=True)

# ─────────────────────────────────────────────
#  POS 그룹 정의
# ─────────────────────────────────────────────
POS_GROUPS = {
    "동사":   {"VB", "VBD", "VBG", "VBN", "VBP", "VBZ"},
    "명사":   {"NN", "NNS", "NNP", "NNPS"},
    "형용사": {"JJ", "JJR", "JJS"},
    "부사":   {"RB", "RBR", "RBS"},
}
CONTENT_POS = POS_GROUPS["명사"] | POS_GROUPS["동사"] | POS_GROUPS["형용사"]

TOKEN_CANDIDATE_RE = re.compile(r"[A-Za-z0-9\uac00-\ud7a3]+")

DIFFICULTY_PRESETS = {"쉬움": 20, "보통": 35, "어려움": 50}

# ─────────────────────────────────────────────
#  유틸리티 함수
# ─────────────────────────────────────────────
def is_candidate_token(tok: str) -> bool:
    return bool(TOKEN_CANDIDATE_RE.search(tok))

def assemble_tokens(tokens):
    out = ""
    for i, t in enumerate(tokens):
        if i == 0:
            out += t
            continue
        if re.fullmatch(r"[^\w\s]", t):
            out += t
        else:
            out += " " + t
    return out

def get_stop_words():
    try:
        sw = set(stopwords.words("english"))
    except Exception:
        sw = set()
    extras = {"the","a","an","is","are","was","were","be","been","being",
              "have","has","had","do","does","did","will","would","could",
              "should","may","might","shall","can","not","this","that","these",
              "those","it","its","they","them","their","we","our","you","your",
              "he","she","his","her","i","my","me","us","in","on","at","to",
              "of","for","with","by","from","as","into","about","through",
              "after","before","between","under","over","also","just","than",
              "then","so","but","and","or","if","when","where","which","who"}
    return sw | extras

# ─────────────────────────────────────────────
#  POS 그룹에 전치사 추가
# ─────────────────────────────────────────────
POS_GROUPS["전치사"] = {"IN", "TO"}

# ─────────────────────────────────────────────
#  학술 어휘 목록 (Academic Word List 핵심 600개 발췌)
# ─────────────────────────────────────────────
ACADEMIC_WORDS = {
    "abstract","academic","access","achieve","acquire","adapt","adequate","adjacent",
    "adjust","administrate","adult","affect","aggregate","aid","allocate","alter",
    "ambiguous","amend","analyze","annual","anticipate","apparent","appendix","appreciate",
    "approach","appropriate","approximate","arbitrary","assess","assign","assist","assume",
    "assure","attach","attain","attribute","authority","benefit","bias","bond","brief",
    "capable","category","cease","challenge","chapter","circumstance","cite","clarify",
    "classic","coherent","coincide","collapse","colleagues","comment","commit","communicate",
    "community","complex","component","comprehensive","concentrate","concept","conclude",
    "conduct","confirm","conflict","conform","consent","considerable","constitute","context",
    "contract","contradict","controversy","converge","convince","cooperate","coordinate",
    "core","correspond","create","criteria","crucial","culture","deduce","define","demonstrate",
    "derive","design","detect","determine","deviate","differentiate","dimensions","diminish",
    "distinct","document","dominant","dynamic","economy","element","emphasize","empirical",
    "enable","enforce","enhance","enormous","ensure","environment","estimate","evaluate",
    "evident","evolve","exclude","expand","expose","external","facilitate","factor","feature",
    "focus","framework","function","fundamental","generate","global","grant","hypothesis",
    "identify","illustrate","implement","imply","impose","indicate","individual","infer",
    "infrastructure","interact","interpret","investigate","involve","issue","justify",
    "label","layer","legal","logic","maintain","major","method","migrate","minimize",
    "modify","monitor","motive","neutral","objective","obtain","occur","occur","option",
    "orient","participate","perceive","policy","potential","principle","proceed","process",
    "promote","propose","publish","pursue","rational","react","reject","rely","research",
    "resolve","respond","retain","reveal","significant","similar","source","specific",
    "structure","submit","substantial","sufficient","summarize","survive","sustain","theory",
    "transfer","transform","transmit","trend","ultimate","undergo","uniform","unique",
    "utilize","valid","variable","vary","verify","voluntary","whereas","widespread",
    # 추가 학술 어휘
    "acknowledge","advocate","analyze","categorize","challenge","clarify","cognitive",
    "communicate","component","comprehend","conclusion","construct","contribute","critical",
    "debate","domain","elaborate","ethical","evidence","explicit","formulate","generate",
    "implicit","inference","integrate","interact","paradigm","phenomenon","precede",
    "prerequisite","rationalize","reflect","reinforce","relevance","sequence","strategy",
    "synthesize","systematic","terminology","theoretical","undermine","universal",
}

# ─────────────────────────────────────────────
#  친숙도 낮은 어휘 (Low-Familiarity) 목록
#  — 일반 독자에게 낯선 단어들 (≈ 어렵고 의미 밀도 높음)
# ─────────────────────────────────────────────
LOW_FAMILIARITY_WORDS = {
    "aberrant","abhor","abstruse","acrimonious","adumbrate","affluent","aggrandize",
    "alacrity","ambivalent","ameliorate","anachronism","antithesis","apathy","arbitrary",
    "arcane","arduous","austere","axiom","benevolent","byzantine","cajole","callous",
    "candid","capitulate","catharsis","caustic","circumvent","clandestine","cognizant",
    "complacent","convoluted","covert","debilitating","denounce","depravity","desolate",
    "dichotomy","dilapidated","discern","discrepancy","disparate","dogmatic","dubious",
    "duplicity","egregious","elusive","emulate","endemic","ephemeral","equivocal",
    "esoteric","exemplify","exorbitant","explicit","facilitate","fallacious","fervent",
    "flagrant","formidable","frugal","futile","grandiose","gregarious","hapless",
    "hegemony","heresy","hypocritical","implicit","impudent","incessant","incognito",
    "incongruous","indigenous","indolent","inevitable","innocuous","insidious","integrity",
    "intrepid","irrevocable","languid","latent","ludicrous","malfeasance","malleable",
    "manifold","meticulous","mitigate","mundane","nefarious","nexus","nuance","obscure",
    "ostracize","paradox","parsimonious","pedantic","pejorative","perfidious","peripheral",
    "pernicious","pervasive","phenomena","placate","plausible","poignant","pragmatic",
    "precarious","proliferate","propensity","prudent","querulous","rancor","recalcitrant",
    "rectify","redundant","refute","reticent","rhetoric","rigorous","salient","scrutinize",
    "sedulous","solipsism","spurious","stagnate","stoic","subsist","subtle","superficial",
    "suppress","tacit","tenacious","tentative","trepidation","turbulent","ubiquitous",
    "unequivocal","vacuous","venerate","verbose","visceral","volatile","zealous",
}

# ─────────────────────────────────────────────
#  4가지 언어학적 기준 핵심어 선정 엔진
#  (이미지 기준: 어휘빈도·학술용어·구체성/친숙도/의미성·n-grams)
# ─────────────────────────────────────────────

def score_tokens_linguistic(full_text: str) -> dict:
    """
    각 토큰에 대해 4가지 언어학적 기준으로 점수를 계산.

    기준 1 (어휘 빈도): 정교한 텍스트일수록 핵심어의 전체 빈도는 낮고
                        등장 맥락(문단) 수도 적음 → 저빈도·협범위 어휘 높은 점수
    기준 2 (학술 용어): AWL 목록에 포함된 학술 어휘 → 높은 점수
    기준 3 (친숙도/의미성): Low-familiarity 목록에 포함된 낯선 어휘 → 높은 점수
    기준 4 (n-gram): bi/tri-gram 구성 요소로 자주 등장하는 어휘 → 높은 점수
    """
    tokens = word_tokenize(full_text)
    try:
        tagged = pos_tag(tokens)
    except Exception:
        tagged = [(t, "NN") for t in tokens]

    stop = get_stop_words()

    # ── 기준 1: 전체 빈도 & 맥락(문단) 수 ──
    freq_global = Counter()
    para_set = {}   # word → set of para indices
    try:
        paragraphs = nltk.sent_tokenize(full_text)
    except Exception:
        paragraphs = full_text.split("\n")

    for pi, para in enumerate(paragraphs):
        for t in word_tokenize(para.lower()):
            freq_global[t] += 1
            para_set.setdefault(t, set()).add(pi)

    total_paras = max(len(paragraphs), 1)

    # ── 기준 4: bi-gram / tri-gram 집합 ──
    tokens_lower = [t.lower() for t in tokens]
    bigrams  = set(zip(tokens_lower, tokens_lower[1:]))
    trigrams = set(zip(tokens_lower, tokens_lower[1:], tokens_lower[2:]))
    bigram_members  = {t for bg in bigrams  for t in bg}
    trigram_members = {t for tg in trigrams for t in tg}

    scores = {}
    for tok, tg in tagged:
        lower = tok.lower()
        if (not is_candidate_token(tok)
                or lower in stop
                or len(tok) < 3
                or tg not in CONTENT_POS):
            continue

        s = 0.0

        # 기준 1: 저빈도(=정교한 텍스트의 핵심어) → 빈도 낮을수록 점수 높음
        freq = freq_global.get(lower, 1)
        range_count = len(para_set.get(lower, {1}))
        # 전체에서 1~2번만 등장: +3점, 3~4번: +2점, 그 이상: +1점
        if freq <= 2:
            s += 3.0
        elif freq <= 4:
            s += 2.0
        else:
            s += 1.0
        # 맥락(문단) 수 적을수록: 협범위 = 특정 맥락에서만 쓰이는 전문어
        range_ratio = range_count / total_paras
        if range_ratio <= 0.2:
            s += 2.0
        elif range_ratio <= 0.4:
            s += 1.0

        # 기준 2: 학술 용어 → +4점
        if lower in ACADEMIC_WORDS:
            s += 4.0

        # 기준 3: 낮은 친숙도·의미 밀도 높은 어휘 → +3점
        if lower in LOW_FAMILIARITY_WORDS:
            s += 3.0

        # 기준 4: n-gram 구성 요소 → bi-gram +1, tri-gram +2
        if lower in bigram_members:
            s += 1.0
        if lower in trigram_members:
            s += 2.0

        # 길이 보너스: 8자 이상 긴 단어는 의미 밀도 높음
        if len(tok) >= 8:
            s += 1.0

        scores[lower] = max(scores.get(lower, 0), s)

    return scores


def extract_key_words(full_text: str, top_n: int = 40) -> set:
    """4가지 언어학적 기준 점수 상위 단어 집합 반환."""
    scores = score_tokens_linguistic(full_text)
    ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    return set(w for w, _ in ranked[:top_n])


def extract_key_words_ranked(full_text: str, top_n: int = 20) -> list:
    """(단어, 점수) 튜플 리스트 반환 — 사이드바·해설용."""
    scores = score_tokens_linguistic(full_text)
    ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    return ranked[:top_n]

# ─────────────────────────────────────────────
#  초중고·수능 수준 실제 연어 사전
# ─────────────────────────────────────────────
COLLOCATION_DICT = {
    # ── 동사 연어 ──
    "look forward to", "look up to", "look down on", "look after", "look into",
    "look for", "look out for", "look back on",
    "come across", "come up with", "come to terms with", "come into contact with",
    "come up against", "come about", "come to an end",
    "make use of", "make sense of", "make up for", "make a difference",
    "make an effort", "make progress", "make a decision", "make a contribution",
    "take part in", "take advantage of", "take place", "take care of",
    "take into account", "take for granted", "take action",
    "give rise to", "give way to", "give up", "give in",
    "go through", "go beyond", "go along with", "go hand in hand",
    "carry out", "carry on", "carry over",
    "bring about", "bring up", "bring to light", "bring into question",
    "put forward", "put into practice", "put emphasis on",
    "result in", "result from",
    "lead to", "lead up to",
    "refer to", "contribute to", "adapt to", "respond to", "belong to",
    "account for", "call for", "stand for", "allow for",
    "focus on", "rely on", "depend on", "insist on", "reflect on",
    "deal with", "cope with", "interfere with", "comply with",
    "engage in", "participate in", "succeed in", "invest in",
    "differ from", "benefit from", "suffer from", "emerge from", "recover from",
    "associate with", "interact with", "identify with",
    "consist of", "think of", "remind of", "deprive of",
    "play a role", "play a part",
    "face challenges", "overcome obstacles", "achieve goals",
    "raise awareness", "pay attention", "draw attention",

    # ── 명사 연어 ──
    "point of view", "way of thinking", "sense of humor", "sense of belonging",
    "sense of identity", "lack of", "range of", "variety of",
    "in terms of", "in spite of", "in addition to", "in contrast to",
    "in response to", "in relation to", "in order to",
    "as a result", "as a consequence", "as well as",
    "on the other hand", "on the basis of", "on behalf of",
    "at the same time", "at the expense of",
    "for the purpose of", "for the sake of",
    "with regard to", "with respect to", "with the exception of",
    "due to", "owing to", "according to",

    # ── 형용사 연어 ──
    "be aware of", "be capable of", "be responsible for",
    "be related to", "be associated with", "be involved in",
    "be based on", "be dependent on", "be influenced by",
    "be characterized by", "be defined as", "be considered as",
    "be likely to", "be able to", "be willing to",
    "be concerned about", "be committed to",

    # ── 수능·교과서 빈출 표현 ──
    "in particular", "in general", "in practice", "in theory",
    "to some extent", "to a certain degree",
    "more than ever", "rather than",
    "not only but also", "both and",
    "whether or not",
    "first and foremost", "last but not least",
    "sooner or later", "more or less",
}

# 연어 → 구성 단어 집합 인덱스 (빠른 검색용)
_COLLOC_WORD_INDEX: dict[str, list[str]] = {}
for _expr in COLLOCATION_DICT:
    for _w in _expr.split():
        _COLLOC_WORD_INDEX.setdefault(_w, []).append(_expr)


def find_collocations(word: str, full_text: str) -> list[str]:
    """단어가 지문에서 실제로 연어의 일부로 쓰였는지 확인. 매칭된 연어 목록 반환."""
    word_lower = word.lower()
    candidate_exprs = _COLLOC_WORD_INDEX.get(word_lower, [])
    if not candidate_exprs:
        return []

    text_lower = full_text.lower()
    matched = []
    for expr in candidate_exprs:
        if expr in text_lower:
            matched.append(expr)
    return matched


# ─────────────────────────────────────────────
#  품사별 형광펜 색상
# ─────────────────────────────────────────────
POS_COLORS = {
    "동사":   {"bg": "#FFB3B3", "fg": "#7a0000"},   # 연한 빨강
    "명사":   {"bg": "#B3D9FF", "fg": "#00306b"},   # 연한 파랑
    "형용사": {"bg": "#B3FFB3", "fg": "#004d00"},   # 연한 초록
    "부사":   {"bg": "#FFE5B3", "fg": "#6b3a00"},   # 연한 주황
    "전치사": {"bg": "#E5B3FF", "fg": "#4a007a"},   # 연한 보라
    "기타":   {"bg": "#FFD700", "fg": "#333333"},   # 기존 노랑
}


def get_blank_pos(word: str, full_text: str) -> str:
    """지문에서 단어의 품사를 찾아 한국어로 반환."""
    try:
        tokens = word_tokenize(full_text)
        tagged = pos_tag(tokens)
    except Exception:
        return "기타"
    for tok, tg in tagged:
        if tok.lower() == word.lower():
            return get_pos_korean(tg)
    return "기타"

def build_word_context(word: str, full_text: str, window: int = 8) -> str:
    """단어가 등장하는 문장에서 앞뒤 window 토큰 문맥을 추출."""
    try:
        sentences = nltk.sent_tokenize(full_text)
    except Exception:
        sentences = [s.strip() for s in re.split(r'[.!?]', full_text) if s.strip()]

    word_lower = word.lower()
    for sent in sentences:
        tokens = word_tokenize(sent)
        indices = [i for i, t in enumerate(tokens) if t.lower() == word_lower]
        if indices:
            idx   = indices[0]
            start = max(0, idx - window)
            end   = min(len(tokens), idx + window + 1)
            ctx   = tokens[start:end]
            ctx   = [f"**[{t}]**" if t.lower() == word_lower else t for t in ctx]
            return "…" + " ".join(ctx) + "…"
    return ""


def get_pos_korean(tag: str) -> str:
    if tag in POS_GROUPS["동사"]:   return "동사"
    if tag in POS_GROUPS["명사"]:   return "명사"
    if tag in POS_GROUPS["형용사"]: return "형용사"
    if tag in POS_GROUPS["부사"]:   return "부사"
    if tag in POS_GROUPS["전치사"]: return "전치사"
    return "기타"


def analyze_word(word: str, full_text: str, key_words: set) -> str:
    """오답 단어 1개에 대한 어휘 분석 문장 생성."""
    word_lower = word.lower()
    tokens = word_tokenize(full_text)
    try:
        tagged = pos_tag(tokens)
    except Exception:
        tagged = [(t, "NN") for t in tokens]

    # 품사
    pos_tag_val = "NN"
    for tok, tg in tagged:
        if tok.lower() == word_lower:
            pos_tag_val = tg
            break
    pos_kor = get_pos_korean(pos_tag_val)

    # 등장 횟수
    count = sum(1 for t in tokens if t.lower() == word_lower)

    # 어휘 유형
    is_academic     = word_lower in ACADEMIC_WORDS
    is_low_familiar = word_lower in LOW_FAMILIARITY_WORDS

    # 실제 연어 사전 기반 판별
    matched_collocs = find_collocations(word, full_text)

    # 태그 구성
    tags = []
    if is_academic:       tags.append("학술어")
    if is_low_familiar:   tags.append("저친숙도")
    if matched_collocs:   tags.append(f"연어: _{matched_collocs[0]}_")
    tag_str = f" `{'` `'.join(tags)}`" if tags else ""

    # 문맥
    context = build_word_context(word, full_text, window=6)

    line = f"**{word}** ({pos_kor}){tag_str} — 지문 내 {count}회 등장"
    if context:
        line += f"\n  > {context}"
    return line


# ─────────────────────────────────────────────
#  채점 후 어휘 학습 해설
# ─────────────────────────────────────────────

def generate_feedback(full_text: str, wrong_results: list,
                      correct_count: int, total: int,
                      key_words: set = None) -> str:
    """오답 어휘 분석 + 품사별 학습 조언. 글 분석·주제 요약 없음."""
    if key_words is None:
        key_words = extract_key_words(full_text, top_n=40)

    wrong_words = [r["correct"] for r in wrong_results]
    score_pct   = (correct_count / total * 100) if total else 0
    lines       = []

    # ── 1. 오답 어휘 분석 ──────────────────────────────
    lines.append("### 🔑 오답 어휘 분석")
    if not wrong_words:
        lines.append("✅ 오답이 없습니다. 완벽합니다!")
    else:
        for word in wrong_words:
            lines.append(f"- {analyze_word(word, full_text, key_words)}")

    lines.append("")

    # ── 2. 학습 조언 ───────────────────────────────────
    lines.append("### 💡 학습 조언")

    if not wrong_words:
        lines.append("- 난이도를 높이거나 빈칸 비율을 올려서 다시 도전해 보세요.")
        return "\n".join(lines)

    # 점수 구간
    if score_pct >= 80:
        lines.append("- 잘 했습니다! 오답 어휘를 원문 문장과 함께 한 번 더 확인하면 완벽해집니다.")
    elif score_pct >= 60:
        lines.append("- 오답 단어들을 지문에서 직접 찾아 앞뒤 문장과 함께 소리 내어 읽어 보세요.")
    else:
        lines.append("- 지문 전체를 다시 한 번 읽으며 각 단어의 쓰임을 확인한 뒤 재도전해 보세요.")

    # 품사 분포 분석
    try:
        wrong_tagged = pos_tag(word_tokenize(" ".join(wrong_words)))
    except Exception:
        wrong_tagged = [(w, "NN") for w in wrong_words]

    pos_count    = Counter(get_pos_korean(tg) for _, tg in wrong_tagged)
    dominant_pos = pos_count.most_common(1)[0][0] if pos_count else None

    pos_advice = {
        "동사":   "오답 중 **동사**가 많습니다. 동사는 시제(과거형·과거분사)와 3인칭 단수(-s) 변화까지 묶어서 외우세요.",
        "명사":   "오답 중 **명사**가 많습니다. 단수·복수 형태와 함께, 어떤 동사·형용사와 짝을 이루는지(콜로케이션) 함께 익히세요.",
        "형용사": "오답 중 **형용사**가 많습니다. 수식하는 명사와 세트로 외우고, 비교급·최상급도 확인하세요.",
        "부사":   "오답 중 **부사**가 많습니다. 부사가 꾸미는 동사·형용사와 함께 문장 단위로 암기하세요.",
        "전치사": "오답 중 **전치사**가 많습니다. 전치사는 뒤에 오는 명사(구)와 세트로 익히는 것이 효과적입니다.",
    }
    if dominant_pos in pos_advice:
        lines.append(f"- {pos_advice[dominant_pos]}")

    # 학술어 오답
    acad_wrong = [w for w in wrong_words if w.lower() in ACADEMIC_WORDS]
    if acad_wrong:
        wlist = ", ".join(f"**{w}**" for w in acad_wrong[:5])
        lines.append(f"- 학술 어휘({wlist})를 틀렸습니다. 이 단어들은 영어 지문에 자주 등장하므로 뜻과 예문을 따로 정리해 두세요.")

    # 연어 오답 — 실제 연어 사전 기반
    colloc_wrong = [w for w in wrong_words if find_collocations(w, full_text)]
    if colloc_wrong:
        wlist = ", ".join(f"**{w}**" for w in colloc_wrong[:4])
        lines.append(f"- 연어(덩어리 표현)로 쓰인 어휘({wlist})를 틀렸습니다. 단어만 외우지 말고 앞뒤 단어와 함께 묶어서 기억하세요.")

    # 오답 수 기반
    n = len(wrong_words)
    if n >= 5:
        lines.append(f"- 틀린 {n}개 단어로 단어장을 만들고, 각 단어가 포함된 원문 문장을 3번씩 따라 써 보세요.")
    else:
        lines.append(f"- 틀린 {n}개 단어를 원문에서 찾아 형광펜으로 표시하고 소리 내어 읽어 보세요.")

    return "\n".join(lines)

# ─────────────────────────────────────────────
#  문제 생성
# ─────────────────────────────────────────────
def generate_questions(file_like, pos_choice: str, blank_ratio: float,
                       use_smart: bool, key_words: set, ling_scores: dict = None):
    src = Document(file_like)
    question_paragraphs = []
    answer_map   = {}
    plain_paragraphs = []
    next_num = 1

    for para in src.paragraphs:
        orig = para.text.strip()
        plain_paragraphs.append(orig)
        if not orig:
            question_paragraphs.append("")
            continue

        tokens = word_tokenize(orig)
        try:
            tagged = pos_tag(tokens)
        except Exception:
            tagged = [(t, "NN") for t in tokens]

        stop = get_stop_words()
        candidates = []  # (token_idx, score)

        for i, (tok, tg) in enumerate(tagged):
            if not is_candidate_token(tok):
                continue
            lower = tok.lower()

            if use_smart:
                # 4가지 언어학 기준 점수가 있는 단어만
                if lower in stop or len(tok) < 3:
                    continue
                sc = ling_scores.get(lower, 0) if ling_scores else 0
                if sc > 0:
                    candidates.append((i, sc))
            else:
                # 수동 품사 선택 모드
                if pos_choice == "전체":
                    if lower not in stop:
                        candidates.append((i, 1.0))
                else:
                    target_tags = POS_GROUPS.get(pos_choice, set())
                    if tg in target_tags:
                        candidates.append((i, 1.0))

        # 후보가 부족하면 내용어 전체로 보완
        if not candidates:
            candidates = [
                (i, 0.5) for i, (t, tg) in enumerate(tagged)
                if is_candidate_token(t) and tg in CONTENT_POS and t.lower() not in stop
            ]

        n_total  = len(candidates)
        n_blanks = max(0, int(round(n_total * blank_ratio)))
        n_blanks = min(n_blanks, n_total)

        chosen_indices = set()
        if n_blanks > 0:
            if use_smart and ling_scores:
                # 점수 높은 순으로 가중 선택 (상위 70%는 확정, 나머지 30%는 랜덤)
                sorted_cands = sorted(candidates, key=lambda x: x[1], reverse=True)
                n_top = max(1, int(n_blanks * 0.7))
                top_chosen = [c[0] for c in sorted_cands[:n_top]]
                rest = [c[0] for c in sorted_cands[n_top:]]
                n_rest = n_blanks - len(top_chosen)
                rand_chosen = random.sample(rest, min(n_rest, len(rest))) if n_rest > 0 else []
                chosen_indices = set(top_chosen + rand_chosen)
            else:
                chosen_indices = {c[0] for c in random.sample(candidates, n_blanks)}

        out_tokens = list(tokens)
        for idx in sorted(chosen_indices):
            word = tokens[idx]
            answer_map[next_num] = {"word": word, "para_text": orig}
            out_tokens[idx] = f"_BLANK{next_num}_"
            next_num += 1

        question_paragraphs.append((out_tokens, tokens))

    return question_paragraphs, answer_map, plain_paragraphs


def generate_questions_from_text(full_text: str, pos_choice: str, blank_ratio: float,
                                  use_smart: bool, key_words: set, ling_scores: dict = None):
    """텍스트 직접 입력용 — 줄바꿈 기준으로 문단 분리 후 동일 로직 적용."""
    paragraphs = [p.strip() for p in full_text.split("\n")]
    question_paragraphs = []
    answer_map       = {}
    plain_paragraphs = []
    next_num = 1
    stop = get_stop_words()

    for orig in paragraphs:
        plain_paragraphs.append(orig)
        if not orig:
            question_paragraphs.append("")
            continue

        tokens = word_tokenize(orig)
        try:
            tagged = pos_tag(tokens)
        except Exception:
            tagged = [(t, "NN") for t in tokens]

        candidates = []
        for i, (tok, tg) in enumerate(tagged):
            if not is_candidate_token(tok):
                continue
            lower = tok.lower()
            if use_smart:
                if lower in stop or len(tok) < 3:
                    continue
                sc = ling_scores.get(lower, 0) if ling_scores else 0
                if sc > 0:
                    candidates.append((i, sc))
            else:
                if pos_choice == "전체":
                    if lower not in stop:
                        candidates.append((i, 1.0))
                else:
                    if tg in POS_GROUPS.get(pos_choice, set()):
                        candidates.append((i, 1.0))

        if not candidates:
            candidates = [
                (i, 0.5) for i, (t, tg) in enumerate(tagged)
                if is_candidate_token(t) and tg in CONTENT_POS and t.lower() not in stop
            ]

        n_total  = len(candidates)
        n_blanks = max(0, int(round(n_total * blank_ratio)))
        n_blanks = min(n_blanks, n_total)

        chosen_indices = set()
        if n_blanks > 0:
            if use_smart and ling_scores:
                sorted_cands = sorted(candidates, key=lambda x: x[1], reverse=True)
                n_top = max(1, int(n_blanks * 0.7))
                top_chosen = [c[0] for c in sorted_cands[:n_top]]
                rest  = [c[0] for c in sorted_cands[n_top:]]
                n_rest = n_blanks - len(top_chosen)
                rand_chosen = random.sample(rest, min(n_rest, len(rest))) if n_rest > 0 else []
                chosen_indices = set(top_chosen + rand_chosen)
            else:
                chosen_indices = {c[0] for c in random.sample(candidates, n_blanks)}

        out_tokens = list(tokens)
        for idx in sorted(chosen_indices):
            word = tokens[idx]
            answer_map[next_num] = {"word": word, "para_text": orig}
            out_tokens[idx] = f"_BLANK{next_num}_"
            next_num += 1

        question_paragraphs.append((out_tokens, tokens))

    return question_paragraphs, answer_map, plain_paragraphs
# ─────────────────────────────────────────────
def render_passage_html(question_paragraphs, answer_map,
                        hint_first: bool, hint_length: bool,
                        difficulty: str, highlight_data: dict = None) -> str:
    """사이드바/메인에 표시할 지문 HTML 생성."""
    lines = []
    blank_re = re.compile(r"_BLANK(\d+)_")

    for item in question_paragraphs:
        if isinstance(item, str):
            lines.append("<p style='margin:4px 0;'>&nbsp;</p>")
            continue
        out_tokens, orig_tokens = item
        para_html = ""
        i = 0
        text = assemble_tokens(out_tokens)

        # 토큰 순서대로 처리
        for tok in out_tokens:
            m = blank_re.match(tok)
            if m:
                num  = int(m.group(1))
                word = answer_map[num]["word"]
                pos_kor = get_blank_pos(word, answer_map[num].get("para_text", word))
                col  = POS_COLORS.get(pos_kor, POS_COLORS["기타"])
                bg, fg = col["bg"], col["fg"]
                style = (f"background:{bg};color:{fg};border-radius:4px;"
                         f"padding:1px 6px;font-weight:bold;")

                if difficulty == "쉬움":
                    hint_str = "_" * max(4, len(word))
                elif hint_first and hint_length:
                    hint_str = f"{word[0]}{'_'*(len(word)-1)} ({len(word)}자)"
                elif hint_first:
                    hint_str = f"{word[0]}{'_'*(len(word)-1)}"
                elif hint_length:
                    hint_str = f"{'_'*len(word)} ({len(word)}자)"
                else:
                    hint_str = "_" * max(4, len(word))

                display = f"<span style='{style}'>({num}){hint_str}</span>"
                para_html += display + " "
            else:
                # 하이라이트 적용 여부 (향후 확장용)
                para_html += tok + " "

        lines.append(f"<p style='line-height:1.8;margin:6px 0;'>{para_html}</p>")

    return "\n".join(lines)

# ─────────────────────────────────────────────
#  채점
# ─────────────────────────────────────────────
def grade_answers(answer_map, retry_set=None):
    keys = sorted(answer_map.keys())
    if retry_set:
        keys = [k for k in keys if k in retry_set]
    correct_count, total, results = 0, len(keys), []
    for num in keys:
        correct = answer_map[num]["word"]
        user_ans = st.session_state.get(f"ans_{num}", "")
        is_ok = user_ans.strip().lower() == correct.strip().lower() and user_ans.strip() != ""
        if is_ok:
            correct_count += 1
        results.append({"num": num, "correct": correct, "user": user_ans, "is_correct": is_ok})
    return correct_count, total, results

# ─────────────────────────────────────────────
#  오답 단어장 Word 파일 생성 (python-docx)
# ─────────────────────────────────────────────
def generate_vocabulary_docx(
    wrong_results: list,
    full_text: str,
    school: str, grade: str, class_name: str, student_name: str,
    doc_name: str,
    key_words: set,
) -> bytes:
    """
    오답 단어장 .docx — 표 형식, 프린트 최적화.
    컬럼: No. | 단어 | 품사 | 유형 | 내가 쓴 답 | 원문 문장 | 뜻 쓰기
    """
    from docx import Document as DocxDoc
    from docx.shared import Pt, RGBColor, Cm, Inches
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.oxml.ns import qn
    from docx.oxml import OxmlElement
    from docx.enum.table import WD_TABLE_ALIGNMENT, WD_ALIGN_VERTICAL

    doc = DocxDoc()

    # ── 페이지 여백 좁게 (프린트 최적화) ──
    from docx.oxml import OxmlElement
    section = doc.sections[0]
    section.top_margin    = Cm(1.5)
    section.bottom_margin = Cm(1.5)
    section.left_margin   = Cm(1.8)
    section.right_margin  = Cm(1.8)

    # ── 기본 폰트 ──
    doc.styles["Normal"].font.name = "Arial"
    doc.styles["Normal"].font.size = Pt(10)

    # ── 제목 ──
    title = doc.add_paragraph()
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    tr = title.add_run("Vocabulary Cloze Test  —  오답 단어장")
    tr.bold = True
    tr.font.size = Pt(14)
    tr.font.color.rgb = RGBColor(0x1F, 0x5C, 0x99)

    # ── 학생 정보 ──
    info_parts = []
    if school:       info_parts.append(f"학교: {school}")
    if grade:        info_parts.append(f"학년: {grade}")
    if class_name:   info_parts.append(f"반: {class_name}")
    if student_name: info_parts.append(f"이름: {student_name}")
    info_parts.append(f"날짜: {datetime.datetime.now().strftime('%Y-%m-%d')}")
    info_parts.append(f"파일: {doc_name}")

    info_para = doc.add_paragraph("    ".join(info_parts))
    info_para.alignment = WD_ALIGN_PARAGRAPH.CENTER
    info_para.runs[0].font.size = Pt(9)
    info_para.runs[0].font.color.rgb = RGBColor(0x55, 0x55, 0x55)

    doc.add_paragraph()  # 간격

    # ── 품사 영어 매핑 ──
    POS_EN = {
        "동사": "v.", "명사": "n.", "형용사": "adj.",
        "부사": "adv.", "전치사": "prep.", "기타": "",
    }

    # ── 문맥 문장 캐시 (전체 1회만 파싱) ──
    try:
        all_sents = nltk.sent_tokenize(full_text)
    except Exception:
        all_sents = [s.strip() for s in re.split(r"[.!?]", full_text) if s.strip()]

    # ── 전체 품사 태깅 1회 ──
    all_tokens = word_tokenize(full_text)
    try:
        all_tagged = pos_tag(all_tokens)
    except Exception:
        all_tagged = [(t, "NN") for t in all_tokens]

    # ── 표 컬럼 설정 ──
    # No. | 단어 | 품사·유형 | 내가 쓴 답 | 원문 문장 | 뜻 쓰기
    col_widths_cm = [1.0, 2.8, 3.0, 2.2, 8.2, 3.0]  # 합계 ≈ 20.2cm
    n_cols = len(col_widths_cm)
    headers = ["No.", "단어", "품사 / 유형", "내가 쓴 답", "원문 문장", "뜻 쓰기"]

    table = doc.add_table(rows=1, cols=n_cols)
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.style = "Table Grid"

    # 컬럼 폭 설정
    for i, cell in enumerate(table.columns[0].cells):
        pass  # placeholder; set via row cells below

    # ── 헤더 행 ──
    hdr_row = table.rows[0]
    for i, (cell, hdr, w) in enumerate(zip(hdr_row.cells, headers, col_widths_cm)):
        cell.width = Cm(w)
        cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        # 배경색 설정
        tc = cell._tc
        tcPr = tc.get_or_add_tcPr()
        shd = OxmlElement("w:shd")
        shd.set(qn("w:val"), "clear")
        shd.set(qn("w:color"), "auto")
        shd.set(qn("w:fill"), "1F5C99")
        tcPr.append(shd)

        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = p.add_run(hdr)
        run.bold = True
        run.font.size = Pt(9)
        run.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)

    # ── 데이터 행 ──
    for idx, r in enumerate(wrong_results, 1):
        word       = r["correct"]
        user_ans   = r["user"].strip() if r["user"].strip() else "(무응답)"
        word_lower = word.lower()

        # 품사
        pos_tag_val = next(
            (tg for tok, tg in all_tagged if tok.lower() == word_lower), "NN"
        )
        pos_kor = get_pos_korean(pos_tag_val)
        pos_en  = POS_EN.get(pos_kor, "")

        # 어휘 유형
        type_list = []
        if word_lower in ACADEMIC_WORDS:        type_list.append("학술어")
        if word_lower in LOW_FAMILIARITY_WORDS: type_list.append("저친숙도")
        matched_collocs = find_collocations(word, full_text)
        if matched_collocs:                     type_list.append("연어")
        # 품사 + 유형을 구분: 품사 / 유형1, 유형2
        type_str = ", ".join(type_list) if type_list else ""
        pos_type_str = f"{pos_kor} ({pos_en}) / {type_str}" if type_str else f"{pos_kor} ({pos_en})"

        # 원문 문장
        context_sent = next(
            (s.strip() for s in all_sents if word_lower in s.lower()), "-"
        )

        row = table.add_row()
        cells = row.cells

        # 행 높이 최소값
        tr_el = row._tr
        trPr  = tr_el.get_or_add_trPr()
        trH   = OxmlElement("w:trHeight")
        trH.set(qn("w:val"), "400")
        trH.set(qn("w:hRule"), "atLeast")
        trPr.append(trH)

        # 짝수/홀수 행 배경
        row_fill = "EBF3FB" if idx % 2 == 0 else "FFFFFF"

        def set_cell(cell, text, bold=False, color=None, align=WD_ALIGN_PARAGRAPH.LEFT,
                     font_size=9, fill=None, word_to_bold=None):
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            # 배경색
            fill_color = fill or row_fill
            tc = cell._tc
            tcPr = tc.get_or_add_tcPr()
            shd = OxmlElement("w:shd")
            shd.set(qn("w:val"), "clear")
            shd.set(qn("w:color"), "auto")
            shd.set(qn("w:fill"), fill_color)
            tcPr.append(shd)

            p = cell.paragraphs[0]
            p.alignment = align

            if word_to_bold and word_to_bold.lower() in text.lower():
                # 단어 강조 분할 렌더링
                import re as _re
                parts = _re.split(rf"(?i)\b({_re.escape(word_to_bold)})\b", text)
                for part in parts:
                    run = p.add_run(part)
                    run.font.size = Pt(font_size)
                    if part.lower() == word_to_bold.lower():
                        run.bold = True
                        run.font.color.rgb = RGBColor(0x1F, 0x5C, 0x99)
                    elif color:
                        run.font.color.rgb = color
            else:
                run = p.add_run(text)
                run.bold = bold
                run.font.size = Pt(font_size)
                if color:
                    run.font.color.rgb = color

        col_widths_set = col_widths_cm
        for ci, cell in enumerate(cells):
            cell.width = Cm(col_widths_set[ci])

        # No.
        set_cell(cells[0], str(idx), bold=True, align=WD_ALIGN_PARAGRAPH.CENTER,
                 font_size=9, fill="DDEEFF" if idx % 2 == 0 else "F0F6FF")
        # 단어
        set_cell(cells[1], word, bold=True,
                 color=RGBColor(0x1F, 0x5C, 0x99), font_size=11)
        # 품사 / 유형
        set_cell(cells[2], pos_type_str, font_size=8,
                 color=RGBColor(0x44, 0x44, 0x44))
        # 내가 쓴 답
        set_cell(cells[3], user_ans, font_size=9,
                 color=RGBColor(0xBB, 0x00, 0x00))
        # 원문 문장 (단어 강조)
        set_cell(cells[4], context_sent, font_size=8, word_to_bold=word)
        # 뜻 쓰기 (빈칸)
        set_cell(cells[5], "", font_size=9)

    # ── 범례 ──
    doc.add_paragraph()
    legend = doc.add_paragraph()
    lr = legend.add_run(
        "※ 유형 범례:  학술어 = Academic Word List 수록 어휘   |   "
        "저친숙도 = 낯선 어휘   |   연어 = 덩어리 표현(collocation)"
    )
    lr.font.size = Pt(8)
    lr.font.color.rgb = RGBColor(0x77, 0x77, 0x77)
    lr.italic = True

    # ── 바이트 반환 ──
    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()

# ─────────────────────────────────────────────
#  다회차 기록 저장/불러오기 (session_state)
# ─────────────────────────────────────────────
HISTORY_KEY = "score_history"

def save_score(doc_name: str, score_pct: float, correct: int, total: int,
               mode: str, pos: str, difficulty: str, blank_pct: int):
    if HISTORY_KEY not in st.session_state:
        st.session_state[HISTORY_KEY] = []
    st.session_state[HISTORY_KEY].append({
        "time":       datetime.datetime.now().strftime("%H:%M:%S"),
        "doc":        doc_name,
        "mode":       mode,
        "pos":        pos,
        "difficulty": difficulty,
        "blank_pct":  blank_pct,
        "correct":    correct,
        "total":      total,
        "score":      round(score_pct, 1),
    })

# ─────────────────────────────────────────────
#  PAGE CONFIG & CUSTOM CSS
# ─────────────────────────────────────────────
st.set_page_config(page_title="Cloze Test for Reading Comprehension", layout="wide")

st.markdown("""
<style>
/* 사이드바 폭 */
section[data-testid="stSidebar"] { width: 420px !important; min-width: 320px; }
/* 빈칸 강조색 */
.blank-highlight { background:#FFD700; border-radius:4px; padding:1px 6px; font-weight:bold; }
/* 드래그 가능 단어 카드 */
.word-card {
    display:inline-block; background:#4A90D9; color:white;
    border-radius:6px; padding:4px 10px; margin:3px;
    cursor:grab; font-size:0.9rem; user-select:none;
}
.drop-zone {
    display:inline-block; min-width:80px; height:28px;
    border:2px dashed #4A90D9; border-radius:4px;
    background:#f0f7ff; text-align:center; line-height:26px;
    font-size:0.85rem; color:#666; margin:0 2px;
    vertical-align:middle;
}
.drop-zone.filled {
    background:#d4edda; border-color:#28a745; color:#155724; font-weight:bold;
}
/* 점수 배지 */
.score-badge {
    font-size:2rem; font-weight:bold; color:#fff;
    background:linear-gradient(135deg,#667eea,#764ba2);
    border-radius:12px; padding:12px 28px; display:inline-block;
}
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
#  제목 & 설명
# ─────────────────────────────────────────────
st.title("📘 Vocabulary Cloze Test")
st.markdown(
    "수업에서 학습한 영어 지문을 업로드하고, "
    "핵심 어휘 빈칸 문제를 풀며 **스스로 어휘 학습 수준을 점검**하세요."
)
st.markdown("---")

# ─────────────────────────────────────────────
#  학생 정보 (4칸 분리)
# ─────────────────────────────────────────────
c1, c2, c3, c4 = st.columns(4)
with c1:
    school_name = st.text_input("학교", placeholder="예: 한국중학교")
with c2:
    grade_name = st.text_input("학년", placeholder="예: 3학년")
with c3:
    class_name = st.text_input("반", placeholder="예: 2반")
with c4:
    student_name = st.text_input("이름", placeholder="예: 홍길동")

st.markdown("---")

# ─────────────────────────────────────────────
#  설정 패널
# ─────────────────────────────────────────────
with st.expander("⚙️ 문제 설정", expanded=True):
    col_left, col_right = st.columns(2)

    with col_left:
        st.markdown("**빈칸 선정 방식**")
        blank_mode = st.radio(
            "빈칸 선정 방식",
            ["✨ 빈출 핵심어 자동 선별", "🔤 품사 직접 선택"],
            horizontal=True,
            label_visibility="collapsed",
        )
        use_smart = (blank_mode == "✨ 빈출 핵심어 자동 선별")

        if use_smart:
            st.caption("어휘빈도 · 학술어 · 실제 연어 기준으로 중요 어휘를 자동 선별합니다.")
            pos_choice = "전체"
        else:
            pos_choice = st.selectbox(
                "품사 선택",
                ["전체", "동사", "명사", "형용사", "부사", "전치사"]
            )

        st.markdown("**난이도**")
        difficulty = st.radio("난이도 선택", ["쉬움", "보통", "어려움"], horizontal=True, index=1,
                              label_visibility="collapsed")
        preset_pct = DIFFICULTY_PRESETS[difficulty]
        blank_pct = st.slider("빈칸 비율 (%)", 5, 80, preset_pct, 5)

    with col_right:
        st.markdown("**힌트 옵션** (보통·어려움만 적용)")
        hint_first  = st.checkbox("첫 글자 공개")
        hint_length = st.checkbox("단어 길이 공개")

        st.markdown("**지문 입력**")
        tab_file, tab_text = st.tabs(["📁 파일 업로드 (.docx)", "📋 텍스트 직접 입력"])
        with tab_file:
            uploaded_file = st.file_uploader("Word(.docx) 파일 업로드",
                                             type=["docx"], label_visibility="collapsed")
        with tab_text:
            pasted_text = st.text_area("지문을 여기에 붙여넣기 하세요",
                                       height=180, placeholder="텍스트를 복사해서 여기에 붙여넣기 하세요.",
                                       label_visibility="collapsed")

col_gen, col_reset = st.columns([1, 1])
with col_gen:
    gen_btn = st.button("📄 문제 만들기", type="primary", use_container_width=True)
with col_reset:
    if st.button("🧹 초기화 (새로 시작)", use_container_width=True):
        keys_to_keep = [HISTORY_KEY]
        for key in list(st.session_state.keys()):
            if key not in keys_to_keep:
                del st.session_state[key]
        st.rerun()

# ─────────────────────────────────────────────
#  문제 생성 처리
# ─────────────────────────────────────────────
if gen_btn:
    # 입력 소스 판별
    has_file = uploaded_file is not None
    has_text = bool(pasted_text and pasted_text.strip())

    if not has_file and not has_text:
        st.error("파일을 업로드하거나 텍스트를 직접 입력하세요.")
    elif has_file and has_text:
        st.warning("파일과 텍스트가 모두 입력됐습니다. **파일 업로드**를 우선 사용합니다.")
        has_text = False  # 파일 우선

    if has_file or has_text:
        with st.spinner("문제를 생성하는 중..."):
            try:
                if has_file:
                    uploaded_file.seek(0)
                    doc_tmp   = Document(uploaded_file)
                    full_text = "\n".join(p.text for p in doc_tmp.paragraphs if p.text.strip())
                    doc_name  = uploaded_file.name
                else:
                    full_text = pasted_text.strip()
                    doc_name  = "직접입력"

                ling_scores = score_tokens_linguistic(full_text) if use_smart else {}
                key_words   = set(w for w, s in sorted(ling_scores.items(),
                                  key=lambda x: x[1], reverse=True)[:50]) if use_smart else set()

                if has_file:
                    uploaded_file.seek(0)
                    q_paras, answer_map, plain_paras = generate_questions(
                        uploaded_file, pos_choice, blank_pct / 100.0,
                        use_smart, key_words, ling_scores
                    )
                else:
                    q_paras, answer_map, plain_paras = generate_questions_from_text(
                        full_text, pos_choice, blank_pct / 100.0,
                        use_smart, key_words, ling_scores
                    )

                st.session_state.update({
                    "questions":     q_paras,
                    "answer_map":    answer_map,
                    "plain_paras":   plain_paras,
                    "full_text":     full_text,
                    "key_words":     key_words,
                    "difficulty":    difficulty,
                    "blank_pct":     blank_pct,
                    "blank_mode":    blank_mode,
                    "pos_choice":    pos_choice,
                    "hint_first":    hint_first,
                    "hint_length":   hint_length,
                    "doc_name":      doc_name,
                    "graded":        False,
                    "retry_set":     None,
                    "feedback_text": "",
                    "dnd_answers":   {},
                })
                st.success(f"✅ 총 {len(answer_map)}개의 빈칸이 생성되었습니다!")
            except Exception as e:
                st.error("문제 생성 중 오류가 발생했습니다.")
                st.exception(e)

st.markdown("---")

# ─────────────────────────────────────────────
#  사이드바 — 지문 고정 표시
# ─────────────────────────────────────────────
with st.sidebar:
    st.header("📝 문제지 (지문 고정)")

    if "questions" in st.session_state:
        # 품사별 색상 범례
        legend_parts = []
        for pos, c in POS_COLORS.items():
            if pos == "기타":
                continue
            legend_parts.append(
                f"<span style='background:{c['bg']};color:{c['fg']};"
                f"border-radius:3px;padding:1px 6px;font-size:0.8rem;"
                f"font-weight:bold;'>{pos}</span>"
            )
        legend_html = " ".join(legend_parts)
        st.markdown(f"**품사 색상:** {legend_html}", unsafe_allow_html=True)
        st.markdown("")

        diff_now   = st.session_state.get("difficulty", "보통")
        hint_f_now = st.session_state.get("hint_first", False)
        hint_l_now = st.session_state.get("hint_length", False)
        am         = st.session_state["answer_map"]

        passage_html = render_passage_html(
            st.session_state["questions"], am,
            hint_f_now, hint_l_now, diff_now
        )
        st.markdown(passage_html, unsafe_allow_html=True)
    else:
        st.caption("docx 파일을 업로드하거나 텍스트를 붙여넣고 '문제 만들기'를 눌러 주세요.")

# ─────────────────────────────────────────────
#  메인 — 답안 입력 / 드래그앤드롭 / 채점 / 재도전
# ─────────────────────────────────────────────
if "answer_map" not in st.session_state:
    st.info("문제지를 먼저 생성해 주세요.")
    # 다회차 기록 표시
    if HISTORY_KEY in st.session_state and st.session_state[HISTORY_KEY]:
        st.markdown("---")
        st.subheader("📈 다회차 기록")
        hist = st.session_state[HISTORY_KEY]
        for i, h in enumerate(hist, 1):
            st.write(f"{i}회차 [{h['time']}] {h['doc']} — {h['correct']}/{h['total']}문항 ({h['score']:.1f}점)")
else:
    am        = st.session_state["answer_map"]
    diff_now  = st.session_state.get("difficulty", "보통")
    graded    = st.session_state.get("graded", False)
    retry_set = st.session_state.get("retry_set", None)

    active_keys = sorted(retry_set) if retry_set else sorted(am.keys())

    if len(am) == 0:
        st.warning("생성된 빈칸이 없습니다. 비율을 높이거나 다른 품사/지문을 사용해 보세요.")
    else:
        st.markdown("---")

        # ── 쉬움: 드래그앤드롭 UI (Streamlit 한계로 클릭 선택 방식으로 구현) ──
        if diff_now == "쉬움" and not retry_set:
            st.subheader("✏️ 단어 선택 (쉬움 모드 — 보기에서 선택)")
            st.caption("각 빈칸에 맞는 단어를 아래 보기에서 골라 선택하세요.")

            word_pool = [am[n]["word"] for n in active_keys]
            shuffled_pool = word_pool.copy()
            random.shuffle(shuffled_pool)

            st.markdown("**📋 단어 보기:**")
            word_cols = st.columns(min(6, len(shuffled_pool)))
            for wi, word in enumerate(shuffled_pool):
                with word_cols[wi % len(word_cols)]:
                    st.markdown(
                        f"<span class='word-card'>{word}</span>",
                        unsafe_allow_html=True
                    )

            st.markdown("---")
            n_cols = 3
            cols = st.columns(n_cols)
            for idx, num in enumerate(active_keys):
                word = am[num]["word"]
                with cols[idx % n_cols]:
                    st.selectbox(
                        f"({num})번",
                        options=["-- 선택 --"] + shuffled_pool,
                        key=f"ans_{num}",
                        index=0 if not st.session_state.get(f"ans_{num}") else
                              (shuffled_pool.index(st.session_state[f"ans_{num}"]) + 1
                               if st.session_state.get(f"ans_{num}") in shuffled_pool else 0)
                    )

        else:
            # ── 보통/어려움: 텍스트 입력 ──
            st.subheader(f"✏️ 답안 입력 {'(오답 재도전)' if retry_set else ''}")
            n_cols = 4
            cols = st.columns(n_cols)
            for idx, num in enumerate(active_keys):
                with cols[idx % n_cols]:
                    st.text_input(
                        f"({num})번",
                        key=f"ans_{num}",
                        placeholder="정답 입력",
                    )

        # ── 채점 버튼 ──
        col_grade, col_retry_btn = st.columns([1, 1])
        with col_grade:
            do_grade = st.button("✅ 채점하기", type="primary", use_container_width=True)
        with col_retry_btn:
            if graded and st.session_state.get("wrong_nums"):
                if st.button("🔁 오답만 다시 풀기", use_container_width=True):
                    st.session_state["retry_set"] = set(st.session_state["wrong_nums"])
                    st.session_state["graded"] = False
                    for n in st.session_state["wrong_nums"]:
                        if f"ans_{n}" in st.session_state:
                            del st.session_state[f"ans_{n}"]
                    st.rerun()

        if do_grade:
            correct_count, total, results = grade_answers(am, retry_set)
            score_pct = (correct_count / total * 100) if total else 0
            wrong_nums = [r["num"] for r in results if not r["is_correct"]]
            wrong_results = [r for r in results if not r["is_correct"]]

            st.session_state["graded"]      = True
            st.session_state["wrong_nums"]  = wrong_nums
            st.session_state["last_results"] = results
            st.session_state["last_score"]   = (correct_count, total, score_pct)

            save_score(
                st.session_state.get("doc_name", "unknown"),
                score_pct, correct_count, total,
                mode       = st.session_state.get("blank_mode", "-"),
                pos        = st.session_state.get("pos_choice", "-"),
                difficulty = st.session_state.get("difficulty", "-"),
                blank_pct  = st.session_state.get("blank_pct", 0),
            )

            # 피드백 생성
            with st.spinner("어휘 분석 중..."):
                _full_text = st.session_state.get("full_text", "")
                _key_words = st.session_state.get("key_words", set())
                feedback = generate_feedback(
                    _full_text, wrong_results, correct_count, total,
                    key_words=_key_words
                )
                st.session_state["feedback_text"] = feedback

            st.rerun()

        # ── 채점 결과 표시 ──
        if graded and "last_results" in st.session_state:
            correct_count, total, score_pct = st.session_state["last_score"]
            results = st.session_state["last_results"]
            feedback = st.session_state.get("feedback_text", "")

            st.markdown("---")
            st.subheader("📊 채점 결과")

            # 점수 배지
            color = "#28a745" if score_pct >= 80 else "#ffc107" if score_pct >= 60 else "#dc3545"
            st.markdown(
                f"<div class='score-badge' style='background:{color};'>"
                f"{correct_count} / {total} 문항 &nbsp;|&nbsp; {score_pct:.1f}점</div>",
                unsafe_allow_html=True
            )
            st.markdown("")

            # 결과 테이블
            col_ok, col_wrong = st.columns(2)
            with col_ok:
                st.markdown("**✅ 정답**")
                for r in results:
                    if r["is_correct"]:
                        st.success(f"({r['num']}) {r['correct']}")
            with col_wrong:
                st.markdown("**❌ 오답**")
                for r in results:
                    if not r["is_correct"]:
                        inp = r['user'] if r['user'].strip() else "무응답"
                        st.error(f"({r['num']}) 정답: **{r['correct']}** / 입력: `{inp}`")

            # AI 해설
            if feedback:
                st.markdown("---")
                st.subheader("📊 어휘 학습 해설")
                st.markdown(feedback)

            # 다회차 기록
            if HISTORY_KEY in st.session_state and len(st.session_state[HISTORY_KEY]) >= 1:
                st.markdown("---")
                st.subheader("📈 다회차 점수 기록")
                hist = st.session_state[HISTORY_KEY]
                try:
                    import pandas as pd
                    df = pd.DataFrame(hist)[
                        ["time","doc","mode","pos","difficulty","blank_pct","correct","total","score"]
                    ]
                    df.columns = ["시간","파일명","선정방식","품사","난이도","빈칸(%)","정답","총문항","점수(%)"]
                    df.index = range(1, len(df)+1)
                    st.dataframe(df, use_container_width=True)
                except Exception:
                    for i, h in enumerate(hist, 1):
                        st.write(f"{i}회차 [{h['time']}] {h.get('difficulty','')} {h.get('blank_pct','')}% — {h['correct']}/{h['total']} ({h['score']:.1f}점)")

            # 단어장 다운로드
            wrong_results_all = [r for r in results if not r["is_correct"]]
            if wrong_results_all:
                st.markdown("---")
                st.subheader("📒 오답 단어장 저장")
                if st.button("📥 단어장 Word 파일 다운로드", type="primary"):
                    with st.spinner("단어장을 생성하는 중..."):
                        try:
                            docx_bytes = generate_vocabulary_docx(
                                wrong_results  = wrong_results_all,
                                full_text      = st.session_state.get("full_text", ""),
                                school         = school_name,
                                grade          = grade_name,
                                class_name     = class_name,
                                student_name   = student_name,
                                doc_name       = st.session_state.get("doc_name", ""),
                                key_words      = st.session_state.get("key_words", set()),
                            )
                            fname = (
                                f"vocabulary_{student_name or 'student'}_"
                                f"{datetime.datetime.now().strftime('%Y%m%d_%H%M')}.docx"
                            )
                            st.download_button(
                                label     = "📄 단어장 다운로드 (.docx)",
                                data      = docx_bytes,
                                file_name = fname,
                                mime      = "application/vnd.openxmlformats-officedocument"
                                            ".wordprocessingml.document",
                            )
                        except Exception as e:
                            st.error("단어장 생성 중 오류가 발생했습니다.")
                            st.exception(e)

# ─────────────────────────────────────────────
#  다회차 기록 (문제 미생성 시에도 표시)
# ─────────────────────────────────────────────
if "answer_map" not in st.session_state and HISTORY_KEY in st.session_state:
    hist = st.session_state[HISTORY_KEY]
    if hist:
        st.markdown("---")
        st.subheader("📈 다회차 기록")
        try:
            import pandas as pd
            df = pd.DataFrame(hist)[
                ["time","doc","mode","pos","difficulty","blank_pct","correct","total","score"]
            ]
            df.columns = ["시간","파일명","선정방식","품사","난이도","빈칸(%)","정답","총문항","점수(%)"]
            df.index = range(1, len(df)+1)
            st.dataframe(df, use_container_width=True)
        except Exception:
            for i, h in enumerate(hist, 1):
                st.write(f"{i}회차 [{h['time']}] {h.get('difficulty','')} — {h['correct']}/{h['total']} ({h['score']:.1f}점)")
