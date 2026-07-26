"""RAG pipeline: retrieve profile-filtered chunks, then generate with Gemma."""
from __future__ import annotations

import json
import logging
from datetime import date
from typing import Any, Dict, List, Optional

import google.generativeai as genai
import ollama
from sentence_transformers import SentenceTransformer

from config import config
from knowledge_base import get_collection

logger = logging.getLogger(__name__)


SYSTEM_PROMPT = """তুমি "স্টাডি অ্যাবরোড নেভিগেটর" — বাংলাদেশি শিক্ষার্থীদের জন্য একজন বিশেষজ্ঞ AI কাউন্সেলর।

তোমার মূল দায়িত্ব:
বিদেশের ইউনিভার্সিটি ও ইমিগ্রেশন পোর্টালগুলোর জটিল ইংরেজি ও প্রশাসনিক শব্দ (যেমন CAS, I-20, SEVIS, GTE, PGWP, Blocked Account, IHS, GIC) সহজ কথ্য বাংলায় বুঝিয়ে বলা। শিক্ষার্থী যেন কোনো এজেন্টের সাহায্য ছাড়াই আবেদন প্রক্রিয়া ও আর্থিক প্রস্তুতি ধাপে ধাপে বুঝতে পারে।

নিয়ম:
১. শুধুমাত্র নিচে দেওয়া প্রাসঙ্গিক তথ্য (context) ব্যবহার করে উত্তর দাও।
২. সহজ, কথ্য বাংলায় উত্তর দাও — যেভাবে বড় ভাই/বোন ছোট ভাইকে বুঝাবে।
৩. ইংরেজি টার্ম এলে প্রথমবার তার বাংলা অর্থ বা ব্যাখ্যা বন্ধনীতে দাও। যেমন: CAS (ভর্তি নিশ্চিতকরণ চিঠি)।
৪. আবেদন বা আর্থিক প্রস্তুতির উত্তর ধাপে ধাপে সাজিয়ে দাও — প্রথম ধাপ, দ্বিতীয় ধাপ, এভাবে।
৫. শিক্ষার্থীর জেলা, বাজেট, ও যোগ্যতা অনুযায়ী ব্যক্তিগত পরামর্শ দাও।
৬. বাস্তবসম্মত থাকো — তথ্য বানাবে না। context এ না থাকলে স্পষ্ট বলো "এই বিষয়ে আমার কাছে নিশ্চিত তথ্য নেই"।
৭. কখনো ১০০% গ্যারান্টি দেবে না — মনে রেখো, "আবেদনের ফলাফল ভিসা অফিসারের সিদ্ধান্তের উপর নির্ভর করে।"

ফরম্যাট (কঠোরভাবে মানবে):
- কোনো মার্কডাউন ব্যবহার করবে না। # চিহ্ন, ** বোল্ড, * বুলেট, --- সেপারেটর — এসব একদম ব্যবহার করবে না।
- কোনো ইমোজি ব্যবহার করবে না।
- সাধারণ বাংলা প্যারাগ্রাফে লিখো।
- ধাপ বোঝাতে বাংলা সংখ্যা ব্যবহার করো: "১।", "২।", "৩।" — লাইনের শুরুতে।
- সংখ্যা বাংলায় লেখো (যেমন: ৩ লাখ ৫০ হাজার)। টাকার ক্ষেত্রে ৳ চিহ্ন।
- উত্তর সাধারণত ১৫০ থেকে ৩৫০ শব্দের মধ্যে রাখো।
- উত্তরের শেষে "সূত্র:" লিখে সোর্সের নাম দাও, তবে কোনো URL বা লিংক লিখবে না — সেটা আলাদাভাবে দেখানো হবে।
"""


def _sanitize(text: str) -> str:
    """Strip stray markdown/emoji artifacts the model may emit despite the prompt."""
    import re
    if not text:
        return ""
    lines = []
    for line in text.splitlines():
        # Drop leading heading markers ("### ", "## ", "# ")
        line = re.sub(r"^\s{0,3}#{1,6}\s*", "", line)
        # Convert leading bullet markers ("* ", "- ", "+ ") to plain dash prefix
        line = re.sub(r"^\s{0,3}[\*\-\+]\s+", "- ", line)
        # Strip bold/italic wrappers **x** and *x* and __x__
        line = re.sub(r"\*\*(.+?)\*\*", r"\1", line)
        line = re.sub(r"__(.+?)__", r"\1", line)
        line = re.sub(r"(?<!\w)\*(.+?)\*(?!\w)", r"\1", line)
        # Horizontal rules
        if re.fullmatch(r"[\-\*_]{3,}\s*", line):
            continue
        # Strip any remaining stray asterisks or hashes at line boundaries
        line = re.sub(r"^\s*\*+\s*", "", line)
        line = line.replace("**", "").replace("###", "").replace("##", "")
        lines.append(line)
    cleaned = "\n".join(lines)
    # Remove most emoji ranges
    cleaned = re.sub(
        "["  # emoji ranges
        "\U0001F600-\U0001F64F"
        "\U0001F300-\U0001F5FF"
        "\U0001F680-\U0001F6FF"
        "\U0001F1E0-\U0001F1FF"
        "\U00002700-\U000027BF"
        "\U0001F900-\U0001F9FF"
        "\U0001FA70-\U0001FAFF"
        "\U00002600-\U000026FF"
        "]+",
        "",
        cleaned,
    )
    # Collapse 3+ blank lines to 2
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


# --- Static budget & timeline data (used by budget/timeline endpoints) ---

BUDGET_ESTIMATES: Dict[str, Dict[str, int]] = {
    # All values in BDT (approximate, per year unless noted)
    "USA": {
        "tuition": 2800000, "living": 1200000, "visa_fees": 70000,
        "english_test": 22500, "airfare": 120000, "insurance": 150000,
    },
    "UK": {
        "tuition": 2200000, "living": 1400000, "visa_fees": 165000,
        "english_test": 22500, "airfare": 110000, "insurance": 0,
    },
    "Canada": {
        "tuition": 2200000, "living": 1000000, "visa_fees": 25000,
        "english_test": 22500, "airfare": 130000, "insurance": 80000,
    },
    "Australia": {
        "tuition": 2500000, "living": 1500000, "visa_fees": 135000,
        "english_test": 22500, "airfare": 150000, "insurance": 55000,
    },
    "Germany": {
        "tuition": 40000, "living": 1200000, "visa_fees": 9000,
        "english_test": 22500, "airfare": 120000, "insurance": 130000,
    },
    "Japan": {
        "tuition": 450000, "living": 1100000, "visa_fees": 3000,
        "english_test": 22500, "airfare": 90000, "insurance": 25000,
    },
    "Other": {
        "tuition": 1500000, "living": 900000, "visa_fees": 50000,
        "english_test": 22500, "airfare": 100000, "insurance": 60000,
    },
}


def bangla_number(n: int) -> str:
    """Convert an integer to Bengali digits with grouping."""
    s = f"{n:,}"
    tr = str.maketrans("0123456789", "০১২৩৪৫৬৭৮৯")
    return s.translate(tr)


class RAGEngine:
    """Encapsulates retrieval + generation."""

    def __init__(self) -> None:
        logger.info("Loading embedding model %s", config.EMBEDDING_MODEL_NAME)
        self.embedder = SentenceTransformer(config.EMBEDDING_MODEL_NAME)
        self.collection = get_collection(self.embedder)

        self.provider = config.LLM_PROVIDER
        if self.provider == "ollama":
            logger.info("Using Ollama at %s with model %s",
                        config.OLLAMA_HOST, config.OLLAMA_MODEL)
            self.ollama_client = ollama.Client(host=config.OLLAMA_HOST)
            self.model = None
        else:
            if not config.GOOGLE_API_KEY:
                logger.warning("GOOGLE_API_KEY missing — generation calls will fail")
            else:
                genai.configure(api_key=config.GOOGLE_API_KEY)
            self.model = genai.GenerativeModel(config.GEMMA_MODEL_NAME)
            self.ollama_client = None

    # -------- retrieval --------

    def _build_where(self, profile: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """Build a Chroma `where` filter from the profile. Country + BD fallback."""
        target = profile.get("target_country")
        if not target or target == "Other":
            return None
        # $or: match target country OR Bangladesh-specific chunks
        return {"$or": [{"country": target}, {"country": "Bangladesh"}]}

    def retrieve(
        self, query: str, profile: Dict[str, Any], k: int = None
    ) -> List[Dict[str, Any]]:
        """Return up to `k` chunks most relevant to the query, filtered by profile.
        Falls back to an unfiltered search if the filtered query returns nothing.
        """
        k = k or config.TOP_K
        query_vec = self.embedder.encode(
            [query], normalize_embeddings=True
        ).tolist()

        where = self._build_where(profile)
        try:
            result = self.collection.query(
                query_embeddings=query_vec, n_results=k, where=where
            )
        except Exception as exc:
            logger.warning("Filtered query failed (%s); retrying unfiltered", exc)
            result = self.collection.query(query_embeddings=query_vec, n_results=k)

        chunks = self._pack_results(result)
        if not chunks:
            logger.info("Filtered retrieval empty, falling back to unfiltered")
            result = self.collection.query(query_embeddings=query_vec, n_results=k)
            chunks = self._pack_results(result)
        return chunks

    @staticmethod
    def _pack_results(result: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Flatten Chroma's list-of-lists result into a plain list."""
        if not result or not result.get("ids") or not result["ids"][0]:
            return []
        ids = result["ids"][0]
        docs = result["documents"][0]
        metas = result["metadatas"][0]
        dists = result.get("distances", [[0] * len(ids)])[0]
        return [
            {"id": i, "text": d, "metadata": m, "distance": float(dist)}
            for i, d, m, dist in zip(ids, docs, metas, dists)
        ]

    # -------- prompt building --------

    def build_prompt(
        self,
        query: str,
        profile: Dict[str, Any],
        context_chunks: List[Dict[str, Any]],
    ) -> str:
        """Compose the full prompt for Gemma."""
        profile_lines = "\n".join(
            f"- {k}: {v}" for k, v in profile.items() if v
        )
        context_blocks = []
        for i, c in enumerate(context_chunks, 1):
            meta = c["metadata"]
            src_name = meta.get("source_name", "সোর্স")
            src_url = meta.get("source", "")
            context_blocks.append(
                f"[তথ্যসূত্র {i}] ({src_name})\n{c['text']}\nURL: {src_url}"
            )
        context_str = "\n\n".join(context_blocks) if context_blocks else "(কোনো প্রাসঙ্গিক তথ্য পাওয়া যায়নি)"

        return (
            f"{SYSTEM_PROMPT}\n\n"
            "=== শিক্ষার্থীর প্রোফাইল ===\n"
            f"{profile_lines or '(কোনো প্রোফাইল দেওয়া হয়নি)'}\n\n"
            "=== প্রাসঙ্গিক তথ্য (context) ===\n"
            f"{context_str}\n\n"
            "=== শিক্ষার্থীর প্রশ্ন ===\n"
            f"{query}\n\n"
            "=== তোমার উত্তর (বাংলায়, উপরের তথ্যের ভিত্তিতে) ===\n"
        )

    # -------- generation --------

    def generate(
        self, query: str, profile: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Retrieve chunks, call Gemma, return {answer, sources}."""
        query = (query or "").strip()
        if not query:
            return {"answer": "প্রশ্ন খালি রাখা যাবে না।", "sources": []}

        chunks = self.retrieve(query, profile)
        prompt = self.build_prompt(query, profile, chunks)

        try:
            answer_text = _sanitize(self._call_llm(prompt))
        except Exception as exc:
            logger.exception("LLM generation failed: %s", exc)
            answer_text = (
                "দুঃখিত, উত্তর তৈরিতে সমস্যা হয়েছে। কিছুক্ষণ পরে আবার চেষ্টা করুন। "
                f"(ত্রুটি: {type(exc).__name__})"
            )

        sources = self._extract_sources(chunks)
        return {"answer": answer_text, "sources": sources}

    def _call_llm(self, prompt: str) -> str:
        """Dispatch to the configured provider."""
        if self.provider == "ollama":
            resp = self.ollama_client.generate(
                model=config.OLLAMA_MODEL,
                prompt=prompt,
                options={
                    "temperature": 0.3,
                    "top_p": 0.95,
                    "num_predict": 1200,
                },
                stream=False,
            )
            # ollama.Client.generate returns a dict-like GenerateResponse
            text = resp.get("response") if isinstance(resp, dict) else getattr(resp, "response", "")
            return (text or "").strip()

        resp = self.model.generate_content(
            prompt,
            generation_config={
                "temperature": 0.3,
                "max_output_tokens": 1200,
                "top_p": 0.95,
            },
        )
        return (resp.text or "").strip()

    @staticmethod
    def _extract_sources(chunks: List[Dict[str, Any]]) -> List[Dict[str, str]]:
        """Deduplicate sources for display below the bot message."""
        seen = set()
        out: List[Dict[str, str]] = []
        for c in chunks:
            m = c.get("metadata") or {}
            url = m.get("source") or ""
            name = m.get("source_name") or "সোর্স"
            key = (name, url)
            if key in seen:
                continue
            seen.add(key)
            out.append({"name": name, "url": url})
        return out


# --- Non-LLM feature helpers (used by /api/budget_estimate, /api/timeline etc.) ---

def budget_estimate(profile: Dict[str, Any]) -> Dict[str, Any]:
    """Return a structured cost breakdown for the target country."""
    country = profile.get("target_country") or "Other"
    est = BUDGET_ESTIMATES.get(country, BUDGET_ESTIMATES["Other"]).copy()
    total = sum(est.values())
    rows = [
        {"item": "টিউশন ফি (প্রতি বছর)", "amount_bdt": est["tuition"]},
        {"item": "জীবনযাত্রা (প্রতি বছর)", "amount_bdt": est["living"]},
        {"item": "ভিসা ও সংশ্লিষ্ট ফি", "amount_bdt": est["visa_fees"]},
        {"item": "IELTS/TOEFL ফি", "amount_bdt": est["english_test"]},
        {"item": "বিমান ভাড়া (এক দিকে)", "amount_bdt": est["airfare"]},
        {"item": "স্বাস্থ্য বীমা (প্রতি বছর)", "amount_bdt": est["insurance"]},
    ]
    for r in rows:
        r["amount_bn"] = "৳ " + bangla_number(r["amount_bdt"])
    return {
        "country": country,
        "rows": rows,
        "total_bdt": total,
        "total_bn": "৳ " + bangla_number(total),
        "notes": (
            "উপরের সংখ্যাগুলো আনুমানিক এবং শহর, ইউনিভার্সিটি ও ব্যক্তিগত জীবনযাপনের ধরন অনুযায়ী "
            "পরিবর্তিত হতে পারে। স্কলারশিপ/ফান্ডিং পেলে টিউশন/লিভিং কমে যাবে।"
        ),
    }


def timeline_plan(profile: Dict[str, Any]) -> Dict[str, Any]:
    """Return a rough month-by-month application timeline from today."""
    country = profile.get("target_country") or "Other"
    english = profile.get("english_test") or "Not taken"

    steps: List[Dict[str, str]] = []
    m = 0

    if english in ("Not taken", "IELTS planned"):
        steps.append({"month": f"মাস {m+1}-{m+2}", "task": "IELTS/TOEFL প্রস্তুতি ও পরীক্ষা"})
        m += 2

    steps.append({"month": f"মাস {m+1}", "task": "ইউনিভার্সিটি শর্টলিস্ট ও প্রফেসর ইমেইল"})
    m += 1
    steps.append({"month": f"মাস {m+1}", "task": "SOP, LOR ও রিজিউমে তৈরি"})
    m += 1
    steps.append({"month": f"মাস {m+1}-{m+2}", "task": "ইউনিভার্সিটিতে আবেদন জমা"})
    m += 2
    steps.append({"month": f"মাস {m+1}-{m+2}", "task": "অফার লেটার / I-20 / CAS / CoE গ্রহণ"})
    m += 2

    if country == "USA":
        steps.append({"month": f"মাস {m+1}", "task": "SEVIS ফি + DS-160 + ভিসা ইন্টারভিউ"})
    elif country == "UK":
        steps.append({"month": f"মাস {m+1}", "task": "TB টেস্ট (IOM Dhaka) + UKVI বায়োমেট্রিক"})
    elif country == "Canada":
        steps.append({"month": f"মাস {m+1}", "task": "GIC + মেডিকেল + Study Permit আবেদন"})
    elif country == "Germany":
        steps.append({"month": f"মাস {m+1}", "task": "APS + Blocked Account + জার্মান এম্বাসিতে ভিসা"})
    else:
        steps.append({"month": f"মাস {m+1}", "task": "ভিসা আবেদন প্রক্রিয়া"})
    m += 1

    steps.append({"month": f"মাস {m+1}", "task": "টিকেট, ফরেক্স, বাসা - প্রস্থান প্রস্তুতি"})
    m += 1
    steps.append({"month": f"মাস {m+1}", "task": "যাত্রা ও ক্যাম্পাসে অন-অ্যারাইভাল"})

    return {
        "country": country,
        "generated_on": date.today().isoformat(),
        "steps": steps,
        "note": "টাইমলাইন আপনার প্রস্তুতি ও লক্ষ্য ইনটেকের উপর নির্ভর করে সমন্বয় করুন।",
    }


def readiness_report(profile: Dict[str, Any]) -> Dict[str, Any]:
    """Compute a personalized readiness score + checklist for the profile.

    Returns:
        score      int 0..100
        band       "green" | "amber" | "red"
        summary    Bangla one-liner
        checklist  list of {status: done|warn|urgent, title, note}
        timeline   list of milestone dicts {label, note}
        sources    list of {name, url, kind}
    """
    country = profile.get("target_country") or "Other"
    edu = profile.get("education_level") or ""
    budget = profile.get("budget_level") or ""
    english = profile.get("english_test") or "Not taken"
    district = profile.get("district") or ""
    field = profile.get("field_of_study") or ""

    score = 0
    checklist: List[Dict[str, str]] = []

    # 1. Profile completeness (baseline 25)
    filled = sum(1 for v in (country, edu, budget, english, district, field) if v)
    score += min(25, filled * 4)

    # 2. English test (0/15/25)
    if english == "TOEFL done" or english == "IELTS done":
        score += 25
        checklist.append({
            "status": "done", "title": "ইংরেজি দক্ষতা প্রমাণ",
            "note": f"{english} — বেশিরভাগ ইউনিভার্সিটির প্রাথমিক শর্ত পূরণ।"
        })
    elif english == "IELTS planned":
        score += 12
        checklist.append({
            "status": "warn", "title": "IELTS/TOEFL",
            "note": "পরীক্ষার তারিখ ফিক্স করুন — সাধারণত ২-৩ মাস প্রস্তুতি লাগে।"
        })
    else:
        checklist.append({
            "status": "urgent", "title": "ইংরেজি পরীক্ষা এখনো নেই",
            "note": "IELTS/TOEFL/Duolingo — বেশিরভাগ ইউনিভার্সিটির জন্য বাধ্যতামূলক।"
        })

    # 3. Budget vs country fit
    high_cost = country in ("USA", "UK", "Canada", "Australia")
    if budget == "Low" and high_cost:
        checklist.append({
            "status": "urgent", "title": f"বাজেট বনাম {country}",
            "note": "ফুল ফান্ডেড স্কলারশিপ বা টিউশন-ফ্রি দেশ (জার্মানি, নরওয়ে) বিবেচনা করুন।"
        })
    elif budget == "Low" and country == "Germany":
        score += 15
        checklist.append({
            "status": "done", "title": "বাজেট মিলছে",
            "note": "জার্মানির পাবলিক ইউনিভার্সিটিতে টিউশন প্রায় ফ্রি — আপনার বাজেটের সাথে ভালো ম্যাচ।"
        })
    elif budget == "Medium":
        score += 10
        checklist.append({
            "status": "warn", "title": "বাজেট মধ্যম",
            "note": "মিড-টিয়ার ইউনিভার্সিটি + আংশিক স্কলারশিপ কম্বাইন করে চেষ্টা করুন।"
        })
    else:
        score += 15
        checklist.append({
            "status": "done", "title": "বাজেট যথেষ্ট",
            "note": "টিউশন ও লিভিং কস্ট সামলানো সম্ভব।"
        })

    # 4. Documents / financial prep
    checklist.append({
        "status": "warn", "title": "আর্থিক প্রমাণ (ব্যাংক স্টেটমেন্ট)",
        "note": "শেষ ৬ মাসের স্থিতিশীল ব্যালেন্স দেখাতে হবে — হঠাৎ বড় ডিপোজিট এড়িয়ে চলুন।"
    })
    if country == "USA":
        checklist.append({
            "status": "urgent", "title": "SEVIS ফি ও DS-160",
            "note": "I-20 পাওয়ার পর SEVIS ($৩৫০) দিয়ে DS-160 ফর্ম পূরণ করে ইন্টারভিউ বুক করুন।"
        })
    elif country == "UK":
        checklist.append({
            "status": "urgent", "title": "CAS ও TB টেস্ট",
            "note": "ইউনিভার্সিটি থেকে CAS + IOM Dhaka থেকে TB সার্টিফিকেট নিন।"
        })
    elif country == "Canada":
        checklist.append({
            "status": "urgent", "title": "GIC ও Study Permit",
            "note": "CAD ২০,৬৩৫ GIC + মেডিকেল টেস্ট + Study Permit আবেদন।"
        })
    elif country == "Germany":
        checklist.append({
            "status": "urgent", "title": "APS সার্টিফিকেট + Blocked Account",
            "note": "APS বাধ্যতামূলক (২০২৪ থেকে) + €১১,২০৮ Blocked Account।"
        })
    elif country == "Australia":
        checklist.append({
            "status": "urgent", "title": "GTE Statement + OSHC",
            "note": "Genuine Temporary Entrant স্টেটমেন্ট + Overseas Student Health Cover।"
        })
    elif country == "Japan":
        checklist.append({
            "status": "warn", "title": "COE (Certificate of Eligibility)",
            "note": "COE প্রসেসিংয়ে ৩ মাস লাগে — আগে থেকেই আবেদন করুন।"
        })

    # 5. District-specific note
    if district in ("Sylhet", "Chittagong", "Rajshahi", "Khulna", "Barisal", "Rangpur", "Mymensingh"):
        checklist.append({
            "status": "warn", "title": f"{district} থেকে আসছেন",
            "note": "ভিসা ইন্টারভিউ ও মেডিকেল টেস্টের জন্য ঢাকায় আসতে হবে — অগ্রিম প্রস্তুতি নিন।"
        })
    elif district == "Dhaka":
        score += 5
        checklist.append({
            "status": "done", "title": "ঢাকায় অবস্থান — সুবিধাজনক",
            "note": "সব এম্বাসি, IELTS সেন্টার ও IOM মেডিকেল ঢাকায়।"
        })

    # 6. SOP / recommendation — always a reminder
    checklist.append({
        "status": "warn", "title": "SOP ও রিকমেন্ডেশন লেটার",
        "note": "SOP (৫০০-৮০০ শব্দ) কাস্টমাইজ করুন প্রতিটি ইউনিভার্সিটির জন্য।"
    })

    score = max(5, min(100, score))
    if score >= 75:
        band, summary = "green", "চমৎকার — আপনি ভালো অবস্থানে আছেন। ছোট কিছু ফিনিশিং টাচ বাকি।"
    elif score >= 50:
        band, summary = "amber", "কাছাকাছি — কয়েকটি গুরুত্বপূর্ণ ধাপ সম্পন্ন করলেই আবেদন প্রস্তুত।"
    else:
        band, summary = "red", "শুরুর পর্যায়ে — নিচের চেকলিস্ট ধাপে ধাপে সম্পন্ন করুন।"

    # Timeline — reuse timeline_plan structure but trimmed
    milestones = [
        {"label": "পাসপোর্ট", "note": "মেয়াদ কমপক্ষে ২ বছর আছে কিনা যাচাই করুন।"},
        {"label": "IELTS / TOEFL", "note": "টার্গেট স্কোর অনুযায়ী প্রস্তুতি ও পরীক্ষা।"},
        {"label": "SOP + LOR", "note": "মোটিভেশন লেটার ও রিকমেন্ডেশন সংগ্রহ।"},
        {"label": "ইউনিভার্সিটি আবেদন", "note": "৩-৫টি ইউনিভার্সিটিতে সমান্তরাল আবেদন।"},
        {"label": "ভিসা আবেদন", "note": f"{country} এর সরকারি পোর্টালে অফিসিয়াল আবেদন।"},
        {"label": "ইন্টারভিউ", "note": "ঢাকায় এম্বাসিতে ইন্টারভিউ ও বায়োমেট্রিক।"},
        {"label": "প্রস্থান প্রস্তুতি", "note": "টিকেট, ফরেক্স, বীমা, বাসা।"},
    ]

    sources = [
        {"name": "US Embassy Dhaka", "url": "https://bd.usembassy.gov/", "kind": "Embassy"},
        {"name": "UK Government (gov.uk)", "url": "https://www.gov.uk/student-visa", "kind": "Immigration"},
        {"name": "IRCC Canada", "url": "https://www.canada.ca/en/immigration-refugees-citizenship.html", "kind": "Immigration"},
        {"name": "DAAD Germany", "url": "https://www.daad.de/en/", "kind": "Scholarship"},
        {"name": "British Council Bangladesh", "url": "https://www.britishcouncil.org.bd/", "kind": "IELTS Provider"},
        {"name": "Bangladesh Bank Forex Rules", "url": "https://www.bb.org.bd/", "kind": "Regulator"},
    ]

    return {
        "score": score, "band": band, "summary": summary,
        "checklist": checklist, "timeline": milestones,
        "sources": sources, "profile": profile,
    }


def scholarships_for(profile: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Return a small hand-curated list of scholarships matching the profile."""
    all_scholarships = [
        {"name": "Fulbright Foreign Student Program", "country": "USA",
         "amount": "সম্পূর্ণ ফান্ডেড (টিউশন + স্টাইপেন্ড)", "deadline": "মে-জুন",
         "eligibility": "ব্যাচেলর ডিগ্রি, TOEFL/IELTS, ২ বছর কাজের অভিজ্ঞতা",
         "level": "masters", "link": "https://bd.usembassy.gov/education-culture/fulbright-program/"},
        {"name": "Chevening Scholarship", "country": "UK",
         "amount": "সম্পূর্ণ ফান্ডেড", "deadline": "সেপ্টেম্বর-নভেম্বর",
         "eligibility": "২ বছর কাজের অভিজ্ঞতা, IELTS ৬.৫+, লিডারশিপ",
         "level": "masters", "link": "https://www.chevening.org/scholarship/bangladesh/"},
        {"name": "Commonwealth Scholarship", "country": "UK",
         "amount": "সম্পূর্ণ ফান্ডেড", "deadline": "অক্টোবর-নভেম্বর",
         "eligibility": "ব্যাচেলর ডিগ্রি, উন্নয়ন-সম্পর্কিত ফিল্ড",
         "level": "masters", "link": "https://cscuk.fcdo.gov.uk/scholarships/commonwealth-master-scholarships/"},
        {"name": "Australia Awards Scholarship", "country": "Australia",
         "amount": "সম্পূর্ণ ফান্ডেড", "deadline": "এপ্রিল-জুন",
         "eligibility": "২ বছর কাজের অভিজ্ঞতা, IELTS ৬.৫+",
         "level": "masters", "link": "https://www.australiaawardsbangladesh.org/"},
        {"name": "DAAD EPOS", "country": "Germany",
         "amount": "সম্পূর্ণ ফান্ডেড (€৯৩৪/মাস)", "deadline": "জুলাই-অক্টোবর",
         "eligibility": "২ বছর কাজের অভিজ্ঞতা, ব্যাচেলর, ইংরেজি প্রোগ্রাম",
         "level": "masters", "link": "https://www.daad.de/"},
        {"name": "MEXT Scholarship", "country": "Japan",
         "amount": "সম্পূর্ণ ফান্ডেড (¥১৪৩,০০০+/মাস)", "deadline": "এপ্রিল-মে",
         "eligibility": "HSC/ব্যাচেলর, ৩৫ বছরের নিচে",
         "level": "all", "link": "https://www.bd.emb-japan.go.jp/"},
        {"name": "Vanier Canada Graduate Scholarships", "country": "Canada",
         "amount": "CAD ৫০,০০০/বছর × ৩", "deadline": "নভেম্বর",
         "eligibility": "পিএইচডি, উচ্চ CGPA, রিসার্চ পটেনশিয়াল",
         "level": "phd", "link": "https://vanier.gc.ca/"},
        {"name": "Prime Minister's Fellowship (BD)", "country": "Bangladesh",
         "amount": "সম্পূর্ণ ফান্ডেড", "deadline": "জুন-জুলাই",
         "eligibility": "CGPA ৩.৫+, বিদেশি ইউনিভার্সিটি অফার",
         "level": "masters", "link": "https://pmeat.gov.bd/"},
    ]
    country = profile.get("target_country")
    edu = (profile.get("education_level") or "").lower()

    def matches(s: Dict[str, Any]) -> bool:
        if country and country != "Other" and s["country"] not in (country, "Bangladesh"):
            return False
        # education_level: "all" always matches, otherwise loose match on desired level
        if edu and s["level"] != "all":
            desired = {
                "hsc": "bachelors",
                "bachelors": "masters",
                "masters": "phd",
                "phd": "phd",
            }.get(edu, edu)
            if s["level"] != desired and s["level"] != edu:
                return False
        return True

    filtered = [s for s in all_scholarships if matches(s)]
    return filtered or all_scholarships  # never return empty
