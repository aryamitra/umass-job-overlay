import os

# Must be set before torch / tokenizers are imported. On macOS, PyTorch's OpenMP
# pool, Accelerate (vecLib) and the HF tokenizers' Rust pool can deadlock when the
# model is called from a worker thread other than the one that loaded it.
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"

import asyncio
import json
import time
from collections import defaultdict, deque
import logging
import re
from datetime import date, timedelta
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from functools import lru_cache
from typing import Literal, Optional

import numpy as np
import torch
import uvicorn
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from sentence_transformers import SentenceTransformer
from supabase import create_client

from skills import extract_skills

# Load .env file
load_dotenv()

torch.set_num_threads(1)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("job-matcher")

SUPABASE_URL = os.getenv("SUPABASE_URL")
SUPABASE_KEY = os.getenv("SUPABASE_KEY")

MODEL_NAME = "all-MiniLM-L6-v2"
# Ranked candidates pulled from Supabase per request. Filters and pagination are
# applied to this pool in Python, so match_umass_jobs() needs no new parameters.
# Keep it >= the number of rows in umass_jobs so every job is reachable via "Load More".
CANDIDATE_POOL = 1000
MAX_PAGE_SIZE = 25

# --- abuse limits -------------------------------------------------------------
# The embedding model is one CPU thread, so unbounded input or request volume lets
# one client starve everyone. MiniLM only reads ~256 tokens (about 1,000 characters).
MAX_RESUME_CHARS = 20_000
RATE_LIMIT = int(os.getenv("RATE_LIMIT_PER_MINUTE", "30"))  # new searches per IP per minute
PAGE_RATE_LIMIT = RATE_LIMIT * 5  # "Load more" pages are cheap (embedding cached), so they get a looser, separate budget
MAX_IN_FLIGHT = 8                                           # concurrent /api/match calls
# Comma-separated site origins allowed to call the API in production, e.g.
# ALLOWED_ORIGINS=https://aryamitra.me. Unset = localhost only (development).
ALLOWED_ORIGINS = [o.strip() for o in os.getenv("ALLOWED_ORIGINS", "").split(",") if o.strip()]
# Set TRUST_PROXY=1 only behind a reverse proxy you control (it supplies X-Forwarded-For).
TRUST_PROXY = os.getenv("TRUST_PROXY") == "1"
# Postings older than this are stale / reposted ghosts. The scraper prunes them too;
# this keeps rows from an old scrape from showing up between runs.
MAX_POSTING_AGE_DAYS = 90
# How strongly jobs the user marked "not a fit" push the ranking away from similar jobs.
REJECT_WEIGHT = 0.6

HIRING_PERIODS = {
    "fall_only": "fall semester only",
    "spring_only": "spring semester only",
    "summer": "summer",
    "academic_year": "academic year",
    "entire_year": "entire year",
}

# Every model call (load, warm-up, encode) runs on this one dedicated thread, so
# torch never sees a different thread than the one it was initialised on and the
# asyncio event loop is never blocked.
model_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="model")
io_executor = ThreadPoolExecutor(max_workers=4, thread_name_prefix="supabase")

state = {}


def load_model() -> SentenceTransformer:
    log.info("Loading %s on CPU (first run downloads ~90 MB)...", MODEL_NAME)
    # Force CPU: MPS on Apple Silicon hangs when used off the main thread.
    model = SentenceTransformer(MODEL_NAME, device="cpu")
    model.encode("warm-up", show_progress_bar=False)
    log.info("Model ready.")
    return model


# "Load More" re-sends the same resume for every page; caching skips re-encoding it.
# Only ever called from model_executor (a single thread), so the cache is not contended.
@lru_cache(maxsize=64)
def _embed_cached(text: str) -> tuple[float, ...]:
    return tuple(state["model"].encode(text, show_progress_bar=False).tolist())


def embed(text: str) -> list[float]:
    return list(_embed_cached(text))


def query_matches(embedding: list[float]) -> list[dict]:
    response = state["supabase"].rpc(
        "match_umass_jobs",
        {"query_embedding": embedding, "match_count": CANDIDATE_POOL},
    ).execute()
    return response.data or []


BROWSE_COLUMNS = (
    "job_id,title,department,description,short_description,skills,is_work_study,on_campus,"
    "url,apply_url,contact_email,mailto_url,pay_min,pay_max,pay_is_estimated,hours_per_week,"
    "hiring_period,city,posted_date,deadline,remote_friendly,on_bus_route,last_seen"
)


def browse_jobs() -> list[dict]:
    """Every job, with no similarity score. Used when the visitor searches without a resume."""
    response = state["supabase"].table("umass_jobs").select(BROWSE_COLUMNS).limit(CANDIDATE_POOL).execute()
    return response.data or []


def sort_rows(rows: list[dict], sort: str) -> list[dict]:
    """Order filtered jobs. "relevance" keeps the similarity ranking that rank_matches produced."""
    if sort == "newest":
        return sorted(rows, key=lambda r: str(r.get("posted_date") or ""), reverse=True)
    if sort == "pay_high":
        return sorted(rows, key=lambda r: float(r.get("pay_max") if r.get("pay_max") is not None else r.get("pay_min") or 0), reverse=True)
    if sort == "hours_low":
        return sorted(rows, key=lambda r: (hours_range(r.get("hours_per_week")) or (1e9, 1e9))[0])
    return rows


@lru_cache(maxsize=32)
def _rejected_centroid(job_ids: tuple[str, ...]) -> Optional[tuple[float, ...]]:
    """Mean embedding of the jobs the user marked "not a fit" (the client only sends their IDs)."""
    rows = state["supabase"].table("umass_jobs").select("embedding").in_("job_id", list(job_ids)).execute().data or []
    vectors = [json.loads(r["embedding"]) if isinstance(r["embedding"], str) else r["embedding"] for r in rows if r.get("embedding")]
    if not vectors:
        return None
    return tuple(np.mean(np.array(vectors, dtype=float), axis=0).tolist())


def rank_matches(embedding: list[float], rejected_ids: list[str]) -> list[dict]:
    """Rank jobs for a resume, steering away from jobs the user rejected (Rocchio-style relevance feedback).

    Ordering uses `resume - w * mean(rejected)`; the displayed score is always the plain
    resume-to-job similarity so it stays honest.
    """
    scored = query_matches(embedding)
    if not rejected_ids:
        return scored
    try:
        centroid = _rejected_centroid(tuple(sorted(set(rejected_ids))))
    except Exception as e:
        log.warning("Could not load rejected-job embeddings, ranking without feedback: %s", e)
        return scored
    if centroid is None:
        return scored

    adjusted = np.array(embedding) - REJECT_WEIGHT * np.array(centroid)
    adjusted = (adjusted / (np.linalg.norm(adjusted) or 1.0)).tolist()
    order = {row["job_id"]: rank for rank, row in enumerate(query_matches(adjusted))}
    return sorted(scored, key=lambda row: order.get(row["job_id"], len(order)))


NUMBER_RE = re.compile(r"\d+(?:\.\d+)?")


def hours_range(text: Optional[str]) -> Optional[tuple[float, float]]:
    numbers = [float(n) for n in NUMBER_RE.findall(text or "")]
    return (min(numbers), max(numbers)) if numbers else None


def reject_reason(row: dict, request: "MatchRequest", today: date) -> Optional[str]:
    """Why a job is hidden, or None to show it. Filters are hard: a job that doesn't
    say (unknown pay, hours, city...) is hidden too rather than given the benefit of the doubt."""
    if row.get("job_id") in request.hidden_ids:
        return "not_a_fit"

    deadline = row.get("deadline")
    if deadline and date.fromisoformat(str(deadline)[:10]) < today:
        return "expired"
    posted = row.get("posted_date")
    if posted and (today - date.fromisoformat(str(posted)[:10])) > timedelta(days=MAX_POSTING_AGE_DAYS):
        return "stale"

    if request.job_type == "on_campus" and row.get("on_campus") is not True:
        return "job_type"
    if request.job_type == "off_campus" and row.get("on_campus") is not False:
        return "job_type"
    if request.funding == "work_study" and row.get("is_work_study") is not True:
        return "funding"
    if request.funding == "non_work_study" and row.get("is_work_study") is not False:
        return "funding"

    if request.min_pay is not None or request.listed_pay_only:
        if row.get("pay_is_estimated") is not False and request.listed_pay_only:
            return "pay"  # no pay listed on the posting; the stored number is only an estimate
        # A job qualifies when the top of its pay range reaches the requested rate.
        top = row.get("pay_max") if row.get("pay_max") is not None else row.get("pay_min")
        if request.min_pay is not None and (top is None or float(top) < request.min_pay):
            return "pay"

    if request.max_hours is not None:
        hours = hours_range(row.get("hours_per_week"))
        # Hours the job needs at minimum must fit within what the student can give.
        if hours is None or hours[0] > request.max_hours:
            return "hours"

    if request.min_hours is not None:
        hours = hours_range(row.get("hours_per_week"))
        # The job must be able to offer at least this many hours.
        if hours is None or hours[1] < request.min_hours:
            return "hours"

    if request.bus_route == "on_route" and row.get("on_bus_route") is not True:
        return "bus_route"  # "Not sure" postings are hidden too: a dealbreaker stays a dealbreaker

    if request.hiring_period != "all":
        period = (row.get("hiring_period") or "").lower()
        if HIRING_PERIODS[request.hiring_period] not in period:
            return "hiring_period"

    if request.remote == "remote_only" and not row.get("remote_friendly"):
        return "remote"
    if request.remote == "in_person_only" and row.get("remote_friendly"):
        return "remote"

    if request.city:
        city = (row.get("city") or "").lower()
        if request.city.lower() not in city:
            return "city"

    if request.keywords or request.exclude_keywords:
        haystack = " ".join(str(row.get(k) or "") for k in ("title", "department", "description")).lower()
        if any(word in haystack for word in request.exclude_keywords):
            return "keyword"
        if not all(word in haystack for word in request.keywords):
            return "no_keyword_match"
    return None


@asynccontextmanager
async def lifespan(app: FastAPI):
    if not SUPABASE_URL or not SUPABASE_KEY:
        raise RuntimeError(
            "SUPABASE_URL and SUPABASE_KEY are not set. Copy .env.example to .env "
            "and fill in your Supabase project values."
        )
    loop = asyncio.get_running_loop()
    state["model"] = await loop.run_in_executor(model_executor, load_model)
    state["supabase"] = create_client(SUPABASE_URL, SUPABASE_KEY)
    log.info("Startup complete.")
    yield
    state.clear()
    model_executor.shutdown(wait=False)
    io_executor.shutdown(wait=False)


# No interactive docs / OpenAPI schema: they hand out a map of the API.
app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_origin_regex=None if ALLOWED_ORIGINS else r"^https?://(localhost|127\.0\.0\.1)(:\d+)?$",
    allow_methods=["GET", "POST"],
    allow_headers=["*"],  # no cookies or credentials involved; the origin list is the real gate
)

_hits: dict[str, deque] = defaultdict(deque)
_in_flight = 0


def client_ip(request: Request) -> str:
    if TRUST_PROXY:
        forwarded = request.headers.get("x-forwarded-for", "")
        if forwarded:
            return forwarded.split(",")[-1].strip()  # last hop = the one our proxy saw
    return request.client.host if request.client else "unknown"


def check_rate_limit(ip: str, paging: bool = False) -> None:
    """Sliding one-minute window per client IP, kept in memory. New searches and page
    turns have separate budgets so scrolling through results can't lock a user out."""
    limit = PAGE_RATE_LIMIT if paging else RATE_LIMIT
    now = time.monotonic()
    window = _hits[f"{ip}|page" if paging else ip]
    while window and now - window[0] > 60:
        window.popleft()
    if len(window) >= limit:
        retry = max(1, int(60 - (now - window[0])))
        raise HTTPException(status_code=429, detail="Too many searches. Please wait a moment.", headers={"Retry-After": str(retry)})
    window.append(now)
    if len(_hits) > 5000:  # forget idle clients so the table can't grow without bound
        for key in [k for k, v in _hits.items() if not v or now - v[-1] > 60]:
            del _hits[key]


class MatchRequest(BaseModel):
    resume: str = Field(default="", max_length=MAX_RESUME_CHARS)  # empty = browse without matching
    sort: Literal["relevance", "newest", "pay_high", "hours_low"] = "relevance"
    keywords: list[str] = Field(default_factory=list, max_length=10)
    min_hours: Optional[float] = Field(default=None, ge=0)
    bus_route: Literal["all", "on_route"] = "all"
    job_type: Literal["all", "on_campus", "off_campus"] = "all"
    funding: Literal["all", "work_study", "non_work_study"] = "all"
    min_pay: Optional[float] = Field(default=None, ge=0)
    listed_pay_only: bool = False
    max_hours: Optional[float] = Field(default=None, ge=0)
    hiring_period: Literal["all", "fall_only", "spring_only", "summer", "academic_year", "entire_year"] = "all"
    remote: Literal["all", "remote_only", "in_person_only"] = "all"
    city: Optional[str] = Field(default=None, max_length=60)
    exclude_keywords: list[str] = Field(default_factory=list, max_length=20)
    # Jobs the user marked "not a fit": rejected_job_ids are hidden AND steer the ranking away
    # from similar jobs; hidden_job_ids (rejected for pay/hours/etc.) are only hidden.
    rejected_job_ids: list[str] = Field(default_factory=list, max_length=200)
    hidden_job_ids: list[str] = Field(default_factory=list, max_length=200)
    offset: int = Field(default=0, ge=0)
    limit: int = Field(default=10, ge=1, le=MAX_PAGE_SIZE)


    @property
    def hidden_ids(self) -> set[str]:
        return set(self.rejected_job_ids) | set(self.hidden_job_ids)


class JobMatch(BaseModel):
    job_id: Optional[str] = None
    title: str
    department: str
    description: str
    short_description: Optional[str] = None
    skills: list[str] = []
    is_work_study: Optional[bool] = None
    on_campus: Optional[bool] = None
    url: Optional[str] = None
    apply_url: Optional[str] = None
    contact_email: Optional[str] = None
    mailto_url: Optional[str] = None
    pay_min: Optional[float] = None
    pay_max: Optional[float] = None
    pay_is_estimated: Optional[bool] = None
    hours_per_week: Optional[str] = None
    hiring_period: Optional[str] = None
    city: Optional[str] = None
    posted_date: Optional[str] = None
    deadline: Optional[str] = None
    remote_friendly: Optional[bool] = None
    last_seen: Optional[str] = None
    matched_skills: list[str] = []
    missing_skills: list[str] = []
    on_bus_route: Optional[bool] = None
    search_score: Optional[float] = None  # None when browsing without a resume


class MatchResponse(BaseModel):
    matches: list[JobMatch]
    offset: int
    total: int  # matches remaining after filters, across all pages
    has_more: bool
    hidden_by: dict[str, int] = {}  # jobs removed by each filter, so a dealbreaker's effect is visible


@app.get("/")
async def health():
    return {"status": "ok", "model_loaded": "model" in state}


@app.post("/api/match", response_model=MatchResponse)
async def match(request: MatchRequest, http_request: Request):
    global _in_flight
    check_rate_limit(client_ip(http_request), paging=request.offset > 0)
    if _in_flight >= MAX_IN_FLIGHT:
        raise HTTPException(status_code=503, detail="The matcher is busy. Try again in a few seconds.", headers={"Retry-After": "5"})
    _in_flight += 1
    try:
        return await run_match(request)
    finally:
        _in_flight -= 1


async def run_match(request: MatchRequest) -> MatchResponse:
    resume = request.resume.strip()
    if not resume and request.sort == "relevance":
        request.sort = "newest"  # nothing to rank by similarity, so show newest first

    request.keywords = [w.strip().lower()[:40] for w in request.keywords if w.strip()]
    request.exclude_keywords = [w.strip().lower()[:40] for w in request.exclude_keywords if w.strip()]
    request.rejected_job_ids = [i[:40] for i in request.rejected_job_ids]
    request.hidden_job_ids = [i[:40] for i in request.hidden_job_ids]
    request.city = (request.city or "").strip() or None

    loop = asyncio.get_running_loop()
    try:
        if resume:
            embedding = await loop.run_in_executor(model_executor, embed, resume)
            fetch = loop.run_in_executor(io_executor, rank_matches, embedding, request.rejected_job_ids)
        else:
            fetch = loop.run_in_executor(io_executor, browse_jobs)
        rows = await asyncio.wait_for(fetch, timeout=15)
    except asyncio.TimeoutError:
        raise HTTPException(status_code=504, detail="Supabase query timed out.")
    except Exception as e:
        log.error("Supabase query failed: %s", e)  # detail stays in the server log, not the response
        raise HTTPException(status_code=502, detail="The job database is unavailable. Please try again.")

    today = date.today()
    filtered, hidden_by = [], {}
    for row in rows:
        reason = reject_reason(row, request, today)
        if reason:
            hidden_by[reason] = hidden_by.get(reason, 0) + 1
        else:
            filtered.append(row)
    filtered = sort_rows(filtered, request.sort)
    page = filtered[request.offset : request.offset + request.limit]

    resume_skills = set(extract_skills(resume))
    fields = set(JobMatch.model_fields if hasattr(JobMatch, "model_fields") else JobMatch.__fields__)
    matches = []
    for row in page:
        job_skills = row.get("skills") or []
        matches.append(JobMatch(
            **{k: v for k, v in row.items() if k in fields and v is not None and k != "search_score"},
            matched_skills=[s for s in job_skills if s in resume_skills],
            missing_skills=[s for s in job_skills if s not in resume_skills] if resume else [],
            search_score=round(row["search_score"], 4) if row.get("search_score") is not None else None,
        ))
    return MatchResponse(
        matches=matches,
        offset=request.offset,
        total=len(filtered),
        has_more=request.offset + len(page) < len(filtered),
        hidden_by=hidden_by,
    )


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000, workers=1, reload=False)
