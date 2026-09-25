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
import logging
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from functools import lru_cache
from typing import Literal, Optional

import torch
import uvicorn
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from sentence_transformers import SentenceTransformer
from supabase import create_client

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


def passes_filters(row: dict, request: "MatchRequest") -> bool:
    if request.job_type == "on_campus" and row.get("on_campus") is not True:
        return False
    if request.job_type == "off_campus" and row.get("on_campus") is not False:
        return False
    if request.funding == "work_study" and row.get("is_work_study") is not True:
        return False
    if request.funding == "non_work_study" and row.get("is_work_study") is not False:
        return False
    if request.min_pay is not None:
        # A job qualifies when the top of its pay range reaches the requested rate.
        top = row.get("pay_max") if row.get("pay_max") is not None else row.get("pay_min")
        if top is None or float(top) < request.min_pay:
            return False
    return True


@asynccontextmanager
async def lifespan(app: FastAPI):
    loop = asyncio.get_running_loop()
    state["model"] = await loop.run_in_executor(model_executor, load_model)
    state["supabase"] = create_client(SUPABASE_URL, SUPABASE_KEY)
    log.info("Startup complete.")
    yield
    state.clear()
    model_executor.shutdown(wait=False)
    io_executor.shutdown(wait=False)


app = FastAPI(lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


class MatchRequest(BaseModel):
    resume: str
    job_type: Literal["all", "on_campus", "off_campus"] = "all"
    funding: Literal["all", "work_study", "non_work_study"] = "all"
    min_pay: Optional[float] = Field(default=None, ge=0)
    offset: int = Field(default=0, ge=0)
    limit: int = Field(default=10, ge=1, le=MAX_PAGE_SIZE)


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
    search_score: float


class MatchResponse(BaseModel):
    matches: list[JobMatch]
    offset: int
    total: int  # matches remaining after filters, across all pages
    has_more: bool


@app.get("/")
async def health():
    return {"status": "ok", "model_loaded": "model" in state}


@app.post("/api/match", response_model=MatchResponse)
async def match(request: MatchRequest):
    resume = request.resume.strip()
    if not resume:
        raise HTTPException(status_code=400, detail="Resume text is empty.")

    loop = asyncio.get_running_loop()
    embedding = await loop.run_in_executor(model_executor, embed, resume)

    try:
        rows = await asyncio.wait_for(
            loop.run_in_executor(io_executor, query_matches, embedding), timeout=15
        )
    except asyncio.TimeoutError:
        raise HTTPException(status_code=504, detail="Supabase query timed out.")
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"Supabase query failed: {e}")

    filtered = [row for row in rows if passes_filters(row, request)]
    page = filtered[request.offset : request.offset + request.limit]

    fields = set(JobMatch.model_fields if hasattr(JobMatch, "model_fields") else JobMatch.__fields__)
    matches = [
        JobMatch(
            **{k: v for k, v in row.items() if k in fields and v is not None and k != "search_score"},
            search_score=round(row.get("search_score", row.get("similarity", 0.0)), 4),
        )
        for row in page
    ]
    return MatchResponse(
        matches=matches,
        offset=request.offset,
        total=len(filtered),
        has_more=request.offset + len(page) < len(filtered),
    )


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000, workers=1, reload=False)
