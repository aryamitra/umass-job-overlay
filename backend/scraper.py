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

import argparse
import hashlib
import json
import logging
import re
import sys
import threading
import time
from datetime import date, datetime, timedelta, timezone
from concurrent.futures import ThreadPoolExecutor
from typing import Optional
from urllib.parse import parse_qs, quote, urljoin, urlparse

import requests
import torch
from bs4 import BeautifulSoup, Tag
from sentence_transformers import SentenceTransformer, util
from dotenv import load_dotenv
from supabase import create_client

from skills import extract_skills

load_dotenv()
torch.set_num_threads(1)

# lxml's C parser is several times faster than the pure-Python html.parser.
try:
    import lxml  # noqa: F401
    PARSER = "lxml"
except ImportError:
    PARSER = "html.parser"

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("scraper")

# The scraper writes, so it needs the secret service_role key (bypasses RLS). Keep it
# in .env only; the API and frontend must never see it.
SUPABASE_URL = os.getenv("SUPABASE_URL")
SUPABASE_KEY = os.getenv("SUPABASE_SERVICE_KEY")
TABLE = "umass_jobs"

BASE_URL = "https://yes.umass.edu"
SEARCH_URL = f"{BASE_URL}/portal/jobsearch?cmd=search"

# Candidate JSON endpoints tried when the search page renders its table client-side.
JSON_ENDPOINTS = [
    f"{BASE_URL}/portal/jobsearch/results",
    f"{BASE_URL}/portal/jobsearch/search",
    f"{BASE_URL}/api/jobs",
    f"{BASE_URL}/api/jobsearch",
]

# Standard fallback payload POSTed to the JSON endpoints / search form.
FALLBACK_PAYLOAD = {
    "keywords": "",
    "department": "",
    "workStudy": "",
    "page": 1,
    "pageSize": 500,
    "sort": "postedDate",
    "direction": "desc",
}

MODEL_NAME = "all-MiniLM-L6-v2"
DETAIL_WORKERS = 6    # posting pages fetched in parallel
REQUEST_DELAY = 0.2   # per-worker pause between requests, to stay polite
UPSERT_CHUNK = 100

# Fallbacks so filterable columns are never empty.
FALLBACK_TEXT = "Not Specified"
MA_MIN_WAGE = 15.00           # Massachusetts minimum wage: pay floor when a posting lists none
PAY_RANGE = (5.0, 75.0)       # plausible hourly rates; drops "$500 bonus"-style amounts

# A posting older than this is treated as a stale / reposted ghost and not published.
MAX_POSTING_AGE_DAYS = 90
# Refuse to prune when the scrape would delete more than this share of the table
# (a broken scrape should not wipe the database).
MAX_PRUNE_SHARE = 0.5

SUMMARY_SENTENCES = 2
SUMMARY_MAX = 300
SHORT_MAX = 160

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) UMassJobMatcher/1.0",
    "Accept": "text/html,application/json;q=0.9,*/*;q=0.8",
}

WORK_STUDY_RE = re.compile(r"\b(federal\s+)?work[\s-]?study\b|\bFWS\b", re.I)
NOT_WORK_STUDY_RE = re.compile(r"\b(non|not)[\s-]?work[\s-]?study\b|\bwork[\s-]?study\s*(not required|:\s*no)\b", re.I)
OFF_CAMPUS_RE = re.compile(r"\boff[\s-]?campus\b", re.I)
EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
MONTHS = "jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec"
DATE_PATTERN = rf"\d{{1,2}}/\d{{1,2}}(?:/\d{{2,4}})?|(?:{MONTHS})[a-z]*\.?\s+\d{{1,2}}(?:st|nd|rd|th)?(?:,?\s+\d{{4}})?"
DEADLINE_RE = re.compile(
    r"\b(?:deadline|apply by|applications?\s+(?:are\s+)?(?:due|accepted\s+(?:until|through))|closing date|(?:position|posting|applications?)\s+closes?|open until|must apply by|due by)"
    rf"\W{{1,20}}(?:is\s+|on\s+)?(?:by\s+)?({DATE_PATTERN})",
    re.I,
)
REMOTE_RE = re.compile(r"\bremote(?:ly)?\b(?!\s+control)|\bhybrid\b|telework|virtual (?:position|role|job|tutoring|work|internship)", re.I)
NOT_REMOTE_RE = re.compile(r"\b(?:not|non|no)[\s-]remote|in[\s-]person only|on[\s-]site only", re.I)
MONEY_RE = re.compile(r"\$\s?(\d{1,3}(?:\.\d{1,2})?)")
NUMBER_RE = re.compile(r"\d{1,3}(?:\.\d{1,2})?")
PAY_CONTEXT_RE = re.compile(r"\b(hour|hourly|hr|wage|pay|rate)\b", re.I)
SITE_RE = re.compile(r"^(https?://)?([\w-]+\.)+[a-z]{2,}(/\S*)?$", re.I)
NOT_PROVIDED_RE = re.compile(r"^(no .* provided|n/?a|none|-+)$", re.I)
SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\s+[•●▪]\s*|\s+\*\s+")
# Unpunctuated section headings ("Requirements:", "Job Duties") act as sentence breaks.
SECTION_RE = re.compile(
    r"\s*\b(?:job duties|duties|responsibilities|main responsibility|requirements|qualifications"
    r"|what we offer|what we're looking for|benefits include|when|where)\s*:?\s+(?=[A-Z•●▪*])",
    re.I,
)
ABBREV_RE = re.compile(r"\b(St|Rd|Ave|Dr|Mr|Mrs|Ms|Jr|Sr|No|approx|e\.g|i\.e|a\.m|p\.m)\.", re.I)
# Sentences that describe the work itself get a boost; background about the employer/family doesn't.
TASK_RE = re.compile(
    r"\b(assist|help|prepare|prep|serve|clean|wash|teach|tutor|instruct|support|manage|maintain|lead"
    r"|greet|load|update|respond|organi[sz]e|operate|answer|handle|take|monitor|supervise|provide"
    r"|create|design|write|edit|enter|sort|stock|cook|care for|drive|troubleshoot|develop|coordinate)\w*\b",
    re.I,
)
CONTEXT_RE = re.compile(r"^(?:he|she|they|our|my|we also|both|this is|the \w+ is)\b", re.I)
# Sentences about how to apply / contact details / pleasantries carry no task info.
FLUFF_RE = re.compile(
    r"@|https?://|www\.|\d{3}[-.\s]\d{3}[-.\s]\d{4}|\bapply\b|\bemail\b|thank you|look forward"
    r"|hear(?:ing)? from you|let (?:me|us) know|stop by|\binterested\b",
    re.I,
)


JOB_ID_RE = re.compile(r"\b(?:job\s*id(?:\s*number)?|job\s*(?:#|number)|posting\s*(?:id|#))\s*[:#]?\s*([A-Z0-9-]{3,})", re.I)

FIELD_ALIASES = {
    "job_id": ["job_id", "jobid", "id", "postingid", "posting_id", "jobnumber", "job_number", "requisitionid"],
    "title": ["title", "jobtitle", "job_title", "position", "positiontitle", "name"],
    "department": ["department", "dept", "departmentname", "employer", "organization", "hiringdepartment"],
    "description": ["description", "jobdescription", "job_description", "details", "summary", "duties"],
    "work_study": ["is_work_study", "workstudy", "work_study", "fws", "federalworkstudy", "fundingtype", "type"],
    "location": ["location", "campus", "worklocation", "on_campus", "oncampus"],
    "url": ["url", "link", "detailurl", "href"],
    "posted": ["postingdate", "posteddate", "dateposted", "posted", "postdate"],
}


# ---------- helpers ----------

def clean(text: Optional[str]) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


def parse_date(value: Optional[str], today: Optional[date] = None) -> Optional[date]:
    """Parse '09/28/2026', '2026-09-28' or 'Oct 3' style dates. Missing years mean the next occurrence."""
    text = re.sub(r"(\d)(st|nd|rd|th)\b", r"\1", clean(value)).replace(".", "")
    text = re.sub(r"\bsept\b", "sep", text, flags=re.I)
    if not text:
        return None
    today = today or date.today()
    for fmt in ("%m/%d/%Y", "%m/%d/%y", "%Y-%m-%d", "%b %d, %Y", "%b %d %Y", "%B %d, %Y", "%B %d %Y"):
        try:
            return datetime.strptime(text, fmt).date()
        except ValueError:
            pass
    for fmt in ("%m/%d", "%b %d", "%B %d"):
        try:
            parsed = datetime.strptime(f"{text} 2000", f"{fmt} %Y")  # 2000 is a leap year: keeps Feb 29 valid
        except ValueError:
            continue
        candidate = parsed.date().replace(year=today.year)
        # A month/day with no year that is well in the past means next year's date.
        return candidate.replace(year=today.year + 1) if candidate < today - timedelta(days=180) else candidate
    return None


def norm_key(key: str) -> str:
    return re.sub(r"[^a-z0-9_]", "", key.lower())


def pick(record: dict, field: str):
    normalized = {norm_key(k): v for k, v in record.items()}
    for alias in FIELD_ALIASES[field]:
        if alias in normalized and normalized[alias] not in (None, ""):
            return normalized[alias]
    return None


def detect_work_study(value, fallback_text: str = "") -> bool:
    if isinstance(value, bool):
        return value
    text = f"{value or ''} {fallback_text}"
    if NOT_WORK_STUDY_RE.search(text):
        return False
    if isinstance(value, str) and value.strip().lower() in {"yes", "y", "true", "1"}:
        return True
    return bool(WORK_STUDY_RE.search(text))


def detect_on_campus(value, fallback_text: str = "") -> bool:
    if isinstance(value, bool):
        return value
    return not OFF_CAMPUS_RE.search(f"{value or ''} {fallback_text}")


def job_id_from_url(url: Optional[str]) -> Optional[str]:
    if not url:
        return None
    parsed = urlparse(url)
    qs = parse_qs(parsed.query)
    for key in ("jobId", "jobid", "id", "postingId", "job"):
        if key in qs and qs[key]:
            return qs[key][0]
    tail = parsed.path.rstrip("/").rsplit("/", 1)[-1]
    return tail if re.fullmatch(r"[A-Za-z0-9-]{3,}", tail) and tail != "jobsearch" else None


def fallback_job_id(title: str, department: str) -> str:
    digest = hashlib.sha1(f"{title}|{department}".lower().encode()).hexdigest()[:10]
    return f"UM-{digest.upper()}"


def make_job(raw_id, title, department, description, work_study, location, url, context_text="", posted=None) -> Optional[dict]:
    title = clean(str(title or ""))
    if not title:
        return None
    department = clean(str(department or "")) or FALLBACK_TEXT
    description = clean(str(description or ""))
    text_blob = f"{title} {department} {description} {context_text}"

    job_id = clean(str(raw_id or "")) or job_id_from_url(url)
    if not job_id:
        match = JOB_ID_RE.search(text_blob)
        job_id = match.group(1) if match else fallback_job_id(title, department)

    return {
        "job_id": job_id,
        "title": title,
        "department": department,
        "description": description,
        "is_work_study": detect_work_study(work_study, text_blob),
        "on_campus": detect_on_campus(location, text_blob),
        "posted_date": parse_date(posted),
        "_url": url,
    }


# ---------- JSON strategy ----------

def find_job_list(payload) -> list:
    """Return the first list of dicts that look like job records inside a JSON payload."""
    if isinstance(payload, list):
        if payload and isinstance(payload[0], dict) and pick(payload[0], "title"):
            return payload
        for item in payload:
            found = find_job_list(item)
            if found:
                return found
    elif isinstance(payload, dict):
        for key in ("jobs", "results", "data", "items", "records", "rows", "postings"):
            if key in payload:
                found = find_job_list(payload[key])
                if found:
                    return found
        for value in payload.values():
            found = find_job_list(value)
            if found:
                return found
    return []


def jobs_from_json(payload) -> list[dict]:
    jobs = []
    for record in find_job_list(payload):
        url = pick(record, "url")
        jobs.append(make_job(
            pick(record, "job_id"),
            pick(record, "title"),
            pick(record, "department"),
            pick(record, "description"),
            pick(record, "work_study"),
            pick(record, "location"),
            urljoin(BASE_URL, url) if url else None,
            json.dumps(record, default=str),
        ))
    return [j for j in jobs if j]


def embedded_json_jobs(soup: BeautifulSoup) -> list[dict]:
    """Some portals ship the initial table data inside a <script> tag."""
    for script in soup.find_all("script"):
        body = script.string or ""
        if script.get("type") == "application/json" or "__NEXT_DATA__" in (script.get("id") or ""):
            candidates = [body]
        else:
            candidates = re.findall(r"=\s*(\{.*?\}|\[.*?\])\s*;", body, re.S)
        for candidate in candidates:
            try:
                jobs = jobs_from_json(json.loads(candidate))
            except (ValueError, TypeError):
                continue
            if jobs:
                log.info("Found %d jobs in embedded page JSON.", len(jobs))
                return jobs
    return []


def fetch_json_fallback(session: requests.Session) -> list[dict]:
    json_headers = {**HEADERS, "Accept": "application/json", "X-Requested-With": "XMLHttpRequest"}
    for endpoint in JSON_ENDPOINTS:
        for method in ("POST", "GET"):
            try:
                if method == "POST":
                    resp = session.post(endpoint, json=FALLBACK_PAYLOAD, headers=json_headers, timeout=20)
                else:
                    resp = session.get(endpoint, params=FALLBACK_PAYLOAD, headers=json_headers, timeout=20)
            except requests.RequestException as e:
                log.debug("%s %s failed: %s", method, endpoint, e)
                continue
            if resp.ok and "json" in resp.headers.get("Content-Type", ""):
                jobs = jobs_from_json(resp.json())
                if jobs:
                    log.info("Found %d jobs via %s %s.", len(jobs), method, endpoint)
                    return jobs
    return []


# ---------- HTML strategy ----------

def jobs_from_table(soup: BeautifulSoup) -> list[dict]:
    jobs = []
    for table in soup.find_all("table"):
        header_cells = table.find("thead")
        header_row = header_cells.find("tr") if header_cells else table.find("tr")
        if not header_row:
            continue
        headers = [norm_key(clean(th.get_text())) for th in header_row.find_all(["th", "td"])]
        if not any(h in FIELD_ALIASES["title"] for h in headers):
            continue

        body_rows = table.find("tbody").find_all("tr") if table.find("tbody") else table.find_all("tr")[1:]
        for row in body_rows:
            cells = row.find_all("td")
            if not cells:
                continue
            record = {h: clean(c.get_text(" ")) for h, c in zip(headers, cells)}
            link = row.find("a", href=True)
            url = urljoin(SEARCH_URL, link["href"]) if link else None
            jobs.append(make_job(
                pick(record, "job_id"), pick(record, "title"), pick(record, "department"),
                pick(record, "description"), pick(record, "work_study"), pick(record, "location"),
                url, clean(row.get_text(" ")), posted=pick(record, "posted"),
            ))
    return [j for j in jobs if j]


def first_text(node: Tag, selectors: list[str]) -> str:
    for selector in selectors:
        found = node.select_one(selector)
        if found:
            return clean(found.get_text(" "))
    return ""


def jobs_from_cards(soup: BeautifulSoup) -> list[dict]:
    cards = soup.select(
        "[class*='job-card'], [class*='jobCard'], [class*='job-listing'], [class*='job-result'], "
        "[class*='posting'], li[class*='job'], div[class*='job-item'], article"
    )
    jobs = []
    for card in cards:
        link = card.find("a", href=True)
        title = first_text(card, ["[class*='title']", "h2", "h3", "h4", "a"])
        jobs.append(make_job(
            card.get("data-job-id") or card.get("data-id"),
            title,
            first_text(card, ["[class*='department']", "[class*='dept']", "[class*='employer']", "[class*='org']"]),
            first_text(card, ["[class*='description']", "[class*='summary']", "p"]),
            first_text(card, ["[class*='work-study']", "[class*='workstudy']", "[class*='funding']"]),
            first_text(card, ["[class*='location']", "[class*='campus']"]),
            urljoin(SEARCH_URL, link["href"]) if link else None,
            clean(card.get_text(" ")),
        ))
    return [j for j in jobs if j]


_thread_local = threading.local()


def get_session() -> requests.Session:
    """One Session per worker thread: connection reuse without sharing a Session across threads."""
    if not hasattr(_thread_local, "session"):
        session = requests.Session()
        session.headers.update(HEADERS)
        _thread_local.session = session
    return _thread_local.session


def enrich_with_detail_page(job: dict) -> None:
    """Pull the full description and labelled fields from the posting's own page."""
    url = job.get("_url")
    job["_fields"] = {}
    job["_verified"] = True
    if not url or url.rstrip("/") == SEARCH_URL:
        return
    try:
        resp = get_session().get(url, timeout=20)
        resp.raise_for_status()
    except requests.RequestException as e:
        log.warning("Could not load details for %s: %s", job["title"], e)
        job["_verified"] = False
        return
    finally:
        time.sleep(REQUEST_DELAY)

    soup = BeautifulSoup(resp.text, PARSER)
    main = soup.select_one("main, #main, [role='main'], .content, #content") or soup.body or soup
    for tag in main.select("nav, header, footer, script, style, form"):
        tag.decompose()

    page_text = clean(main.get_text(" "))
    fields = parse_detail_fields(page_text)
    job["_fields"] = fields
    # A posting page that loads but has no Job ID / Title is a "not found" or closed page.
    job["_verified"] = bool(fields.get("Job ID number") or fields.get("Title"))

    if fields.get("Job ID number") and job["job_id"].startswith("UM-"):
        job["job_id"] = fields["Job ID number"]
    if fields.get("Title"):
        job["title"] = fields["Title"]

    description = fields.get("Description") or first_text(main, [
        "[class*='job-description']", "[class*='jobDescription']", "[id*='description']",
        "[class*='description']", "[class*='details']",
    ])
    if description:
        job["description"] = description[:8000]

    location = fields.get("Location", "")
    if location:
        job["on_campus"] = location.lower().startswith("on")
    else:
        job["on_campus"] = job["on_campus"] and detect_on_campus(None, page_text)

    work_study = fields.get("Work Study", "")
    if work_study:
        # "Work-Study" only; "Not Work-Study" and "Either Work-Study or Not" are open to everyone.
        job["is_work_study"] = work_study.lower() == "work-study"
    else:
        job["is_work_study"] = detect_work_study(None, description or "")

    department = fields.get("UMass Amherst Department Information", "").strip(" -")
    if department:
        job["department"] = department
    elif job["on_campus"] and fields.get("Contact"):
        job["department"] = fields["Contact"]
    elif not job["on_campus"]:
        job["department"] = "Off-Campus Employer"


# ---------- UI-facing fields ----------

def provided(value: Optional[str]) -> Optional[str]:
    """Return the field value, or None for blanks like 'No city provided' / '---'."""
    value = clean(value)
    return None if not value or NOT_PROVIDED_RE.match(value) else value


def truncate(text: str, limit: int) -> str:
    text = clean(text)
    if len(text) <= limit:
        return text
    cut = text[: limit - 1].rsplit(" ", 1)[0].rstrip(",;:-–")
    return f"{cut}…"


def split_sentences(text: str) -> list[str]:
    text = re.sub(r"\*\*|__|#{1,6}\s", "", text or "")
    text = ABBREV_RE.sub(lambda m: m.group(1), text)
    text = SECTION_RE.sub(". ", text)
    sentences = [clean(s).strip(" .:;-") for s in SENTENCE_SPLIT_RE.split(text)]
    return [s for s in sentences if s]


def parse_pay(pay_field: str, description: str) -> tuple[float, float, bool]:
    """Hourly floor/ceiling from the pay field plus pay-related sentences. Falls back to MA minimum wage."""
    amounts = [float(n) for n in NUMBER_RE.findall(pay_field or "")]
    for sentence in split_sentences(description):
        if PAY_CONTEXT_RE.search(sentence):
            amounts += [float(n) for n in MONEY_RE.findall(sentence)]
    amounts = [a for a in amounts if PAY_RANGE[0] <= a <= PAY_RANGE[1]]
    if not amounts:
        return MA_MIN_WAGE, MA_MIN_WAGE, True
    return min(amounts), max(amounts), False


def normalize_site(value: Optional[str]) -> Optional[str]:
    for token in re.split(r"[\s,]+", provided(value) or ""):
        if SITE_RE.match(token):
            return token if token.lower().startswith("http") else f"https://{token}"
    return None


def build_mailto(email: Optional[str], title: str, job_id: str) -> str:
    subject = f"Application: {title} (Job ID {job_id})"
    body = (
        f"Hello,\n\nI'm a UMass Amherst student interested in the {title} position "
        f"(Job ID {job_id}) listed on the Student Employment job board.\n\nThank you,\n"
    )
    return f"mailto:{quote(email or '', safe='@')}?subject={quote(subject)}&body={quote(body)}"


def find_deadline(description: str) -> Optional[date]:
    """Application deadline mentioned in the posting text. The board has no deadline field, so this is best effort."""
    match = DEADLINE_RE.search(description or "")
    if not match:
        return None
    return parse_date(match.group(1))


def is_open(job: dict, today: date) -> tuple[bool, str]:
    """Whether a posting should be published, with the reason when not."""
    if job.get("deadline") and job["deadline"] < today:
        return False, "past deadline"
    posted = job.get("posted_date")
    if posted and (today - posted).days > MAX_POSTING_AGE_DAYS:
        return False, f"posted over {MAX_POSTING_AGE_DAYS} days ago"
    return True, ""


def dedupe(jobs: list[dict]) -> list[dict]:
    """Same title + department + description under different IDs is a repost: keep the newest."""
    def key(job: dict) -> str:
        blob = f"{job['title']}|{job['department']}|{clean(job['description'])[:400]}".lower()
        return hashlib.sha1(blob.encode()).hexdigest()

    newest: dict[str, dict] = {}
    for job in jobs:
        k = key(job)
        current = newest.get(k)
        if current is None or (job.get("posted_date") or date.min) > (current.get("posted_date") or date.min):
            newest[k] = job
    return list(newest.values())


def finalize_job(job: dict) -> None:
    """Derive the link, contact, pay and filter fields. Every filterable field gets a value."""
    fields = job.get("_fields", {})
    description = job["description"]

    posting_url = job.get("_url") or SEARCH_URL
    job["url"] = posting_url
    job["apply_url"] = normalize_site(fields.get("Web site information")) or posting_url

    emails = EMAIL_RE.findall(fields.get("Contact Email", "")) or EMAIL_RE.findall(description)
    job["contact_email"] = emails[0] if emails else None
    job["mailto_url"] = build_mailto(job["contact_email"], job["title"], job["job_id"])

    job["pay_min"], job["pay_max"], job["pay_is_estimated"] = parse_pay(fields.get("Hourly Pay Rate", ""), description)
    job["hours_per_week"] = provided(fields.get("Hours Per Week")) or FALLBACK_TEXT
    job["hiring_period"] = provided(fields.get("Hiring Period")) or FALLBACK_TEXT
    job["city"] = provided(fields.get("City")) or ("Amherst" if job["on_campus"] else FALLBACK_TEXT)
    job["skills"] = extract_skills(f"{job['title']} {description}")

    # "On bus route" / "Not on bus route" / "Not sure" -> True / False / unknown.
    route = (provided(fields.get("Bus Route Information")) or "").lower()
    job["on_bus_route"] = None if not route or "not sure" in route else not route.startswith(("not", "off"))

    job["deadline"] = find_deadline(description)
    job["remote_friendly"] = bool(REMOTE_RE.search(f"{job['title']} {description}")) and not NOT_REMOTE_RE.search(description)


# Label order on a yes.umass.edu posting page. Head labels are located from the
# start of the page and tail labels from the end, so free-text descriptions that
# happen to contain words like "Location" don't break the split.
HEAD_LABELS = ["Job ID number", "Title", "Description"]
TAIL_LABELS = [
    "Hourly Pay Rate", "Hours Per Week", "Hiring Period", "Bus Route Information",
    "Location", "Work Study", "How to Apply", "Web site information", "Contact",
    "Contact Email", "Contact Phone", "Street Address", "City", "State", "Zip Code",
    "UMass Amherst Department Information",
]


def parse_detail_fields(page_text: str) -> dict:
    text = f" {page_text} "
    positions = {}

    cursor = 0
    for label in HEAD_LABELS:
        idx = text.find(f" {label} ", cursor)
        if idx == -1:
            break
        positions[label] = idx
        cursor = idx + len(label) + 2

    head_end = cursor
    cursor = len(text)
    for label in reversed(TAIL_LABELS):
        idx = text.rfind(f" {label} ", head_end, cursor)
        if idx == -1:
            continue
        positions[label] = idx
        cursor = idx

    ordered = sorted(positions.items(), key=lambda kv: kv[1])
    fields = {}
    for i, (label, start) in enumerate(ordered):
        end = ordered[i + 1][1] if i + 1 < len(ordered) else len(text)
        fields[label] = clean(text[start + len(label) + 2:end])
    return fields


# ---------- pipeline ----------

def scrape() -> tuple[list[dict], set[str]]:
    session = get_session()
    log.info("Fetching %s (parser: %s)", SEARCH_URL, PARSER)
    resp = session.get(SEARCH_URL, timeout=30)
    resp.raise_for_status()

    if "login" in resp.url.lower() or "sso" in resp.url.lower() or "shibboleth" in resp.url.lower():
        log.error("Redirected to a login page (%s). The job portal requires a signed-in session.", resp.url)
        return [], set()

    soup = BeautifulSoup(resp.text, PARSER)
    jobs = jobs_from_table(soup) or jobs_from_cards(soup)
    if jobs:
        log.info("Parsed %d jobs from the HTML page.", len(jobs))
    else:
        log.info("No jobs in static HTML; trying embedded JSON and API fallbacks.")
        jobs = embedded_json_jobs(soup) or fetch_json_fallback(session)

    started = time.monotonic()
    with ThreadPoolExecutor(max_workers=DETAIL_WORKERS) as pool:
        list(pool.map(enrich_with_detail_page, jobs))
    log.info("Fetched %d posting pages in %.1fs.", len(jobs), time.monotonic() - started)

    # Pages that failed to load may be a network blip, so their existing rows are
    # left alone (neither refreshed nor pruned). Pages that loaded but are empty
    # are treated as closed.
    today = date.today()
    keep_ids = {job["job_id"] for job in jobs if not job["_verified"] and job.get("_url")}
    jobs = [job for job in jobs if job["_verified"] or not job.get("_url")]

    for job in jobs:
        finalize_job(job)

    unique = {}
    for job in jobs:
        unique[job["job_id"]] = job

    published = []
    for job in unique.values():
        ok, reason = is_open(job, today)
        if ok:
            published.append(job)
        else:
            log.info("Skipping %s (%s): %s", job["job_id"], job["title"], reason)

    before = len(published)
    published = dedupe(published)
    if before != len(published):
        log.info("Dropped %d duplicate / reposted listings.", before - len(published))
    return published, keep_ids


def summarize(model: SentenceTransformer, jobs: list[dict]) -> None:
    """Extractive summary: keep the sentences closest to the posting's overall meaning and its title.

    Adds `summary` (<= SUMMARY_MAX chars + skills) and `short_description` (<= SHORT_MAX chars).
    """
    per_job = []
    for job in jobs:
        sentences = [
            sentence for sentence in split_sentences(job["description"])
            if 25 <= len(sentence) <= 320 and not FLUFF_RE.search(sentence)
        ]
        per_job.append(sentences)

    flat = [sentence for sentences in per_job for sentence in sentences]
    sentence_embeddings = model.encode(flat, batch_size=64, convert_to_tensor=True, show_progress_bar=False) if flat else None
    title_embeddings = model.encode([job["title"] for job in jobs], batch_size=64, convert_to_tensor=True, show_progress_bar=False)

    offset = 0
    for job, sentences, title_embedding in zip(jobs, per_job, title_embeddings):
        if sentences:
            embeddings = sentence_embeddings[offset:offset + len(sentences)]
            offset += len(sentences)
            centrality = util.cos_sim(embeddings, embeddings.mean(dim=0)).squeeze(1)
            relevance = util.cos_sim(embeddings, title_embedding).squeeze(1)
            bonus = torch.tensor([
                (0.25 if TASK_RE.search(sentence) else 0.0) - (0.3 if CONTEXT_RE.match(sentence) else 0.0)
                for sentence in sentences
            ])
            scores = centrality + 0.5 * relevance + bonus
            top = scores.topk(min(SUMMARY_SENTENCES, len(sentences))).indices.tolist()
            core = " ".join(
                sentences[i] if sentences[i][-1] in ".!?" else f"{sentences[i]}."
                for i in sorted(top)
            )
        else:
            core = job["description"] or job["title"]

        summary = truncate(core, SUMMARY_MAX)
        if job["skills"]:
            summary = f"{summary} Skills: {', '.join(job['skills'][:6])}."
        job["summary"] = summary
        job["short_description"] = truncate(core, SHORT_MAX)


def build_rows(jobs: list[dict]) -> list[dict]:
    log.info("Loading %s on CPU...", MODEL_NAME)
    model = SentenceTransformer(MODEL_NAME, device="cpu")

    summarize(model, jobs)

    # Embed the full original text for search quality; only the summary is stored.
    texts = [f"{job['title']}: {job['description'] or job['title']}" for job in jobs]
    embeddings = model.encode(texts, batch_size=32, show_progress_bar=True)

    checked_at = datetime.now(timezone.utc).isoformat()
    rows = []
    for job, embedding in zip(jobs, embeddings):
        vector = embedding.tolist()
        assert len(vector) == 384, f"Unexpected embedding size {len(vector)}"
        assert len(job["short_description"]) <= SHORT_MAX
        rows.append({
            "job_id": job["job_id"],
            "title": job["title"],
            "department": job["department"],
            "description": job["summary"],
            "short_description": job["short_description"],
            "skills": job["skills"],
            "is_work_study": job["is_work_study"],
            "on_campus": job["on_campus"],
            "url": job["url"],
            "apply_url": job["apply_url"],
            "contact_email": job["contact_email"],
            "mailto_url": job["mailto_url"],
            "pay_min": job["pay_min"],
            "pay_max": job["pay_max"],
            "pay_is_estimated": job["pay_is_estimated"],
            "hours_per_week": job["hours_per_week"],
            "hiring_period": job["hiring_period"],
            "city": job["city"],
            "posted_date": job["posted_date"].isoformat() if job.get("posted_date") else None,
            "deadline": job["deadline"].isoformat() if job.get("deadline") else None,
            "remote_friendly": job["remote_friendly"],
            "on_bus_route": job["on_bus_route"],
            "last_seen": checked_at,
            "embedding": vector,
        })
    return rows


def upsert(rows: list[dict]) -> None:
    supabase = create_client(SUPABASE_URL, SUPABASE_KEY)
    total = 0
    for start in range(0, len(rows), UPSERT_CHUNK):
        chunk = rows[start:start + UPSERT_CHUNK]
        response = supabase.table(TABLE).upsert(chunk, on_conflict="job_id").execute()
        total += len(response.data or [])
    log.info("Upserted %d rows into %s.", total, TABLE)


def prune(keep_ids: set[str], dry_run: bool = False) -> None:
    """Delete rows for postings that are no longer listed, expired, or reposted duplicates."""
    supabase = create_client(SUPABASE_URL, SUPABASE_KEY)
    existing = []
    start = 0
    while True:
        page = supabase.table(TABLE).select("job_id").range(start, start + 999).execute().data or []
        existing += [r["job_id"] for r in page]
        if len(page) < 1000:
            break
        start += 1000

    stale = [job_id for job_id in existing if job_id not in keep_ids]
    if not stale:
        log.info("Nothing to prune.")
        return
    if len(existing) >= 10 and len(stale) / len(existing) > MAX_PRUNE_SHARE:
        log.warning("Refusing to prune %d of %d rows (over %d%%); the scrape looks incomplete.",
                    len(stale), len(existing), int(MAX_PRUNE_SHARE * 100))
        return
    if dry_run:
        log.info("Dry run: would prune %d closed/expired rows: %s", len(stale), ", ".join(stale[:20]))
        return
    for start in range(0, len(stale), UPSERT_CHUNK):
        supabase.table(TABLE).delete().in_("job_id", stale[start:start + UPSERT_CHUNK]).execute()
    log.info("Pruned %d closed/expired rows from %s.", len(stale), TABLE)


def main() -> int:
    parser = argparse.ArgumentParser(description="Scrape UMass job postings into Supabase.")
    parser.add_argument("--dry-run", action="store_true", help="Scrape and embed, but print instead of upserting.")
    args = parser.parse_args()
    if not SUPABASE_URL or not SUPABASE_KEY:
        parser.error("Set SUPABASE_URL and SUPABASE_SERVICE_KEY in .env (see .env.example).")

    jobs, retained_ids = scrape()
    if not jobs:
        log.error("No jobs found at %s. Nothing to upsert.", SEARCH_URL)
        return 1

    rows = build_rows(jobs)

    if args.dry_run:
        for row in rows:
            preview = {k: v for k, v in row.items() if k not in ("embedding", "mailto_url")}
            print(json.dumps(preview, indent=2))
        prune({row["job_id"] for row in rows} | retained_ids, dry_run=True)
        log.info("Dry run: %d rows ready, nothing written.", len(rows))
        return 0

    upsert(rows)
    try:
        prune({row["job_id"] for row in rows} | retained_ids)
    except Exception as e:  # pruning is best effort; the API also hides expired postings
        log.warning("Could not prune closed postings: %s", e)
    return 0


if __name__ == "__main__":
    sys.exit(main())
