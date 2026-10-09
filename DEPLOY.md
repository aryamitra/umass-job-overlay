# Deploying

There is no server. The whole site is static, and matching runs in the visitor's browser.

| Piece | Where it runs | How it updates |
|---|---|---|
| Site (`frontend/`) | GitHub Pages, at https://aryamitra.me/job-overlay/ | `scripts/publish-site.sh`, then commit in `aryamitra.github.io` |
| Matching (`frontend/js/matcher.js`) | The visitor's browser: MiniLM via transformers.js, then Supabase with the publishable key | Ships with the site |
| Scraper (`backend/scraper.py`) | GitHub Actions, daily at 6:00 America/New_York | `.github/workflows/scrape.yml` |

`backend/main.py` (the old FastAPI server) is no longer used by the site. `matcher.js` is a port of it,
so a change to the filters or ranking needs to go in `matcher.js` now.

## One-time setup

1. **GitHub secrets** (this repo → Settings → Secrets and variables → Actions → New repository secret)
   - `SUPABASE_URL`
   - `SUPABASE_SERVICE_KEY`: the **secret** key (only the scraper uses it)
2. **Test the scraper**: Actions → *Daily scrape* → Run workflow.
3. **Publish the site**:
   ```bash
   ./scripts/publish-site.sh
   ```
   Then commit and push in `aryamitra.github.io`.

## Things to know

- `matcher.js` contains the Supabase URL and the **publishable** key. Publishable keys are designed to
  be public. That is safe only while Row Level Security on `umass_jobs` allows `select` and nothing else
  for the `anon` role: check under Supabase → Authentication → Policies.
- There is no rate limit of our own any more; Supabase's own API limits apply.
- The model (22 MB) downloads the first time someone starts a resume, then the browser caches it.
- This repo is private, so the scraper uses GitHub Actions minutes: about 5–10 a day, well inside the
  free 2,000 a month.
- `aryamitra.me/umass-job-matcher/` (the old address) redirects to `/job-overlay/`.
- GitHub may start cron jobs 5–30 minutes late at busy times.
