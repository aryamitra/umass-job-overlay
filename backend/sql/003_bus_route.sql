-- Run once in the Supabase SQL editor, AFTER 002_freshness_and_filters.sql and BEFORE the
-- API / scraper are updated: adds the bus-route filter column and returns it from the search.

alter table umass_jobs
  add column if not exists on_bus_route boolean;  -- true / false / null (posting says "Not sure")

drop function if exists match_umass_jobs(vector, int);

create function match_umass_jobs(query_embedding vector(384), match_count int default 10)
returns table (
  job_id            text,
  title             text,
  department        text,
  description       text,
  short_description text,
  skills            text[],
  is_work_study     boolean,
  on_campus         boolean,
  url               text,
  apply_url         text,
  contact_email     text,
  mailto_url        text,
  pay_min           numeric,
  pay_max           numeric,
  pay_is_estimated  boolean,
  hours_per_week    text,
  hiring_period     text,
  city              text,
  posted_date       date,
  deadline          date,
  remote_friendly   boolean,
  on_bus_route      boolean,
  last_seen         timestamptz,
  search_score      float
)
language sql stable
as $$
  select
    job_id, title, department, description, short_description, skills,
    is_work_study, on_campus, url, apply_url, contact_email, mailto_url,
    pay_min, pay_max, pay_is_estimated, hours_per_week, hiring_period, city,
    posted_date, deadline, remote_friendly, on_bus_route, last_seen,
    1 - (embedding <=> query_embedding) as search_score
  from umass_jobs
  order by embedding <=> query_embedding
  limit match_count;
$$;
