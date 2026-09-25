-- Run once in the Supabase SQL editor, BEFORE the next scraper run.

-- 1. UI / filter columns written by scraper.py. Defaults backfill existing rows
--    so filterable fields are never empty.
alter table umass_jobs
  add column if not exists short_description text,
  add column if not exists skills            text[]  not null default '{}',
  add column if not exists url               text,
  add column if not exists apply_url         text,
  add column if not exists contact_email     text,
  add column if not exists mailto_url        text,
  add column if not exists pay_min           numeric not null default 15.00,
  add column if not exists pay_max           numeric not null default 15.00,
  add column if not exists pay_is_estimated  boolean not null default true,
  add column if not exists hours_per_week    text    not null default 'Not Specified',
  add column if not exists hiring_period     text    not null default 'Not Specified',
  add column if not exists city              text    not null default 'Not Specified';

-- 2. Search function. The return columns changed, so drop the old one first
--    (CREATE OR REPLACE can't change a return type).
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
  search_score      float
)
language sql stable
as $$
  select
    job_id, title, department, description, short_description, skills,
    is_work_study, on_campus, url, apply_url, contact_email, mailto_url,
    pay_min, pay_max, pay_is_estimated, hours_per_week, hiring_period, city,
    1 - (embedding <=> query_embedding) as search_score
  from umass_jobs
  order by embedding <=> query_embedding
  limit match_count;
$$;
