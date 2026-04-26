#!/usr/bin/env python3
"""
Klaus Deep Research Agent — autonomous multi-step research with cited reports.

Uses SearXNG (local) for web search and Nexus proxy for LLM calls.
Zero external dependencies beyond stdlib.

Usage:
    python3 researcher.py "What are the latest advances in LLM agent architectures?"
    python3 researcher.py --depth shallow "Quick overview of MAPE-K loops"
    python3 researcher.py --output /tmp/report.md "Compare RAG vs fine-tuning"
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

NEXUS_URL = os.environ.get("NEXUS_PROXY_URL", "http://localhost:4000/v1")
SEARXNG_URL = os.environ.get("SEARXNG_URL", "http://localhost:8080")
RESEARCH_MODEL = os.environ.get("RESEARCH_MODEL", "claude-sonnet-4-6")
PLANNING_MODEL = os.environ.get("PLANNING_MODEL", "claude-sonnet-4-6")
MAX_SOURCES = int(os.environ.get("RESEARCH_MAX_SOURCES", "15"))


@dataclass
class Source:
    title: str
    url: str
    snippet: str
    query: str


@dataclass
class ResearchContext:
    query: str
    sub_questions: list[str] = field(default_factory=list)
    sources: list[Source] = field(default_factory=list)
    summaries: dict[str, str] = field(default_factory=dict)
    report: str = ""


def _llm_call(prompt: str, system: str = "", model: str | None = None, max_tokens: int = 4096) -> str:
    model = model or RESEARCH_MODEL
    messages = [{"role": "user", "content": prompt}]
    body: dict = {"model": model, "messages": messages, "max_tokens": max_tokens, "temperature": 0.3}
    if system:
        body["messages"] = [{"role": "system", "content": system}] + messages

    data = json.dumps(body).encode()
    req = urllib.request.Request(
        f"{NEXUS_URL}/chat/completions",
        data=data,
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            result = json.loads(resp.read())
        return result["choices"][0]["message"]["content"]
    except (urllib.error.URLError, KeyError, json.JSONDecodeError) as e:
        print(f"  LLM call failed: {e}", file=sys.stderr)
        return ""


def _search(query: str, num_results: int = 10) -> list[dict]:
    params = urllib.parse.urlencode({"q": query, "format": "json", "safesearch": "0"})
    url = f"{SEARXNG_URL}/search?{params}"
    req = urllib.request.Request(url, headers={"Accept": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            data = json.loads(resp.read())
        return data.get("results", [])[:num_results]
    except (urllib.error.URLError, json.JSONDecodeError) as e:
        print(f"  Search failed for '{query[:50]}': {e}", file=sys.stderr)
        return []


def plan_research(query: str, depth: str = "deep") -> list[str]:
    n = {"shallow": 3, "medium": 5, "deep": 8}[depth]
    prompt = f"""You are a research planning agent. Given the user's research query, decompose it into {n} specific sub-questions that together would provide a comprehensive answer.

Research query: {query}

Requirements:
- Each sub-question should be independently searchable on the web
- Cover different angles: definitions, current state, key players, technical details, comparisons, limitations, future directions
- Be specific enough to get targeted search results
- Return ONLY a JSON array of strings, no other text

Example output:
["What is X and how does it work?", "What are the main approaches to X?"]"""

    result = _llm_call(prompt, model=PLANNING_MODEL)
    try:
        start = result.find("[")
        end = result.rfind("]") + 1
        if start >= 0 and end > start:
            return json.loads(result[start:end])
    except json.JSONDecodeError:
        pass
    return [query]


def search_and_collect(sub_questions: list[str], max_per_query: int = 5) -> list[Source]:
    all_sources: list[Source] = []
    seen_urls: set[str] = set()

    def _search_one(q: str) -> list[Source]:
        results = _search(q, num_results=max_per_query)
        sources = []
        for r in results:
            url = r.get("url", "")
            if url and url not in seen_urls:
                seen_urls.add(url)
                sources.append(Source(
                    title=r.get("title", "Untitled"),
                    url=url,
                    snippet=r.get("content", "")[:500],
                    query=q,
                ))
        return sources

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        futures = {pool.submit(_search_one, q): q for q in sub_questions}
        for future in concurrent.futures.as_completed(futures):
            q = futures[future]
            try:
                sources = future.result()
                all_sources.extend(sources)
                print(f"  [{len(sources)} results] {q[:60]}")
            except (urllib.error.URLError, OSError, json.JSONDecodeError) as e:
                print(f"  [error] {q[:60]}: {e}", file=sys.stderr)

    return all_sources[:MAX_SOURCES]


def summarize_sources(sources: list[Source], query: str) -> dict[str, str]:
    if not sources:
        return {}

    source_text = "\n\n".join(
        f"[Source {i+1}] {s.title}\nURL: {s.url}\nSnippet: {s.snippet}"
        for i, s in enumerate(sources)
    )

    prompt = f"""You are a research analyst. Summarize the key findings from these search results relevant to the research query.

Research query: {query}

Sources:
{source_text}

For each source that contains relevant information, write a 2-3 sentence summary of its key contribution. Skip sources with no relevant content.

Return a JSON object mapping source URLs to their summaries:
{{"url1": "summary1", "url2": "summary2"}}

Return ONLY the JSON object."""

    result = _llm_call(prompt, max_tokens=4096)
    try:
        start = result.find("{")
        end = result.rfind("}") + 1
        if start >= 0 and end > start:
            return json.loads(result[start:end])
    except json.JSONDecodeError:
        pass
    return {}


def synthesize_report(ctx: ResearchContext) -> str:
    cited_sources = [s for s in ctx.sources if s.url in ctx.summaries]
    source_summaries = "\n\n".join(
        f"- [{i+1}] **{s.title}** ({s.url})\n  {ctx.summaries.get(s.url, s.snippet[:200])}"
        for i, s in enumerate(cited_sources)
    )

    prompt = f"""You are a senior research analyst writing a comprehensive report. Synthesize the following research findings into a well-structured report.

Original research query: {ctx.query}

Sub-questions investigated:
{chr(10).join(f'- {q}' for q in ctx.sub_questions)}

Source findings:
{source_summaries}

Write a comprehensive report with:
1. **Executive Summary** (2-3 sentences)
2. **Key Findings** (organized by theme, not by source)
3. **Analysis** (deeper dive into the most important findings)
4. **Limitations & Gaps** (what the research did not cover)
5. **Sources** (numbered list of all sources cited, matching the [N] inline citations)

Rules:
- Cite sources inline using [N] notation matching the Sources list
- Be factual — only state what the sources support
- Be direct and technical — no filler
- Target 800-1500 words depending on topic complexity"""

    system = "You are Klaus, a senior research analyst for the MB ITS/M Governance team. Write precise, well-cited technical reports."
    return _llm_call(prompt, system=system, max_tokens=8192)


def run_research(query: str, depth: str = "deep", output: str | None = None) -> str:
    ctx = ResearchContext(query=query)
    t0 = time.time()

    print(f"\n{'='*60}")
    print(f"Deep Research: {query}")
    print(f"Depth: {depth}")
    print(f"{'='*60}\n")

    print("[1/4] Planning research...")
    ctx.sub_questions = plan_research(query, depth)
    print(f"  Generated {len(ctx.sub_questions)} sub-questions")
    for i, q in enumerate(ctx.sub_questions, 1):
        print(f"  {i}. {q}")

    print(f"\n[2/4] Searching ({len(ctx.sub_questions)} queries)...")
    ctx.sources = search_and_collect(ctx.sub_questions)
    print(f"  Collected {len(ctx.sources)} unique sources")

    print(f"\n[3/4] Analyzing {len(ctx.sources)} sources...")
    ctx.summaries = summarize_sources(ctx.sources, query)
    print(f"  Summarized {len(ctx.summaries)} relevant sources")

    print("\n[4/4] Synthesizing report...")
    ctx.report = synthesize_report(ctx)

    elapsed = time.time() - t0
    print(f"\nCompleted in {elapsed:.1f}s — {len(ctx.sources)} sources, {len(ctx.report)} chars")

    if output:
        Path(output).write_text(ctx.report)
        print(f"Report saved to: {output}")

    return ctx.report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Klaus Deep Research Agent")
    parser.add_argument("query", help="Research query")
    parser.add_argument("--depth", choices=["shallow", "medium", "deep"], default="deep")
    parser.add_argument("--output", "-o", help="Save report to file")
    args = parser.parse_args()
    report = run_research(args.query, depth=args.depth, output=args.output)
    if not args.output:
        print("\n" + "=" * 60)
        print(report)
