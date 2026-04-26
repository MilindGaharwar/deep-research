# Klaus Deep Research Agent

Autonomous multi-step research agent that produces comprehensive cited reports.
Uses SearXNG for web search and Nexus proxy for LLM calls. Zero external
dependencies beyond Python stdlib.

## How It Works

```
Query → Plan (decompose into sub-questions)
      → Search (parallel SearXNG queries)
      → Analyze (LLM summarizes each source)
      → Synthesize (LLM writes cited report)
```

## Usage

```bash
# Deep research (8 sub-questions, ~120s)
python3 researcher.py "Compare RAG vs fine-tuning for enterprise LLM deployments"

# Medium depth (5 sub-questions, ~60s)
python3 researcher.py --depth medium "Current state of LLM agent architectures"

# Quick overview (3 sub-questions, ~30s)
python3 researcher.py --depth shallow "What is MAPE-K loop?"

# Save report to file
python3 researcher.py --output /tmp/report.md "Latest advances in LLM safety"
```

## Architecture

| Component | Role |
|-----------|------|
| `plan_research()` | Decomposes query into sub-questions via LLM |
| `search_and_collect()` | Parallel SearXNG search, deduplicates by URL |
| `summarize_sources()` | LLM analyzes and summarizes each source |
| `synthesize_report()` | LLM synthesizes findings into cited report |

## Configuration

All via environment variables with sensible defaults:

| Variable | Default | Purpose |
|----------|---------|---------|
| `NEXUS_PROXY_URL` | `http://localhost:4000/v1` | LLM API endpoint |
| `SEARXNG_URL` | `http://localhost:8080` | Search engine endpoint |
| `RESEARCH_MODEL` | `claude-sonnet-4-6` | Model for research/synthesis |
| `PLANNING_MODEL` | `claude-sonnet-4-6` | Model for query planning |
| `RESEARCH_MAX_SOURCES` | `15` | Max sources to analyze |

## Report Structure

Reports follow a consistent structure:
1. **Executive Summary** (2-3 sentences)
2. **Key Findings** (organized by theme, not by source)
3. **Analysis** (deeper dive into important findings)
4. **Limitations & Gaps** (what the research did not cover)
5. **Sources** (numbered, matching inline [N] citations)

## Klaus Integration

Available as a Klaus skill (`deep-research`) that auto-invokes on research-type
questions. Klaus detects research intent and runs the appropriate depth
automatically.
