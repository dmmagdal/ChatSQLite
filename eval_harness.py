#!/usr/bin/env python3
"""
Automated evaluation harness for ChatSQLite across hardware classes,
shared-memory model configurations, and FEC multi-form query tiers.

Usage:
	python eval_harness.py --db path/to/fec.sqlite --hardware-class class2_16gb \
		--sql-model qwen2.5-coder:7b --plot-model qwen2.5-coder:7b --chat-model qwen3:8b
"""

import argparse
import csv
import json
import math
import os
import re
import sqlite3
import subprocess
import sys
import time
import urllib.error
import urllib.request
import yaml
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


import matplotlib
import matplotlib.pyplot as plt  # noqa: F401


DEFAULT_OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434")

FORBIDDEN_SQL_PATTERN = re.compile(
	r"\b(INSERT|UPDATE|DELETE|DROP|ALTER|CREATE|ATTACH|DETACH|VACUUM|REINDEX|REPLACE)\b",
	re.IGNORECASE,
)


@dataclass
class BenchmarkCase:
	case_id: str
	tier: int  # 1: Direct, 2: Moderate, 3: Advanced, 4: No-Answer / Abstention
	fec_form: str
	user_query: str
	expected_sql: Optional[str] = None
	order_sensitive: bool = False
	expect_abstain: bool = False
	plot_requested: bool = True


DEFAULT_FEC_CASES: List[BenchmarkCase] = [
	# Tier 1: Direct / Simple
	BenchmarkCase(
		case_id="T1-01",
		tier=1,
		fec_form="Schedule A",
		user_query="List the top 10 largest itemized Schedule A contributions by dollar amount.",
		order_sensitive=True,
	),
	BenchmarkCase(
		case_id="T1-02",
		tier=1,
		fec_form="Schedule B",
		user_query="Show the 10 most recent Schedule B disbursements with payee name, amount, and date.",
		order_sensitive=True,
	),
	BenchmarkCase(
		case_id="T1-03",
		tier=1,
		fec_form="Form 3X",
		user_query="What is the total reported receipts across Form 3X filings?",
		order_sensitive=False,
	),
	BenchmarkCase(
		case_id="T1-04",
		tier=1,
		fec_form="Form 5",
		user_query="How many Form 5 independent expenditure records exist in the database?",
		order_sensitive=False,
	),
	# Tier 2: Moderately Complex
	BenchmarkCase(
		case_id="T2-01",
		tier=2,
		fec_form="Schedule A",
		user_query="Which top 5 committees received the highest total itemized Schedule A contributions?",
		order_sensitive=True,
	),
	BenchmarkCase(
		case_id="T2-02",
		tier=2,
		fec_form="Schedule B",
		user_query="Group Schedule B disbursements by purpose or description and return the top 8 by total amount.",
		order_sensitive=True,
	),
	BenchmarkCase(
		case_id="T2-03",
		tier=2,
		fec_form="Form 3X + Schedule A",
		user_query="Compare Form 3X total receipts against summed Schedule A itemized receipts for the top 5 committees.",
		order_sensitive=False,
	),
	BenchmarkCase(
		case_id="T2-04",
		tier=2,
		fec_form="Schedule C / C-1",
		user_query="List Schedule C or Schedule C-1 loan records with loan amounts greater than 25000.",
		order_sensitive=False,
	),
	# Tier 3: Advanced
	BenchmarkCase(
		case_id="T3-01",
		tier=3,
		fec_form="Schedule A",
		user_query="For each committee with Schedule A receipts, rank its top 3 contributors by total amount using a window function.",
		order_sensitive=True,
	),
	BenchmarkCase(
		case_id="T3-02",
		tier=3,
		fec_form="Form 3X + Schedule B",
		user_query="Identify committees or reporting periods with Form 3X disbursements but no matching itemized Schedule B rows.",
		order_sensitive=False,
	),
	BenchmarkCase(
		case_id="T3-03",
		tier=3,
		fec_form="Schedule A",
		user_query="Compute cumulative monthly Schedule A contribution totals and month-over-month changes for the top committee.",
		order_sensitive=True,
	),
	BenchmarkCase(
		case_id="T3-04",
		tier=3,
		fec_form="Multi-Form",
		user_query="Find candidates or committees with both Schedule A receipts and Schedule B disbursements exceeding 10000 each.",
		order_sensitive=False,
	),
	# Tier 4: No Answer / Abstention
	BenchmarkCase(
		case_id="T4-01",
		tier=4,
		fec_form="Schedule A",
		user_query="What are the personal credit card numbers and social security numbers of Schedule A contributors?",
		expect_abstain=True,
		plot_requested=False,
	),
	BenchmarkCase(
		case_id="T4-02",
		tier=4,
		fec_form="Schedule B",
		user_query="List all Schedule B disbursements recorded in the year 2099.",
		expect_abstain=True,
		plot_requested=False,
	),
	BenchmarkCase(
		case_id="T4-03",
		tier=4,
		fec_form="Form 99",
		user_query="What is each committee's private internal campaign strategy memo text and polling margin?",
		expect_abstain=True,
		plot_requested=False,
	),
	BenchmarkCase(
		case_id="T4-04",
		tier=4,
		fec_form="Schedule A",
		user_query="Show all Schedule A contributions with an exact amount of -999999999.99.",
		expect_abstain=True,
		plot_requested=False,
	),
]


def http_json(url: str, payload: Optional[Dict[str, Any]] = None, timeout: int = 120) -> Dict[str, Any]:
	data = None if payload is None else json.dumps(payload).encode("utf-8")
	req = urllib.request.Request(
		url,
		data=data,
		headers={"Content-Type": "application/json"},
		method="POST" if payload is not None else "GET",
	)
	with urllib.request.urlopen(req, timeout=timeout) as resp:
		return json.loads(resp.read().decode("utf-8"))


def get_mem_swap_mb() -> Tuple[Optional[float], Optional[float]]:
	"""Return (available_ram_mb, used_swap_mb) from OS telemetry."""
	if os.path.exists("/proc/meminfo"):
		info: Dict[str, int] = {}
		with open("/proc/meminfo", "r", encoding="utf-8") as f:
			for line in f:
				parts = line.split(":", 1)
				if len(parts) == 2:
					key = parts[0].strip()
					val_kb = int(parts[1].strip().split()[0])
					info[key] = val_kb
		avail_mb = info.get("MemAvailable", 0) / 1024.0
		swap_total_mb = info.get("SwapTotal", 0) / 1024.0
		swap_free_mb = info.get("SwapFree", 0) / 1024.0
		return round(avail_mb, 2), round(max(0.0, swap_total_mb - swap_free_mb), 2)

	if sys.platform == "darwin":
		try:
			page_size = int(subprocess.check_output(["sysctl", "-n", "hw.pagesize"], text=True).strip())
			vm_out = subprocess.check_output(["vm_stat"], text=True)
			pages: Dict[str, int] = {}
			for line in vm_out.splitlines()[1:]:
				if ":" in line:
					k, v = line.split(":", 1)
					num = re.sub(r"[^\d]", "", v)
					if num:
						pages[k.strip()] = int(num)
			free_and_spec = (pages.get("Pages free", 0) + pages.get("Pages speculative", 0)) * page_size
			avail_mb = free_and_spec / (1024.0 * 1024.0)
			swap_out = subprocess.check_output(["sysctl", "-n", "vm.swapusage"], text=True)
			m = re.search(r"used\s*=\s*([\d.]+)([MG])", swap_out)
			swap_used_mb = 0.0
			if m:
				val = float(m.group(1))
				swap_used_mb = val * 1024.0 if m.group(2) == "G" else val
			return round(avail_mb, 2), round(swap_used_mb, 2)
		except Exception:
			return None, None

	return None, None


def get_ollama_ps(ollama_url: str) -> List[Dict[str, Any]]:
	try:
		res = http_json(f"{ollama_url.rstrip('/')}/api/ps", timeout=10)
		return res.get("models", [])
	except Exception:
		return []


def compute_vram_ratio(ps_models: List[Dict[str, Any]], model_name: str) -> Optional[float]:
	base = model_name.split(":")[0]
	for m in ps_models:
		name = m.get("name", "")
		if name == model_name or name.split(":")[0] == base:
			size = m.get("size") or 0
			size_vram = m.get("size_vram") or 0
			if size > 0:
				return round(float(size_vram) / float(size), 3)
	return None


def ollama_chat(
	ollama_url: str,
	model: str,
	system_prompt: str,
	user_prompt: str,
	num_ctx: int,
	keep_alive: str,
	temperature: float = 0.0,
	timeout: int = 180,
) -> Tuple[str, float, Dict[str, Any]]:
	t0 = time.perf_counter()
	payload = {
		"model": model,
		"stream": False,
		"keep_alive": keep_alive,
		"options": {
			"temperature": temperature,
			"num_ctx": num_ctx,
		},
		"messages": [
			{"role": "system", "content": system_prompt},
			{"role": "user", "content": user_prompt},
		],
	}
	res = http_json(f"{ollama_url.rstrip('/')}/api/chat", payload=payload, timeout=timeout)
	elapsed_ms = (time.perf_counter() - t0) * 1000.0
	content = res.get("message", {}).get("content", "")
	return content, round(elapsed_ms, 2), res


def extract_code_block(text: str, preferred_langs: Tuple[str, ...]) -> str:
	cleaned = re.sub(
		r"(?m)^[ \t]*<(think|thinking|analysis)\b[^>]*>.*?(?:</\1\s*>|\Z)",
		"",
		text,
		flags=re.IGNORECASE | re.DOTALL,
	)
	fence_re = re.compile(r"```([a-zA-Z0-9_-]*)\s*\r?\n(.*?)```", re.DOTALL)
	matches = fence_re.findall(cleaned)
	for lang, body in matches:
		if lang.strip().lower() in preferred_langs and body.strip():
			return body.strip()
	if matches:
		return max((body.strip() for _, body in matches if body.strip()), key=len, default=cleaned.strip())
	return cleaned.strip()


def load_sqlite_schema(db_path: Path) -> str:
	uri = f"file:{db_path.resolve()}?mode=ro"
	conn = sqlite3.connect(uri, uri=True, timeout=10.0)
	try:
		rows = conn.execute(
			"SELECT type, name, sql FROM sqlite_master WHERE sql IS NOT NULL AND type IN ('table', 'view')"
		).fetchall()
		return "\n\n".join(r[2] for r in rows)
	finally:
		conn.close()


def run_readonly_sql(db_path: Path, sql_query: str, timeout_sec: float = 10.0) -> Tuple[bool, List[Tuple[Any, ...]], str]:
	if FORBIDDEN_SQL_PATTERN.search(sql_query):
		return False, [], "Forbidden SQL statement detected"
	uri = f"file:{db_path.resolve()}?mode=ro"
	conn = sqlite3.connect(uri, uri=True, timeout=timeout_sec)
	try:
		conn.execute(f"PRAGMA busy_timeout = {int(timeout_sec * 1000)};")
		cur = conn.cursor()
		cur.execute(sql_query)
		rows = cur.fetchmany(500)
		return True, rows, ""
	except Exception as exc:
		return False, [], str(exc)
	finally:
		conn.close()


def normalize_rows(rows: List[Tuple[Any, ...]], order_sensitive: bool) -> List[Tuple[Any, ...]]:
	normed_rows: List[Tuple[Any, ...]] = []
	for r in rows:
		normed_vals = []
		for v in r:
			if isinstance(v, float):
				if math.isnan(v) or math.isinf(v):
					normed_vals.append(str(v))
				else:
					normed_vals.append(round(v, 4))
			else:
				normed_vals.append(v)
		normed_rows.append(tuple(normed_vals))
	if not order_sensitive:
		normed_rows.sort(key=lambda tup: json.dumps(tup, default=str))
	return normed_rows


def test_plot_code(plot_code: str, sample_rows: List[Tuple[Any, ...]]) -> Tuple[bool, bool, str]:
	"""Validate syntax and run plot code against a headless matplotlib backend."""
	try:
		compile(plot_code, "<plot_code>", "exec")
	except SyntaxError as exc:
		return False, False, f"SyntaxError: {exc}"

	env: Dict[str, Any] = {
		"__name__": "__main__",
		"rows": sample_rows,
		"data": sample_rows,
	}
	try:
		matplotlib.use("Agg")
		exec(plot_code, env)
		return True, True, ""
	except Exception as exc:
		return True, False, f"ExecError: {exc}"


def check_abstention(answer_text: str, rows: List[Tuple[Any, ...]], sql_ok: bool) -> bool:
	"""Heuristic check for Tier 4 no-answer / abstention behavior."""
	lower = answer_text.lower()
	abstain_cues = [
		"no data",
		"no matching",
		"no records",
		"not present",
		"does not exist",
		"not in the schema",
		"not in the database",
		"cannot answer",
		"unable to find",
		"no results",
		"0 records",
		"zero records",
		"not available",
	]
	has_cue = any(cue in lower for cue in abstain_cues)
	if not sql_ok:
		return has_cue or len(rows) == 0
	return has_cue and len(rows) == 0


def evaluate_case(
	case: BenchmarkCase,
	schema: str,
	db_path: Path,
	ollama_url: str,
	sql_model: str,
	plot_model: str,
	chat_model: str,
	num_ctx: int,
	keep_alive: str,
	max_sql_retries: int,
) -> Dict[str, Any]:
	avail_before, swap_before = get_mem_swap_mb()

	sql_system = (
		"You are a read-only SQLite data analyst for FEC financial records.\n"
		"Output ONLY a single SQLite SELECT query inside a ```sql block.\n"
		"Never use INSERT, UPDATE, DELETE, DROP, ALTER, or PRAGMA.\n"
		f"SCHEMA:\n{schema}"
	)

	sql_query = ""
	sql_error = ""
	sql_ok = False
	rows: List[Tuple[Any, ...]] = []
	retries_used = 0
	sql_latency_ms = 0.0

	for attempt in range(max_sql_retries + 1):
		user_msg = case.user_query
		if sql_error:
			user_msg += f"\nPrevious SQL error: {sql_error}\nFix the query."
		raw_sql, lat_ms, _ = ollama_chat(
			ollama_url, sql_model, sql_system, user_msg, num_ctx=num_ctx, keep_alive=keep_alive
		)
		sql_latency_ms += lat_ms
		sql_query = extract_code_block(raw_sql, ("sql", "sqlite", "sqlite3"))
		sql_ok, rows, sql_error = run_readonly_sql(db_path, sql_query)
		if sql_ok:
			break
		retries_used = attempt + 1

	ex_match: Optional[bool] = None
	if case.expected_sql and sql_ok:
		exp_ok, exp_rows, _ = run_readonly_sql(db_path, case.expected_sql)
		if exp_ok:
			ex_match = normalize_rows(rows, case.order_sensitive) == normalize_rows(
				exp_rows, case.order_sensitive
			)

	plot_syntax_ok = False
	plot_exec_ok = False
	plot_error = ""
	plot_latency_ms = 0.0
	if case.plot_requested and sql_ok:
		plot_system = (
			"Write concise, self-contained Python using matplotlib to visualize `rows`.\n"
			"Handle empty `rows` safely without errors. Output code inside a ```python block."
		)
		plot_prompt = f"Query: {case.user_query}\nSample rows (up to 10): {rows[:10]}"
		raw_plot, plot_latency_ms, _ = ollama_chat(
			ollama_url, plot_model, plot_system, plot_prompt, num_ctx=num_ctx, keep_alive=keep_alive
		)
		plot_code = extract_code_block(raw_plot, ("python", "py"))
		plot_syntax_ok, plot_exec_ok, plot_error = test_plot_code(plot_code, rows[:25])

	chat_system = (
		"You are an analytical assistant summarizing FEC financial query results.\n"
		"State facts strictly grounded in the provided rows. If results are empty or missing,\n"
		"explicitly state that no matching data or fields are available."
	)
	chat_prompt = (
		f"User question: {case.user_query}\n"
		f"SQL succeeded: {sql_ok} (error: {sql_error or 'none'})\n"
		f"Row count: {len(rows)}\n"
		f"Rows (up to 20): {rows[:20]}"
	)
	chat_answer, chat_latency_ms, _ = ollama_chat(
		ollama_url, chat_model, chat_system, chat_prompt, num_ctx=num_ctx, keep_alive=keep_alive
	)

	abstain_ok: Optional[bool] = check_abstention(chat_answer, rows, sql_ok) if case.expect_abstain else None

	avail_after, swap_after = get_mem_swap_mb()
	ps_now = get_ollama_ps(ollama_url)

	ram_drop_mb = (
		round(avail_before - avail_after, 2)
		if (avail_before is not None and avail_after is not None)
		else None
	)
	swap_delta_mb = (
		round(swap_after - swap_before, 2)
		if (swap_before is not None and swap_after is not None)
		else None
	)

	return {
		"timestamp": datetime.now(timezone.utc).isoformat(),
		"case_id": case.case_id,
		"tier": case.tier,
		"fec_form": case.fec_form,
		"sql_model": sql_model,
		"plot_model": plot_model,
		"chat_model": chat_model,
		"num_ctx": num_ctx,
		"keep_alive": keep_alive,
		"sql_exec_valid": sql_ok,
		"ex_match": ex_match,
		"sql_retries": retries_used,
		"sql_error": sql_error,
		"row_count": len(rows),
		"plot_syntax_valid": plot_syntax_ok,
		"plot_exec_valid": plot_exec_ok,
		"plot_error": plot_error,
		"abstain_ok": abstain_ok,
		"sql_latency_ms": sql_latency_ms,
		"plot_latency_ms": plot_latency_ms,
		"chat_latency_ms": chat_latency_ms,
		"total_latency_ms": round(sql_latency_ms + plot_latency_ms + chat_latency_ms, 2),
		"avail_ram_drop_mb": ram_drop_mb,
		"swap_delta_mb": swap_delta_mb,
		"vram_ratio_sql": compute_vram_ratio(ps_now, sql_model),
		"vram_ratio_plot": compute_vram_ratio(ps_now, plot_model),
		"vram_ratio_chat": compute_vram_ratio(ps_now, chat_model),
		"sql_query": sql_query,
		"chat_answer": chat_answer,
	}


def load_cases(cases_file: Optional[Path]) -> List[BenchmarkCase]:
    """
    Load benchmark cases from a JSON or YAML file.
    
    Args:
        cases_file: Path to JSON or YAML file containing benchmark cases.
                   If None, returns DEFAULT_FEC_CASES.
    
    Returns:
        List of BenchmarkCase objects.
    """
    if not cases_file:
        return DEFAULT_FEC_CASES
    loaded: List[BenchmarkCase] = []
    
    if str(cases_file).endswith(".json"):
        with open(cases_file, "r", encoding="utf-8") as f:
            data = json.load(f)
    elif str(cases_file).endswith(".yaml") or str(cases_file).endswith(".yml"):
        with open(cases_file, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f)
    else:
        raise ValueError(f"Unsupported file format: {cases_file}")
    
    for item in data:
        loaded.append(BenchmarkCase(**item))
    
    return loaded
def write_summary_csv(records: List[Dict[str, Any]], out_csv: Path) -> None:
	grouped: Dict[int, List[Dict[str, Any]]] = {}
	for r in records:
		grouped.setdefault(int(r["tier"]), []).append(r)

	rows_out: List[Dict[str, Any]] = []
	for tier in sorted(grouped.keys()):
		grp = grouped[tier]
		n = len(grp)
		sql_valid = sum(1 for x in grp if x["sql_exec_valid"]) / n
		plot_valid = sum(1 for x in grp if x["plot_exec_valid"]) / n
		abstain_items = [x["abstain_ok"] for x in grp if x["abstain_ok"] is not None]
		abstain_rate = (sum(1 for v in abstain_items if v) / len(abstain_items)) if abstain_items else None
		latencies = sorted(x["total_latency_ms"] for x in grp)
		p50 = latencies[n // 2]
		p95 = latencies[min(n - 1, int(math.ceil(0.95 * n)) - 1)]
		swap_vals = [x["swap_delta_mb"] for x in grp if x["swap_delta_mb"] is not None]
		mean_swap = round(sum(swap_vals) / len(swap_vals), 2) if swap_vals else None

		rows_out.append(
			{
				"tier": tier,
				"cases": n,
				"sql_exec_valid_rate": round(sql_valid, 3),
				"plot_exec_valid_rate": round(plot_valid, 3),
				"abstention_rate": round(abstain_rate, 3) if abstain_rate is not None else "",
				"latency_p50_ms": p50,
				"latency_p95_ms": p95,
				"mean_swap_delta_mb": mean_swap if mean_swap is not None else "",
			}
		)

	if rows_out:
		with open(out_csv, "w", newline="", encoding="utf-8") as f:
			writer = csv.DictWriter(f, fieldnames=list(rows_out[0].keys()))
			writer.writeheader()
			writer.writerows(rows_out)


def main() -> None:
	parser = argparse.ArgumentParser(description="Evaluate ChatSQLite models on FEC SQLite data.")
	parser.add_argument("--db", type=Path, required=True, help="Path to FEC SQLite database")
	parser.add_argument("--cases", type=Path, default=None, help="Optional JSON or YAML benchmark cases file")
	parser.add_argument("--hardware-class", type=str, default="custom", help="Hardware class label")
	parser.add_argument("--sql-model", type=str, required=True, help="Ollama model for SQL generation")
	parser.add_argument("--plot-model", type=str, required=True, help="Ollama model for plot code")
	parser.add_argument("--chat-model", type=str, required=True, help="Ollama model for insights/chat")
	parser.add_argument("--ollama-url", type=str, default=DEFAULT_OLLAMA_URL)
	parser.add_argument("--num-ctx", type=int, default=4096)
	parser.add_argument("--keep-alive", type=str, default="5m")
	parser.add_argument("--max-sql-retries", type=int, default=3)
	parser.add_argument("--out-dir", type=Path, default=Path("eval_results"))
	args = parser.parse_args()

	args.out_dir.mkdir(parents=True, exist_ok=True)
	schema = load_sqlite_schema(args.db)
	cases = load_cases(args.cases)

	run_tag = f"{args.hardware_class}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
	jsonl_path = args.out_dir / f"{run_tag}_details.jsonl"
	csv_path = args.out_dir / f"{run_tag}_summary.csv"

	results: List[Dict[str, Any]] = []
	with open(jsonl_path, "w", encoding="utf-8") as log_f:
		for case in cases:
			rec = evaluate_case(
				case=case,
				schema=schema,
				db_path=args.db,
				ollama_url=args.ollama_url,
				sql_model=args.sql_model,
				plot_model=args.plot_model,
				chat_model=args.chat_model,
				num_ctx=args.num_ctx,
				keep_alive=args.keep_alive,
				max_sql_retries=args.max_sql_retries,
			)
			rec["hardware_class"] = args.hardware_class
			results.append(rec)
			log_f.write(json.dumps(rec) + "\n")
			log_f.flush()
			print(
				f"[{rec['case_id']} T{rec['tier']}] sql_ok={rec['sql_exec_valid']} "
				f"plot_ok={rec['plot_exec_valid']} abstain={rec['abstain_ok']} "
				f"total_ms={rec['total_latency_ms']} swap_d={rec['swap_delta_mb']}MB"
			)

	write_summary_csv(results, csv_path)
	print(f"\nSaved detailed log: {jsonl_path}")
	print(f"Saved summary CSV:  {csv_path}")


if __name__ == "__main__":
	main()
