# Chat SQL

This is a proof-of-concept for building out an agent that allows layman users to interact with SQL databases and perform analysis around that data.

The workflow extracts the longest SQL candidate from model responses, ignoring
thinking sections. It supports SQL Markdown fences and unfenced statements;
if extraction fails, the workflow retries with the extraction error. Extraction
does not validate whether a query is safe to execute.

### Docker

Build the workflow image using the minimal Conda environment in
`env-docker.yml`:

```sh
docker build -t chat-sqlite-workflow .
```

Run it with a directory containing both `fec_data.db` and `fec_metadata.db`:

```sh
docker run --rm \
  --user "$(id -u):$(id -g)" \
  --mount type=bind,source="$(pwd)",target=/data \
  chat-sqlite-workflow
```

The database directory must be writable because SQLite uses WAL files. The
workflow runs the example query in `workflow.py`, prints its answer, and exits.
Only mount data the workflow is allowed to modify; generated SQL is not
validated as read-only.

The image connects to Ollama at `http://host.docker.internal:11434` by default.
Ollama must be running and reachable from the container, with
`lfm2.5-thinking:1.2b` and `qwen2.5-coder:1.5b` available. Override the address
with `-e OLLAMA_URL=http://your-ollama-host:11434` if needed. On Linux, add
`--add-host host.docker.internal:host-gateway` to use the host gateway. Ollama
may need to listen on an address reachable from the container rather than
only `127.0.0.1`; restrict network access appropriately.

### Notes

 - Data
     - The data sourced for this repository comes from sources used in [this repo](https://github.gatech.edu/dmagdaleno3/CSE6242-Project). That project was related to aggregating and presenting connections between donor groups and congressional or presidental candidates across election years via FEC data.
         - Data collection/download via the `download_data.py` script will take around an hour or so depending on your internet connection.
     - There is a lot of work that should go into data processing when setting this up. This repository is a proof-of-concept to test how LLMs & agents can work to provide a seemless experience to non-technical people. As such, the data currently used is ingested with minimal preprocessing and cleaning. If you are applying this to your own data, be sure to invest the effort in data engineering, as you'll see how that effects the quality of the agent as well as the handling/retrieval of the SQL data.
     - Be sure to provide as much supplemental information or context around the columns as possible. In cases where you have to join data from tables that are generated via different sources, that context will be what allows the LLM to write the necessary `JOIN` commands.
         - Alternatively, you could also make sure that naming conventions across tables align in the first place. This is the better choice of action because it requires less text in the input LLM context and because it aligns with best practices for database administrators and developers. That being said, the former bullet point above will likely be a common circumstance for developers.
 - Open Web UI
     - In order to install and run Open Web UI on docker, please follow the instructions [here](https://github.com/open-webui/open-webui#quick-start-with-docker-) from the Open WebUI [GitHub repo](https://github.com/open-webui/open-webui).
---

## Evaluation Harness

The `eval_harness.py` script provides automated evaluation of ChatSQLite across different hardware classes, shared-memory model configurations, and FEC multi-form query tiers.

### Usage

```sh
python eval_harness.py --db path/to/fec.sqlite --hardware-class class2_16gb \
    --sql-model qwen2.5-coder:7b --plot-model qwen2.5-coder:7b --chat-model qwen3:8b
```

### Benchmark Cases

The evaluation harness supports loading benchmark cases from JSON or YAML files. By default, it uses the built-in `DEFAULT_FEC_CASES`.

To use a custom benchmark cases file:

```sh
python eval_harness.py --db path/to/fec.sqlite --hardware-class class2_16gb \
    --sql-model qwen2.5-coder:7b --plot-model qwen2.5-coder:7b --chat-model qwen3:8b \
    --cases benchmark_cases.json
```

The benchmark cases file should contain an array of objects with the following fields:

- `case_id`: Unique identifier for the test case
- `tier`: Difficulty level (1-4)
- `fec_form`: FEC form type
- `user_query`: The user's query
- `expected_sql`: Expected SQL query
- `order_sensitive` (optional): Whether result order matters
- `expect_abstain` (optional): Whether abstention is expected
- `plot_requested` (optional): Whether a plot is requested

Both `benchmark_cases.json` and `benchmark_cases.yaml` are provided in this repository with the same test cases.

### Output

The evaluation harness generates two output files:

1. **Detailed log (JSONL)**: Contains detailed results for each test case
2. **Summary CSV**: Contains aggregated statistics by tier

Both files are saved in the `eval_results` directory.

---
