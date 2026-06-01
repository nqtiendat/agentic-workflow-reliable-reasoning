# Agentic Workflow for Reliable RAG: Reducing Hallucinations with Coordinated Reasoning

**Official Implementation (Springer CCIS)**

An agentic Retrieval-Augmented Generation (RAG) system that reduces hallucinations through iterative claim-level verification, feedback-driven query rewriting, and faithfulness-aware stopping criteria.

---

## Key Architecture & Methodology

This repository implements the **FVFL loop**: **Fact-Verification-Feedback-Loop**. The pipeline is designed to keep generation tightly grounded in retrieved evidence and to iteratively recover from unsupported or weakly supported claims.

### Core Workflow

```text
User Query
   |
   v
[RetrievalAgent]
   - similarity search over ChromaDB
   - returns relevant retrieved contexts
   |
   v
[GenerationAgent]
   - generates answer strictly conditioned on retrieved contexts
   - avoids unsupported content
   |
   v
[ClaimExtractionAgent]
   - decomposes the answer into atomic, independent claims
   - outputs structured JSON
   |
   v
[FactVerificationAgent]
   - verifies each claim against retrieved context
   - assigns verification score and rationale
   - computes overall faithfulness:
       F = (1 / m) * Σ f_i
   |
   v
Faithfulness >= τ_faith = 0.8 ?
   |                         |
  Yes                       No
   |                         |
   v                         v
Return answer      [RewriteAgent]
                         - rewrites the query using failed or unsupported claims
                         - improves retrieval focus
                         |
                         └────────────── back to RetrievalAgent
```

### Agent Mapping

- **`RetrievalAgent`**  
  Performs semantic retrieval from ChromaDB using the local embedding model `nomic-embed-text`.

- **`GenerationAgent`**  
  Produces an answer constrained to retrieved evidence. The output is intended to be context-bound rather than free-form.

- **`ClaimExtractionAgent`**  
  Breaks the generated answer into atomic claims for fine-grained verification. This enables claim-level reliability assessment instead of treating the answer as a monolith.

- **`FactVerificationAgent`**  
  Verifies each claim against the retrieved context. For a set of `m` claims, the faithfulness score is computed as:

  ```text
  F = (1 / m) * Σ f_i
  ```

  where `f_i` is the verification score assigned to the `i`-th claim.

- **`RewriteAgent`**  
  Reformulates the query using unsupported or weak claims as feedback. This improves the next retrieval pass and helps recover missing evidence.

### Faithfulness Control

The pipeline uses a strict faithfulness threshold:

```text
τ_faith = 0.8
```

If the current answer does not meet this threshold, the system performs another FVFL iteration, up to `max_iterations = 3`.

---

## Repository Structure

```text
.
├── agents.py                     # Implements the five-agent LangChain/LangChain-Ollama workflow
├── benchmark.py                  # Runs dataset-level evaluation and writes metrics to CSV
├── benchmark_results_ollama.csv  # Benchmark output file with execution results and metrics
├── classes.py                    # Dataclasses for Claim and RAGState
├── data_loader.py                # Loads RAGTruth data and builds ephemeral ChromaDB instances
├── main.py                       # Quick-start entrypoint for a sample multi-step query
├── requirements.txt              # Python dependencies
├── visualize.py                  # Plots faithfulness and iteration statistics from benchmark results
└── workflow.py                   # FVFL orchestration logic via AgenticRAGPipeline
```

---

## Installation & Environment Configuration

### 1. Create and activate a virtual environment

```bash
python -m venv .venv
```

Activate it:

```bash
# Windows PowerShell
.venv\Scripts\Activate.ps1

# macOS / Linux
source .venv/bin/activate
```

### 2. Install Python dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### 3. Install and run Ollama locally

This project expects a local Ollama endpoint at:

```text
http://192.168.10.215:11434
```

Make sure Ollama is installed and running on that host, then pull the required models:

```bash
ollama pull gpt-oss:20b
ollama pull nomic-embed-text
```

### 4. Confirm local model availability

Verify that the server is reachable and the models are available:

```bash
ollama list
```

If you are running Ollama on a different machine, update the endpoint in your codebase to match your local network configuration.

### 5. Dataset access

The pipeline loads the Hugging Face dataset:

```text
wandb/RAGTruth-processed
```

Ensure the machine running the benchmark has network access for the first download, or that the dataset is already cached locally.

---

## Quick Start & Benchmarking

### Run the sample workflow

Execute the quick-start entrypoint:

```bash
python main.py
```

This runs the sample multi-step query workflow, including retrieval, generation, claim extraction, verification, and iterative rewriting when needed.

### Run benchmark evaluation

Execute dataset-level benchmarking:

```bash
python benchmark.py
```

This evaluates samples from the dataset and logs execution outputs and metrics to:

```text
benchmark_results_ollama.csv
```

Typical recorded fields include:

- `id`
- `query`
- `final_answer`
- `iterations`
- `faithfulness`
- additional execution and evaluation metadata

---

## Visualization & Insights

Generate plots from the benchmark CSV file:

```bash
python visualize.py
```

This script uses:

- `pandas`
- `matplotlib`
- `seaborn`

It produces visual summaries such as:

- faithfulness score distributions
- iteration count boxplots

The default input is:

```text
benchmark_results_ollama.csv
```

If the file is missing, regenerate it by running `benchmark.py` first.

---

## Academic Citation

If you use this implementation in academic work, please cite the accompanying Springer CCIS paper.

```bibtex
@InProceedings{10.1007/978-3-032-21625-0_8,
author="Nguyen, Tien Dat
and Luong, Canh Phong
and Tran, Phuoc",
editor="Nguyen, Ngoc Thanh
and Le, Anh-Cuong
and Tran, Trong Dao
and Hong, Tzung-Pei
and Manolopoulos, Yannis
and Le Khac, Nhien An
and Tran Tin, Phu
and Huynh, Van-Nam",
title="Agentic Workflow for Reliable RAG: Reducing Hallucinations with Coordinated Reasoning",
booktitle="Computational Intelligence in Engineering Science",
year="2026",
publisher="Springer Nature Switzerland",
address="Cham",
pages="104--118",
abstract="The phenomenon of ``hallucination`` remains the biggest barrier to the reliability of Retrieval-Augmented Generation (RAG) systems, especially when large language models (LLMs) synthesize information from multiple document sources. Traditional RAG pipelines often prioritize optimizing retrieval relevance but overlook controlling the factual consistency of the final answer. To tackle this problem in a more practical way, we introduce an enhanced Agentic RAG framework that comes with a built-in Fact-Verification Feedback Loop. In this setup, a dedicated agent checks each statement generated by the model against the retrieved evidence to make sure it actually holds up. Whenever the agent finds something inconsistent or lacking support, it automatically starts a correction cycle---refining the query and running the retrieval-generation process again until the answer reaches the required level of factual accuracy. The main objective of the proposed method is to directly reduce the hallucination rate and enhance the factual fidelity of RAG-based responses. This study contributes an agent-based workflow with strong self-regulation capabilities, promising to significantly improve the reliability of LLM applications in real-world scenarios.",
isbn="978-3-032-21625-0"
}


```

---

## License

```text
MIT License

Copyright (c) 2026

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```