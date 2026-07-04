# Module 03 — Orchestration Homework

Flows referenced: `03-orchestration/` in this repo (Kestra, Docker Compose, port 8080)

---

## Q1 — Why does Kestra Copilot write better YAML than plain ChatGPT for the same prompt?

**Answer:** Copilot has access to current Kestra plugin documentation.

**Why:** Copilot is *grounded* — it retrieves real, current plugin schema at request time. Plain ChatGPT only has whatever it saw in training, which is either stale or a statistical guess for a fast-moving tool like Kestra. Same reason schema-only knowledge (a DB table) can't tell you business rules that live in Confluence — structure and grounding are two different things.

**Chat GPT**
```yaml
id: load_nyc_taxi_csv_to_bigquery
namespace: company.data

inputs:
  - id: gcp_project_id
    type: STRING
  - id: dataset
    type: STRING
    defaults: nyc_taxi
  - id: table
    type: STRING
    defaults: yellow_trips
  - id: location
    type: STRING
    defaults: US

tasks:
  - id: download_csv
    type: io.kestra.plugin.core.http.Download
    uri: https://github.com/DataTalksClub/nyc-tlc-data/releases/download/yellow/yellow_tripdata_2021-01.csv.gz

  - id: create_dataset
    type: io.kestra.plugin.gcp.bigquery.CreateDataset
    projectId: "{{ inputs.gcp_project_id }}"
    name: "{{ inputs.dataset }}"
    location: "{{ inputs.location }}"
    ifExists: SKIP

  - id: load_to_bigquery
    type: io.kestra.plugin.gcp.bigquery.Load
    projectId: "{{ inputs.gcp_project_id }}"
    from: "{{ outputs.download_csv.uri }}"
    destinationTable: "{{ inputs.gcp_project_id }}.{{ inputs.dataset }}.{{ inputs.table }}"
    format: CSV
    autodetect: true
    writeDisposition: WRITE_TRUNCATE
    createDisposition: CREATE_IF_NEEDED
    csvOptions:
      skipLeadingRows: 1
```
**Kestra -Copilot**
```yaml
# Please replace 'https://huggingface.co/datasets/kestra/datasets/raw/main/csv/orders.csv' with the actual URI of your NYC taxi data CSV file.
# Also, update 'your_project_id.your_dataset_id.nyc_taxi_data' with your BigQuery project ID, dataset ID, and desired table name.
id: nyc_taxi_data_load
namespace: dev

tasks:
  - id: downloadCsv
    type: io.kestra.plugin.core.http.Download
    uri: https://huggingface.co/datasets/kestra/datasets/raw/main/csv/orders.csv
    saveAs: nyc_taxi_data.csv

  - id: loadToBigQuery
    type: io.kestra.plugin.gcp.bigquery.Load
    from: "{{outputs.downloadCsv.uri}}"
    destinationTable: your_project_id.your_dataset_id.nyc_taxi_data
    format: CSV
    autodetect: true
    csvOptions:
      skipLeadingRows: 1
    createDisposition: CREATE_IF_NEEDED
    writeDisposition: WRITE_TRUNCATE

```
---

## Q2 — RAG vs no-RAG flow: what happens when asked a question outside training data?

**Answer:** Vague, generic, or fabricated — the model guesses from training data.

**Why:** This is a **silent failure**, not a crash. The no-RAG flow doesn't error out — it confidently answers something plausible-sounding and wrong. Dangerous precisely because nothing signals you need to check it (same class of bug as a stored procedure that runs clean but joins on the wrong key).

![alt text](image.png)

---
![alt text](image-1.png)

---


## Q3 — Multilingual Agent token usage (baseline)

**Answer:**
- Input tokens: 282
- Output tokens: 87
- Total tokens: 369

![alt text](image-2.png)

---

## Q4 — Multilingual Agent token usage (modified instruction)

**Answer:**
- Input tokens: 282
- Output tokens: 174
- Total tokens: 456

**Why:** Input identical to Q3 (282) — the retrieved context didn't change. Output roughly doubled (87 → 174, exactly 2x). The cost difference lives entirely in the **instruction shaping the response** (e.g. answering in multiple languages), not in what was retrieved. Input tokens = what you feed the model; output tokens = what you let it say back — same source data, different "row limit" on the answer.

![alt text](image-3.png)

---

## Q5 — English Brevity Agent token usage

**Answer (run 1):**
- Input tokens: 189
- Output tokens: 37
- Total tokens: 226

**Answer (run 2):**
- Input tokens: 210
- Output tokens: 79
- Total tokens: 289

**Why:** Same pattern as Q3/Q4 — a small increase in input (189→210) paired with output roughly doubling (37→79) shows the prompt wording (e.g. "in one sentence" vs no length constraint) is the lever on cost, not retrieval depth.

![alt text](image-4.png)

---

## Q6 — When would you choose a rigid orchestrated pipeline over an autonomous agent?

**Answer:** Choose the deterministic pipeline (Kestra flow) whenever actions touch sensitive, regulated, or hard-to-reverse data — e.g. patient-adjacent facility data under DSGVO.

**Why:** An autonomous agent decides its next action live — you find out what it did *after* the fact. That's not acceptable when data integrity and exact correctness are non-negotiable (deleting/adding external data without knowing). A Kestra flow is a stored procedure: every step is fixed and known before it runs, fully auditable. Flexibility is worth it for open-ended, low-risk tasks; determinism is worth it when correctness and audit trail matter more than adaptability.

