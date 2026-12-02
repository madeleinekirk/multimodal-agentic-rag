# Multimodal Agentic RAG with CLIP + BLIP

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/madeleinekirk/multimodal-agentic-rag/blob/main/multimodal_agentic_rag.ipynb)
![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![Hugging Face](https://img.shields.io/badge/Hugging%20Face-Transformers-FFD21E?logo=huggingface&logoColor=black)
![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)

An **agentic retrieval-augmented generation (RAG)** pipeline over images. A text query is answered by retrieving relevant images with **CLIP**, grounding them with **BLIP** captions, and letting a lightweight agent decide which tools to call. Every answer comes with a full **tool-call trace**, so you can see exactly what evidence it used.

## Highlights

- **Vector retrieval over images:** 100 images embedded with CLIP ViT-B/32 into a normalized 512-dimensional index, searched by cosine similarity.
- **Grounded answers:** BLIP (`Salesforce/blip-image-captioning-base`, fp16 on GPU) turns retrieved images into text evidence; final answers are built only from that evidence.
- **Agentic tool routing:** the agent skips retrieval when a query names an image, captions just the top hit for simple lookups, and captions and re-ranks several candidates for harder queries.
- **Evaluation and error analysis:** 15 queries across three categories, with a written analysis of where retrieval, captioning, and routing succeeded or failed.

## Architecture

```mermaid
flowchart LR
    Q[User query] --> R{Agent router}
    R -- names a specific image --> C1[caption_image]
    R -- search query --> S[clip_retrieve<br/>top-k by cosine similarity]
    S --> C2[caption_image<br/>on top candidates]
    C2 --> K[Re-rank by query/caption<br/>keyword overlap]
    C1 --> A[Final answer<br/>+ tool trace]
    K --> A
    subgraph Index
      I[(100 images)] --> E[CLIP ViT-B/32<br/>image encoder] --> V[(512-d normalized<br/>embeddings)]
    end
    V -.-> S
```

| Stage | What it does |
|---|---|
| 1. Data setup | Loads 100 images (`image_000.jpg` to `image_099.jpg`) and checks they all exist |
| 2. CLIP retrieval index | Encodes every image, L2-normalizes the vectors, and exposes `clip_retrieve(query, top_k)` |
| 3. BLIP captioning | Exposes `caption_image(path)`, returning a short natural-language caption |
| 4. Agentic pipeline | `agentic_pipeline(...)` chooses tools, re-ranks candidates, and returns the answer plus a tool trace |
| 5. Evaluation | Runs 15 queries in three categories and prints structured JSON results |
| 6. Analysis | Discusses retrieval quality, when captioning helps, tool usage, failures, and grounding |

<p align="center">
  <img src="assets/sample_images.png" alt="Five sample images from the collection" width="85%">
</p>

## Results

**Evaluation set:** 15 queries, 35 tool calls in total (10 retrieval, 25 captioning).

| Category | Example query | Tools used | Outcome |
|---|---|---|---|
| A. Retrieval | "Find me a picture of a dog." | `clip_retrieve` → `caption_image` (top-1) | 5 of 5 returned a relevant image |
| B. Direct inspection | "Describe image_044.jpg in one sentence." | `caption_image` only | 5 of 5 captioned correctly, retrieval skipped |
| C. Retrieval + grounding | "Find an image of a person riding something." | `clip_retrieve` → `caption_image` ×3 → re-rank | 4 of 5 picked the best match |

Outcomes were judged by manual review of the images.

- **Overall:** 14 of 15 queries returned a relevant, grounded answer.
- **Captioning beat raw retrieval:** for "a person riding something", CLIP's top hit was a skier, but after re-ranking on captions the agent picked `image_087.jpg`, *"a person riding a horse across a field"*.
- **Caption reliability:** 24 of 25 BLIP calls produced a coherent caption. One image (`image_082.jpg`) produced a degenerate, repeating caption (`"a gi gi gi …"`).
- **Main miss:** "family meal" chose a plate of food (`image_014.jpg`) over a group of people at a table, showing CLIP's weakness on abstract, social concepts.

<p align="center">
  <img src="assets/clip_retrieval_scores.png" alt="CLIP top-5 cosine similarity per query" width="90%">
</p>

The top-1 cosine similarity ranged from **0.257 to 0.295** across the five benchmark queries. Concrete queries such as "vehicle" (0.270 vs 0.231 at rank 5) and "outdoor scene with people" show a clear gap between the best match and the rest. Broader queries such as "sports" and "cooking" score many images about equally, which is where caption-based re-ranking matters most.

### Sample captions (BLIP)

| Image | Caption |
|---|---|
| `image_005.jpg` | a man eating a hot dog in a restaurant |
| `image_021.jpg` | a woman in black shirt and shorts playing tennis |
| `image_044.jpg` | a train is parked inside of a building |
| `image_090.jpg` | a drink with a slice of orange on the side |

## Getting started

### Run in Google Colab (recommended)

1. Click the **Open in Colab** badge above and choose a GPU runtime (a T4 is enough).
2. Upload 100 images named `image_000.jpg` to `image_099.jpg` to `MyDrive/multimodal_rag_images/` in Google Drive, or change `IMAGE_DIR` in Stage 1.
3. Run all cells. The notebook installs CLIP and Transformers itself.

### Run locally

```bash
git clone https://github.com/madeleinekirk/multimodal-agentic-rag.git
cd multimodal-agentic-rag
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
jupyter notebook multimodal_agentic_rag.ipynb
```

When running locally, remove the `google.colab` Drive mount in Stage 1 and point `IMAGE_DIR` at a local folder. BLIP loads in fp16, so a CUDA GPU is recommended.

> The image dataset and model weights are not included in this repository. CLIP and BLIP weights download automatically on first run.

## Limitations and next steps

- Re-ranking uses simple keyword overlap between the query and captions. Punctuation and stop words reduce its precision, so an embedding-based or LLM-based re-ranker would be a natural upgrade.
- There is no guard against degenerate captions. Repetition penalties during generation or a fallback to the next candidate would handle cases like `image_082.jpg`.
- The final answer is a template. Passing the retrieved captions to an LLM would allow richer, multi-image answers.
- The evaluation is small (15 queries, manually judged). Recall@k on a labeled set such as COCO captions would give a quantitative benchmark.

## Tech stack

Python · PyTorch · OpenAI CLIP (ViT-B/32) · Hugging Face Transformers (BLIP) · NumPy · Pillow · Matplotlib · Google Colab (T4 GPU)

## License

Released under the [MIT License](LICENSE).
