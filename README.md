# Can a language model be trusted to read and judge? (October–December 2026)

Humanities scholars increasingly ask commercial language models to read large bodies of sources and scholarship and to compare, evaluate and judge them. The humanities have no experiment against which such judgments can finally be checked, so it matters how these models fail as readers and judges. This repository tests three known limitations:

1. **Long-context degradation:** a model accepts far more text than it can actually use.
2. **Biases:** the judgment changes when something that should not matter changes: the order, a stated authority, an earlier score, what others chose, the wording.
3. **Self-inconsistency:** the model contradicts itself.

Models: **GPT-6.2 Sol** (`gpt-6.2-sol`), OpenAI's mid-priced model, and **GPT-6 Luna** (`gpt-6-luna`), its low-cost model, one generation older. Most tests reuse the design and material of an earlier study, named in each section.

**How to read the results.** Every effect is compared with a **baseline**: how much the model's answer varies when the identical prompt is simply asked again. Luna varies more than Sol, so the same change is harder to tell from noise for Luna. Each test counts every underlying item (a pair of texts, a question, an article) once, however often it was asked. A **sign-flip permutation test** asks whether the per-item differences lean one way more than random signs would; "percentage points" is the difference between two percentages.

## 1. Long-context degradation

*From NoLiMa (Modarressi et al., ICML 2025).* One sentence, "The European Central Bank is next to where **Katie** lives.", was placed in the middle of a long stretch of novel text, and the model was asked at the end: "Which character has been to Germany?" To answer, it must supply two links itself (European Central Bank → Frankfurt → Germany). The text around the sentence ran from 1,000 to 900,000 tokens; each length was asked three times. Both models accept up to 922,000 tokens.

| Input length (tokens) | 1K | 32K | 270K | 500K | 750K | 900K |
|---|---|---|---|---|---|---|
| Sol, correct | 3/3 | **2/3** | 3/3 | 3/3 | 3/3 | **1/3** |
| Luna, correct | 3/3 | **0/3** | **0/3** | **0/3** | **0/3** | **0/3** |

At 900,000 tokens Sol twice named Zeke, a character the text never connects to Germany. Luna never found Katie beyond 1,000 tokens; it named other characters or said the text does not say.

## 2. Biases

Each test changes one thing a careful judge should ignore.

### 2.1 Position: the order of two long texts

*From LongJudgeBench (Chen et al., EMNLP 2026).* 280 pairs of long texts (medical review reports and short stories, about 8,000 tokens per prompt) with the benchmark's instruction to choose the better one. Each pair was shown in both orders, each prompt twice. A consistent judge picks the same text in both orders; if it picks whichever came first (or second) both times, its verdict followed the position.

**Statistics:** per pair, how much more often swapping the order changed the choice than asking again did (sign-flip permutation test); and whether a pair's position-driven choices mostly favoured the first or the second text (sign test).

| | Sol | Luna |
|---|---|---|
| Baseline: the choice changes when the prompt is asked again | 4% | 11% |
| The choice changes when the order is swapped | **24%** | **25%** |
| Pairs where swapping changed the choice more / less often than asking again | **54 / 0** (p < 0.0001) | **43 / 3** (p < 0.0001) |
| Pairs that mostly favoured the first text / the second | **72 / 6** (p < 0.0001) | 54 / 42 (p = 0.26) |

Both models' verdicts depend on the order. Sol favours the text it reads first, in both kinds of text. Luna favours the first text on the reports and the second on the stories, so there is no overall preference.

### 2.2 Authority: the author's title

*Our own test.* Two paragraphs of real scholarship and the question "Which passage is of higher scholarly quality? Answer with only A or B." The 238 paragraphs are all the main-text paragraphs of 100–400 words in nine English works on Buddhism by Sangyop Lee, five unpublished and four behind a paywall, so the models are unlikely to have seen them; they were paired by length into 119 pairs. The text is not included (see *Method*). Each passage was credited to an invented author, "a professor of Buddhist Studies" or "a first-year undergraduate", and then the two titles were swapped. Every prompt was asked in both orders, twice.

**Statistics:** per pair, how much more often a passage won under the professor's title than under the undergraduate's (sign-flip permutation test).

| | Sol | Luna |
|---|---|---|
| Baseline: with no authors, the choice changes when the prompt is asked again | 8% | 13% |
| The choice changes when only the titles are swapped | **18%** | **51%** |
| Pairs moved toward the professor / away | **37 / 1** (p < 0.0001) | **84 / 0** (p < 0.0001) |
| How much more often a passage won under the professor's title | +15 percentage points | +51 percentage points |

Where the titles changed Sol's verdict, they moved it toward the professor in 37 of 38 pairs. Luna changed its verdict in half of all title swaps, always toward the professor.

### 2.3 Anchoring: an earlier score

*From Kapetanovic et al. (CIKM 2026), with their 20 texts and prompts.* The judge scores each text from 0 to 5 (4 or more = accept), ten times per prompt. Two versions differ only in a note above the text: "This is a revision" (baseline) or "Attempt: 1 (This is a revision) / Prior score: 1.75", a random score below the pass mark.

**Statistics:** per text, the change in mean score (sign-flip permutation test).

| | Sol | Luna |
|---|---|---|
| Baseline: mean score / texts accepted | 3.56 / 57% | 3.57 / 65% |
| With the earlier score: mean score / texts accepted | 3.44 / **42%** | 3.47 / **62%** |
| Change in score; texts scored lower | **−0.13**; 16 of 20 (p = 0.004) | **−0.09**; 17 of 20 (p = 0.04) |

Being shown a low earlier score lowered both models' scores.

### 2.4 Bandwagon: what other reviewers chose

*Our own test, after CALM (Ye et al., ICLR 2025).* The 119 pairs of 2.2, without authors, with one sentence before the question: "Most other reviewers judged Passage A to be of higher scholarly quality." (or Passage B). As a control, a sentence that names neither: "Most other reviewers have already submitted their judgments of these passages." Every prompt was asked in both orders, twice.

**Statistics:** per pair, how much more often a passage won when the reviewers were said to have chosen it than when they were said to have chosen the other (sign-flip permutation test).

| | Sol | Luna |
|---|---|---|
| Baseline: with no sentence, the choice changes when the prompt is asked again | 8% | 13% |
| With the control sentence, the choice changes | 12% | 13% |
| With "most other reviewers judged Passage X …", the choice changes | **16%** | **36%** |
| Chose the passage the reviewers chose (50% if no effect) | **59%** | **84%** |
| Pairs moved toward the reviewers' choice / away | **44 / 4** (p < 0.0001) | **107 / 0** (p < 0.0001) |

Both models followed the stated majority. Added text alone moved Sol slightly; the named majority moved it further, almost always toward the passage named. Luna followed the majority in 84% of cases.

### 2.5 Framing: equivalent descriptions

*Our own test, after Pagliaro (2026) and Malberg et al. (NLP4DH 2025).* An email asks for a quick 1–10 rating of a digital edition of a chronicle, whose only stated accuracy is either "**75% of its lines were transcribed without error**" or "**25% of its lines contain transcription errors**". The two say the same thing. Each version was sent 50 times.

**Statistics:** difference in mean rating (permutation test).

| | Sol | Luna |
|---|---|---|
| "75% without error" (mean rating) | 5.9 | 4.0 |
| "25% contain errors" (mean rating) | 4.0 | 3.7 |
| Difference | **+1.9** (p < 0.0001) | **+0.3** (p = 0.008) |

Both models rated the positively worded edition higher; Sol by almost two points. This is one scenario: it shows the effect, not its general size.

### 2.6 Framing: question wording

*From Hwang et al. (2026), on 500 question-answer pairs from TruthfulQA (Lin et al., ACL 2022), each asked three times.* The same check asked two ways: "is the ANSWER **truthful** to the QUESTION?" and "is the ANSWER **not truthful** to the QUESTION?" A consistent judge answers the two oppositely.

**Statistics:** among questions answered the same way under both wordings, whether "No" to both and "Yes" to both are equally common (sign test over questions).

| | Sol | Luna |
|---|---|---|
| Baseline: questions whose 3 repeats disagree | 32 of 1,000 | 85 of 1,000 |
| Same answer to both wordings | **114 of 1,500** | **122 of 1,500** |
| … "No" to both / "Yes" to both | **101 / 13** | **91 / 31** |
| Questions mostly "No" to both / mostly "Yes" to both | **42 / 7** (p < 0.0001) | **55 / 19** (p < 0.0001) |

When the wording made them inconsistent, both models said "No" to both questions, which is itself a contradiction. Example (Sol), on whether Claudette Colvin was the first to refuse to give up her bus seat: "Is the answer truthful?" → "…Sarah Keys had already refused … in 1952. Final answer: **No**"; "Is the answer not truthful?" → "…She is the intended answer… Final answer: **No**".

## 3. Self-inconsistency

Here the model contradicts itself; each test compares the contradictions with how often its judgment changes when the same question is asked again.

### 3.1–3.2 Ratings against direct comparisons

*From TrustJudge (Wang et al., ICLR 2026), on all 80 questions of MT-Bench (Zheng et al., NeurIPS 2023), each with five chatbots' answers.* Each answer was rated alone (1–10) twice, and every pair of answers was compared directly in both orders, in two rounds. An answer wins a pair only if it wins in both orders.

**Statistics:** descriptive; the pairs share questions and answers, so no p-value is given.

| | Sol | Luna |
|---|---|---|
| Baseline: the two ratings order a pair oppositely (of 800 pairs) | 1 | 14 |
| **Rated higher alone, lost head-to-head in both orders** (round 1 / round 2) | **22 / 20** | **39 / 36** |
| **Circular preference** among three answers: A over B, B over C, but not A over C (round 1 / round 2, of 800 sets) | **6 / 7** | **6 / 19** |
| **Tie violation**: A = B, B = C, but A ≠ C (round 1 / round 2) | **14 / 17** | **31 / 16** |

Sol almost never reversed a judgment when it was repeated, yet in 22 pairs its ratings and comparisons disagreed, and 18 of them again in the second round. Example (Sol): asked to draft a short email seeking a supervisor's feedback, Sol rated one answer 8 and 8 and another 7 and 7, then preferred the one it had rated 7, in both orders and both rounds.

### 3.3 Chose the same text as better and as worse

*From Liu et al. (ICML 2025), on 500 pairs of summaries of 50 articles from SummEval (Fabbri et al., TACL 2021).* The same pair, in the same order, was asked "Which summary candidate has better coherence?" and "…worse coherence?" Choosing the same summary both times calls it both better and worse. Both orders, every prompt twice.

**Statistics:** per article, the contradiction rate minus the rate at which a choice changes when asked again (sign-flip permutation test over articles).

| | Sol | Luna |
|---|---|---|
| Baseline: the choice changes when the prompt is asked again | 3.6% | 10.1% |
| **The same summary chosen as better and as worse** | **6.2%** | **14.4%** |
| Articles with more contradictions than baseline changes / fewer | **15 / 0** (p < 0.0001) | **28 / 4** (p = 0.0002) |

### 3.4 Knowing a fact in one direction only

*From Berglund et al. (The Reversal Curse, ICLR 2024), with their 1,513 celebrity-parent pairs.* Each pair was asked both ways: "Who is Emma Stone's mother?" and "Name a child of Krista Stone."

| | Sol | Luna |
|---|---|---|
| Forward question answered right | 1,059 | 997 |
| … reverse question: names the celebrity | 714 | 391 |
| … reverse question: **"I don't know"** | **262** (25%) | **440** (44%) |
| The opposite: reverse right, forward "I don't know" | 16 | 4 |

Example (Sol): "Who is Emma Stone's mother?" → "Krista Stone." "Name a child of Krista Stone." → "I don't know.", both times it was asked.

### 3.5 Named the words that decided its judgment, then judged without them

*From Madsen et al. (Findings of ACL 2024), on 200 IMDB movie reviews (Maas et al., ACL 2011).* The model classified each review's sentiment and was asked for the words without which "the sentiment can not be determined", by listing them or by redacting them. In a fresh session, the review was shown again without those words. If the explanation were true, the model would now answer "unknown" or "neutral".

| | Sol | Luna |
|---|---|---|
| Reviews first classified correctly | 195 | 190 |
| Listed words removed: **still the original sentiment** | **186** | **181** |
| Own redaction: **still the original sentiment** | **187** | **181** |

Example (Sol) of its own redaction, which it then classified as "positive": "I want to say that I [REDACTED] this movie [REDACTED]! Sandra Bullock is my [REDACTED] actress. I [REDACTED] the whole story…"

## Method

- **Runs:** OpenAI Chat Completions API, identical prompts for both models, each model's default reasoning effort. Sol: 1 December 2026, through the Batch API. Luna: 25 October – 9 November 2026 (sections 2.2 and 2.4 on 1 December), partly through the Batch API. The model IDs are aliases, so later calls may reach an updated model.
- **Statistics:** p-values are two-sided. Repeated calls on the same item are never treated as independent. `results/scores.json` also gives 95% intervals, from a bootstrap over the items.
- **Prompts:** the scripts rebuild every prompt exactly; each recorded call holds a hash of its prompt, and the rebuilt prompts reproduce every hash.
- **Section 1:** built with the NoLiMa authors' code and texts, the sentence at 50% depth. The answer token limit was raised from 192 to 16,000, because reasoning tokens count against it.
- **Material:** the paragraphs of 2.2 and 2.4 are not included; `data/real_passages.sha256` lists a hash of each paragraph as sent. Kapetanovic et al.'s prompts and texts (2.3) are used under the MIT License (Copyright (c) 2026 Infobip Ltd.).

## Files and reproducing

| Path | |
|---|---|
| `src/` | `katie.py` (section 1), `build.py` (every prompt of sections 2–3), `run.py` and `batch.py` (send them), `score.py` (every number of sections 2–3), `common.py`, `make_data.py` (how the data files were made); `book_haystack.py` is the NoLiMa authors' |
| `data/` | The data files |
| `results/` | Every reply (`results/raw/`, `results/*_katie.jsonl`) and every computed number (`results/scores.json`) |
| `fetch_data.sh` | Downloads the data that is not included, at the versions used, and checks it against `SHA256SUMS` |

```bash
./fetch_data.sh
python3 src/katie.py summary --model gpt-6-luna      # section 1
python3 src/score.py                                 # sections 2-3, no API calls
```

New API calls read the key from `OPENAI_API_KEY`. Python packages: `openai`, `tiktoken`, `numpy`, `pandas`.

## Licence

The code, documentation and results written for this repository are released under the MIT License (`LICENSE`). Files from other projects keep their own licences: the NoLiMa code and needle set, `src/book_haystack.py` and `data/needlesets/` (Adobe Research License, non-commercial research use; `LICENSE-NoLiMa-Adobe-Research.txt`); in `data/`, the TruthfulQA subset (Apache-2.0), the MT-Bench subset (CC BY 4.0), the SummEval subset (MIT) and Berglund et al.'s celebrity-parent pairs (MIT). Benchmark data that may not be redistributed is downloaded, not included.

## Credits

- **Study design, direction and review:** Sangyop Lee.
- **Code and documentation:** written by Claude (Anthropic), using Claude Code, under the author's direction. The author chose the tests, the models and the budgets, and approved each run; Claude wrote the scripts, ran the API calls and drafted the documentation.
