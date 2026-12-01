# Learned Eviction Policy for LLM KV-Cache

In the domain of LLMs, a **KV cache** is essentially the "notes" stored by the LLM in a current conversation. Each KV pair consists of a **key** (what the token is about) and a **value** (the information the token carries). Both the key and value are small lists of numbers (embeddings).

For example, a KV pair for the word *cat* would be:

> **K:** this token is about an animal, **V:** furry, alive

The KV cache is useful because without it, the LLM would have to recompute the KV pair for each token. The cache allows the existing computations to be readily accessed. The tradeoff, however, is the extra memory that having a cache requires. To balance memory, we have to **evict** certain KV pairs from the cache.

In this project we use a **learned policy** to control the eviction process in the LLM KV cache.

## Roadmap

1. Get an LLM running locally on Mac (e.g. Qwen 2.5 0.5B)
2. Take control of the eviction process in the cache by making a wrapper
3. Build the testing framework
4. Implement the baseline policies for the cache (e.g. sliding window, H2O). These are the frameworks we are trying to beat.
5. Set up the attention telemetry pipeline
6. Train a small model to predict which notes will matter and use it for eviction

Stages 7 and 8, if possible:

7. Synthetic data to train the eviction policy
8. Offloading instead of full deletion

## Files

`src/kvevict/`

| File | Purpose |
| --- | --- |
| `attention.py` | Calculates how much attention each token receives |
| `cache.py` | Holds the KV pairs, manages positions, deletes dropped values |
| `cache_utils.py` | Functions used to inspect the cache at a deeper level (how many layers, how many tokens stored, etc.) |
| `generate.py` | Manual generation loop, because we need to step in between generation to decide which tokens to evict |
| `model.py` | The actual loaded LLM |
| `learned.py` | Makes a neural network and trains it on the training data |
| `needle.py` | Framework for the needle-in-a-haystack test |
| `offload.py` | Framework for CPU offloading |
| `perplexity.py` | Framework for the perplexity test |
| `tasks.py` | Tasks to evaluate the model (practice prompt templates) |
| `telemetry.py` | Creates the training data for our model by calculating features beforehand for each word, and then a "label" after |

## Trained Model

**Architecture:** 2 layers of 64 neurons.

We trained two policies for different use cases:

| Policy | Use case | Example |
| --- | --- | --- |
| `learned_lite` | The question isn't known, and many questions will be asked about the document later | Someone pastes a manual and asks questions about it all day |
| `learned_q` | A document and question are pasted in one go | Someone pastes a document and asks to summarize it, all in one chat bubble |

### Dataset

- **`learned_lite`** was trained on 120 generated fact documents.
- **`learned_q`** was trained on the same generated fact documents **plus** real text.

### Features

- **`learned_q`** uses around 15 features. These include:
  - attention given by the model after the question is read
  - surprisal (how unexpected a word was)
  - position of the word
  - "size" of the word, i.e. how much information it carries (size of the key/value)
  - type of word (punctuation, number, etc.)
- **`learned_lite`** uses 13 features (the same 15 minus the 2 attention features).

### Label

- **`learned_lite`** looks at the attention each word received from the model when writing an answer to any of the generated document's questions.
- **`learned_q`** looks at the attention each word received when writing the correct answer for each question for each document (`learned_q` gets 491 extra training examples, one per document and question).

## Batched Eviction

Generating words was slower than with the full cache because, once the cache went above the limit, we had to run the full eviction policy to decide which word to evict. This cost a lot of extra time.

To fix this, we let the cache go **32 words over the limit** and then evicted those 32 words at once. The tradeoff was that the cache briefly held 32 extra words, but it was worth it.

**Time per generated word (keeping 10% of the cache):**

| Document length | Full cache | `learned_lite` before | `learned_lite` after |
| --- | --- | --- | --- |
| 1,000 words | 13.0 ms | 24.8 ms | **12.4 ms** |
| 8,000 words | 15.7 ms | 27.1 ms | **12.5 ms** |

## Error Analysis

Looking at our accuracy chart, we noticed that at 25% of the cache, `learned_lite` reached only 92% of the full cache's accuracy. According to industry standards, an optimal range is 95% at 25%.

Because of this, we ran further tests on the `learned_lite` model to see what the underlying issue was. We prompted it with randomly seeded test documents to test its accuracy.

**Results for `learned_lite` at 25%, over all 126 questions:**

| What happened | Questions | Share |
| --- | ---: | ---: |
| ✅ Answered correctly | 98 | 78% |
| The full cache gets these wrong too, so no policy can help | 14 | 11% |
| **The answer's own words were evicted** | **10** | **8%** |
| The answer was kept, but most of its sentence was lost | 3 | 2% |
| Everything was kept, still wrong | 1 | 1% |

We found that the main issue was that in 8% of cases the policy evicted the actual answer from the cache. Of this 8%, it mostly happened for **"object facts"** (questions about regular everyday objects). These were harder to distinguish because the answers appeared as regular lowercase words instead of digits or something out of the ordinary.

To mitigate this, we added 4–6 more object-fact prompts to the training data. After retraining, we tested on the **same** testing data to look for an improvement.

## CPU Offloading

For our `learned_lite` policy, we also attempted CPU offloading. Before, if tokens were evicted, their data was lost forever. With offloading, tokens that were evicted and later turned out to be important could be recalled from the CPU memory they were stored in.

Counterintuitively, CPU offloading did not bring an overall benefit to our policy. This is because our policy was good enough that we did not really encounter the issue of evicting necessary tokens.

## Important Figures

### Accuracy of our Policies

![Accuracy of our policies vs the baselines](figures/readme_accuracy.png)

### Efficiency of our Policies

![Cost at 8k tokens, keeping 10% of the cache](figures/readme_efficiency.png)

### With vs. Without Batched Eviction

![Batched eviction: speed and accuracy](figures/readme_batched.png)

### With vs. Without Factoring Surrounding Tokens

![Neighbour context: scorer sees 4 tokens on each side](figures/readme_neighbors.png)

### With vs. Without CPU Offloading

![CPU offloading results and recall cost](figures/readme_offload.png)
