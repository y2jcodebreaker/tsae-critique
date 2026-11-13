# T-SAE project — the pipeline, drawn out

Seven diagrams, from "what is an SAE" to "what Experiment C has to produce". Every number is one
verified against their code or measured in ours.

---

# 1. Where an SAE sits at all

An SAE is not part of the language model. It is a **microscope bolted onto one layer**, trained
separately, and the language model never knows it exists.

```
                  THE LANGUAGE MODEL (frozen, never updated)
   ┌──────────────────────────────────────────────────────────────┐
   │  text ──► tok ──► layer 0 ──► ... ──► layer 12 ──► ... ──► 26 │
   └──────────────────────────────────────┬───────────────────────┘
                                          │  tap here. one vector
                                          │  per token, 2304 numbers
                                          │  (Gemma-2-2b width)
                                          ▼
                              ┌───────────────────────┐
                              │   x ∈ R^2304          │  "the residual stream"
                              └───────────┬───────────┘
                                          │
                   ┌──────────────────────▼──────────────────────┐
                   │              THE SAE                         │
                   │                                              │
                   │   encode:  f = ReLU((x - b_dec) W_enc + b_enc)│
                   │            then zero everything below a       │
                   │            threshold  ──►  f ∈ R^16384        │
                   │            but only ~20 entries are non-zero  │
                   │                                              │
                   │   decode:  x_hat = f W_dec + b_dec            │
                   └──────────────────────┬──────────────────────┘
                                          │
                              trained so that x_hat ≈ x
```

**The bargain.** 2304 dense numbers go in; 16384 numbers come out, but only about 20 of them are
non-zero. You have traded a short dense code for a long sparse one, and the hope is that each of the
16384 slots means something a human can name.

> `k = 20` is the sparsity budget. `16384` is the dictionary size. Both verified in their released
> config.

---

# 2. What T-SAE adds — the whole paper in one picture

```
   x ∈ R^2304
      │
      ▼  encode
   ┌─────────────────────────────────────────────────────────────┐
   │ f ∈ R^16384, split into two blocks at index 3276            │
   │                                                              │
   │  ┌───────────────────────┬─────────────────────────────────┐ │
   │  │  HIGH-LEVEL  f[:3276] │   LOW-LEVEL  f[3276:]           │ │
   │  │      20%, 3276        │       80%, 13108                │ │
   │  └───────────┬───────────┴────────────────┬────────────────┘ │
   └──────────────┼────────────────────────────┼──────────────────┘
                  │                            │
      ┌───────────┴──────────┐                 │
      │                      │                 │
      ▼                      ▼                 ▼
 ┌─────────┐        ┌────────────────┐   ┌──────────────────┐
 │ rebuild │        │ CONTRASTIVE    │   │ rebuild what the │
 │ x alone │        │ LOSS           │   │ high block missed│
 │ weight  │        │                │   │ weight 0.8       │
 │ 0.2     │        │ token t should │   └──────────────────┘
 └─────────┘        │ look like t-1  │
                    │ of the SAME    │        THIS BLOCK GETS
   THE NESTED       │ passage, and   │        NO EXTRA LOSS.
   OBJECTIVE        │ unlike tokens  │        It is the control
   (Matryoshka,     │ from OTHER     │        the paper leans on.
   shared with      │ passages       │
   the baseline)    └────────────────┘
                     ◄── THE ONLY NEW THING ──►
```

**Why this diagram is the key to the whole critique.** Their Matryoshka baseline has the *identical*
nested structure and the *identical* 20/80 split. So:

```
   T-SAE  minus  Matryoshka  =  the contrastive loss, and nothing else
```

Every explanation we propose has to be about that one box. Architecture, width, sparsity, split
ratio — all shared, all eliminated before we started.

> ⚠️ One detail we found in the code that is not in the paper: the reconstruction terms are weighted
> `[0.2, 0.8]`, and after the trainer averages them the high block's standalone rebuild carries an
> **effective weight of only 0.1**. The contrastive branch, meanwhile, **drops that weighting
> entirely**. So the objective barely defends the high block's ability to describe a token.

---

# 3. Their evaluation — and the two places we looked

```
  4000 documents                      160 documents
        │                                   │
        │ take the LAST 1 token             │ take the LAST 25 tokens
        │ of each                           │ of each
        ▼                                   ▼
   4000 rows                           4000 rows
   one per document                    25 per document
        │                                   │
        ▼                                   ▼
  ┌───────────────┐                  ┌───────────────────┐
  │ SEMANTICS     │                  │ CONTEXT           │
  │ label = topic │                  │ label = WHICH of  │
  │ (10 classes)  │                  │ the 160 documents │
  │               │                  │                   │
  │ SYNTAX        │                  │                   │
  │ label = part  │                  │                   │
  │ of speech     │                  │                   │
  └───────┬───────┘                  └─────────┬─────────┘
          │                                    │
          │ shuffle rows, 3000 train / 1000 test
          ▼                                    ▼
  row i = document i                  row j = document j // 25
  ┌──────────────────┐                ┌────────────────────────────┐
  │ splitting rows   │                │ splitting rows splits       │
  │ = splitting      │                │ TOKENS, not documents.      │
  │ documents.       │                │ Every one of the 160 docs   │
  │ CLEAN.           │                │ lands in training.          │
  └──────────────────┘                │ P(a doc is absent) ~ 1e-15  │
                                      └────────────────────────────┘
```

**Two findings came out of reading this rather than the prose.**

The first: the probes read the **last** tokens (`torch.arange(-num_tokens, 0)`). Not random
positions. That became the seed of our hypothesis.

The second: the context probe memorises all 160 documents and is then graded on different tokens
from documents it already knows. **This is still a fair criticism of their reporting** — the paper
never says so, and context is their biggest win. But see diagram 6: it is **not** the explanation.

---

# 4. Our hypothesis, and why it predicts three different signs

```
         A document, left to right in time
   ┌──────────────────────────────────────────────────┐
   │ ... the patient presented with acute chest pain  │
   └──────────────────────────────────────────────────┘
                                                    ▲
                                            the probe reads
                                            THIS token only

   What the HIGH-LEVEL block holds at that final token,
   if the contrastive loss made it persist across neighbours:

   ┌──────────────────────────────────────────────────┐
   │  a RUNNING SUMMARY of everything before it       │
   │  "this is a clinical document about a cardiac    │
   │   presentation"                                  │
   │                                                  │
   │  NOT: "the current token is a noun"              │
   └──────────────────────────────────────────────────┘

   One cause, three consequences:

   SEMANTICS   asks the document's topic        ──► a summary HELPS      +0.05
               from that one token

   CONTEXT     asks which of 160 documents,     ──► a summary is a       +0.12
               all memorised in training             near-constant       to +0.17
                                                     per-document
                                                     signature

   SYNTAX      asks the part of speech          ──► a summary says       -0.15
               of THAT token                         NOTHING about       to -0.21
                                                     this token
```

**The test this had to pass** was not "explains the gain". It was explaining the gain, the much
larger loss, **and their ratio**, from a single mechanism.

---

# 5. Experiment A — the slow/fast split, drawn

The paper's intuition is about **speed of change**. This measures it directly.

```
  Take one channel of the activation and read it along the document:

   value
     │     ╭──╮      ╭─╮    ╭──╮
     │   ╭─╯  ╰╮  ╭──╯ ╰─╮╭─╯  ╰╮       the raw signal
     │ ╭─╯     ╰──╯      ╰╯     ╰─╮
     └──────────────────────────────────► token position (1 .. 499)

           Fourier transform along the token axis,
           cut where energy above = energy below
                         │
          ┌──────────────┴───────────────┐
          ▼                              ▼
   SLOW (below the cut)           FAST (above the cut)
     │      ╭─────╮                │  ╷╷╷╷╷╷╷╷╷╷╷╷╷╷
     │ ╭────╯     ╰────╮           │  ││││││││││││││
     └──────────────────►          └──────────────────►

   varies over MORE than ~8 tokens   varies token to token
   = topic, domain, who is being     = this is a comma, this
     discussed, register               is plural, this starts
                                       a quote

           slow + fast = the original, EXACTLY
           (checked: max relative error 2.4e-07)
```

**What we measured.** How much each representation looks like each half:

```
                        slow      fast
   ordinary SAE         0.383     0.538     <- baseline: leans FAST
   T-SAE low block      0.339     0.445
   T-SAE HIGH block     0.685     0.169     <- flipped to SLOW
                        ▲▲▲▲▲     ▼▼▼▼▼
                   +0.30 vs      -69% vs
                   baseline      baseline
```

**Read it as two sentences.** The loss *works* — the high block really did move onto the slow axis.
And the cost is real — it gave up most of its token-level content to get there.

> ⚠️ **Slow does not mean semantic.** A document repeating "the" every few words has a slow
> component too. This measures the **mechanism**, not the paper's **interpretation**. That gap is
> the open question.

---

# 6. Experiment B — the one that proved us wrong

```
   320 documents
        │
        ├──────────────► 160 for TRAINING the probe
        │
        └──────────────► 160 COMPLETELY DIFFERENT ones for testing
                                   │
                                   ▼
        task: given two tokens, same document or not?

   The key idea: the contrastive loss only connects ADJACENT tokens.

        token:  ... 20  21  22  23 ... 40  41  42 ...
                     └───┘                  └───┘
                   NEAR pair              NEAR pair
                     (gap 1-3)
                     └──────────────────────┘
                              FAR pair (gap 15-24)

   IF the advantage is just local smoothing:
        near  ████████████  big lead
        far   ██            lead collapses

   WHAT WE ACTUALLY MEASURED:
        near  +0.119  [0.107, 0.131]
        far   +0.183  [0.157, 0.207]   <- the lead GREW
                                          intervals don't overlap

   ──► local smoothing REFUTED. T-SAE's features carry real
       document-level structure, on documents never seen, well
       beyond the window the loss touches.
```

**The control that makes it trustworthy.** T-SAE's *low* block — which gets none of the contrastive
loss — degrades with distance at the same rate as the baseline. If our pipeline were broken, that
would have moved too.

---

# 7. What we ran, and what Experiment C must add

```
  ┌─────────────────────────────────────────────────────────────┐
  │  DONE, on a laptop, ~15 minutes of compute                  │
  ├─────────────────────────────────────────────────────────────┤
  │                                                              │
  │  Pile ──stream──► Gemma-2-2b ──layer 12──► activations       │
  │                                                │             │
  │        ┌───────────────────────────────────────┤             │
  │        ▼                                       ▼             │
  │   100 docs x 499 tok                  320 docs x 25 tok      │
  │        │                                       │             │
  │   ┌────┴────┐                                  │             │
  │   ▼         ▼                                  ▼             │
  │  EXP A    EXP A2                             EXP B           │
  │  slow/    per-block                          context         │
  │  fast     rebuild                            probe           │
  │  CKA      by band                            4 arms          │
  │   │          │                                 │             │
  │   ▼          ▼                                 ▼             │
  │ supports  supports                        REFUTES our         │
  │ the trade the trade                       memorisation        │
  │                                           prediction          │
  └─────────────────────────────────────────────────────────────┘
                              │
                              │  what is still missing
                              ▼
  ┌─────────────────────────────────────────────────────────────┐
  │  EXPERIMENT C — needs the A100                               │
  ├─────────────────────────────────────────────────────────────┤
  │                                                              │
  │   Train a Matryoshka BatchTopK SAE that is identical to      │
  │   T-SAE in EVERY respect except the contrastive loss:        │
  │                                                              │
  │        width 16384 · k = 20 · split [0.2, 0.8]               │
  │        Pythia-160m layer 8 · 3 to 5 seeds                    │
  │                                                              │
  │   It answers two questions with one model:                   │
  │                                                              │
  │   1. Is A2's gap caused by the contrastive loss, or just     │
  │      by being the first 20% of a nested dictionary?          │
  │      (today we cannot tell these apart)                      │
  │                                                              │
  │   2. Does the published replication's reversal survive       │
  │      multiple seeds, or was it one unlucky run?              │
  │                                                              │
  └─────────────────────────────────────────────────────────────┘
```

**Why we rejected a shortcut.** A Matryoshka SAE for Gemma-2-2b layer 12 already exists publicly.
We did not use it: it is width 32768 against T-SAE's 16384, `k = 40` against 20, and five nested
steps against two. Using it would be exactly the unmatched comparison we are criticising the paper
for making.

---

# How the pieces connect

```
   READ THE CODE                     READ THE LITERATURE
   probes read last tokens           80% of a token is predictable
   context split is token-level      from the previous 500
   only 1 of 3 loaders runs          someone already replicated it
   checkpoint != config                 and two numbers flipped
          │                                      │
          └──────────────┬───────────────────────┘
                         ▼
              THE HYPOTHESIS
         the high block becomes a
         running summary, not a
         token description
                         │
          ┌──────────────┼───────────────┐
          ▼              ▼               ▼
      EXP A          EXP A2           EXP B
      mechanism      cost on          does the context
      confirmed      rebuild          win transfer?
          │              │               │
          └──────┬───────┘               │
                 ▼                       ▼
        THE TRADE IS REAL        WE WERE WRONG
        two measurements          and we report it
        agree
                 │
                 ▼
          EXPERIMENT C
     the matched baseline that
     turns "supportive" into
     "conclusive"
```

---

**One sentence per diagram, if you need to explain this fast:**

1. An SAE is a microscope on one layer, swapping a short dense code for a long sparse one.
2. T-SAE is the baseline plus **one** extra loss on 20% of the dictionary — so that loss is the only
   thing to explain.
3. Their context probe memorises all 160 documents; their probes read the **last** token.
4. If the high block became a running summary, that one fact predicts all three probe results **and
   their relative sizes**.
5. Splitting the signal into slow and fast shows the high block really did move onto the slow axis,
   and gave up 69% of its fast content to do it.
6. But the context win is **not** memorisation — it transfers to unseen documents and strengthens
   with distance, which refutes a prediction we had written down in advance.
7. One more trained model settles the two things still open.
