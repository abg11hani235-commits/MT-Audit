# Machine Translation Evaluation & Error Analysis Report (English → French)

## 1. Setup & Reproducibility

### Dataset & Sampling
- **Corpus:** [`Nicolas-BZRD/Parallel_Global_Voices_English_French`](https://huggingface.co/datasets/Nicolas-BZRD/Parallel_Global_Voices_English_French) (`train` split, columns `en` and `fr`).
- **Filtering & Cleaning:** Out of **342,060** raw parallel segments, outer whitespace/linebreaks were normalized and **7,025** rows were removed using deterministic length, length-ratio, identical-copy (`en.lower() == fr.lower()`), and exact-pair deduplication filters (`min_words=4`, `max_words=120`, `min_chars=15`, `max_chars=800`, `min_ratio=0.4`, `max_ratio=2.5`), leaving **335,035** unique parallel segments.
- **Evaluation Sample:** **N = 500** segments sampled deterministically with fixed random seed **`seed = 42`**. Exact 0-based raw `row_id`s, `sample_idx`, `seed`, and source/reference texts are recorded in [`outputs/sample_ids.csv`](file:///e:/AOU/elevvo%20internship/tusk%205/outputs/sample_ids.csv).

### Models & Inference Environment
| Role | Hugging Face Checkpoint | Architecture / Training Summary | Precision / Decoding | Runtime (`N = 500`, CPU) |
|---|---|---|---|---|
| **Model 1 (Primary)** | `Helsinki-NLP/opus-mt-en-fr` | MarianMT `transformer-base` (`d_model=512`, 6 enc / 6 dec layers) | `cpu`, `float32`, `batch_size=16`, `num_beams=4` | `136.25s` inference (`3.67 sent/s`, load `235.77s`) |
| **Model 2 (Bonus)** | `Helsinki-NLP/opus-mt-tc-big-en-fr` | MarianMT `transformer-big` (`d_model=1024`, 16 heads, `opusTCv20210807+bt` with back-translation) | `cpu`, `float32` (explicit CPU override from `float16` config), `batch_size=16`, `num_beams=4` | `238.75s` inference (`2.09 sent/s`, load `346.71s`) |

- **Caching & Reproducibility:** All model translations and sentence-level scores are cached in [`outputs/translations.parquet`](file:///e:/AOU/elevvo%20internship/tusk%205/outputs/translations.parquet), full corpus/bootstrap statistics in [`outputs/metrics.json`](file:///e:/AOU/elevvo%20internship/tusk%205/outputs/metrics.json), and extracted error candidates (`116` rows) in [`outputs/error_candidates.csv`](file:///e:/AOU/elevvo%20internship/tusk%205/outputs/error_candidates.csv). Re-running [`main.py`](file:///e:/AOU/elevvo%20internship/tusk%205/main.py) reuses the validated Parquet cache cleanly.
- **Evaluation Integrity Disclosure:** Both checkpoints were evaluated zero-shot out-of-the-box with fixed default decoding (`num_beams=4`) and no parameter tuning on the evaluation set. Because Helsinki-NLP OPUS-MT models are trained on public OPUS bitexts—which historically include Global Voices crawls—prior domain or segment overlap with pretraining data cannot be ruled out; results therefore measure in-domain journalistic EN→FR quality rather than guaranteed zero-overlap out-of-domain generalization.

---

## 2. Quantitative Results

All automatic metrics were computed with `sacrebleu 2.6.0` on the standard `0–100` scale.

### Corpus & Sentence-Level Comparison (`N = 500`, `seed = 42`)

| Metric | Model 1 (`opus-mt-en-fr`) | Model 2 (`opus-mt-tc-big-en-fr`) | Delta (`M2 − M1`) | `sacrebleu` Paired Bootstrap (`n=1000`) |
|---|---:|---:|---:|---|
| **Corpus BLEU** | **34.59** (`BP=0.985`, `ratio=0.986`, `12,539 / 12,723` tok) | **34.55** (`BP=0.992`, `ratio=0.992`, `12,626 / 12,723` tok) | `-0.04` | `p = 0.3756` (not significant) |
| **Corpus chrF (chrF2)** | **60.63** | **61.14** | **`+0.51`** | **`p = 0.0370`** (significant at `p < 0.05`) |
| **Corpus chrF++** | **58.10** | **58.47** | **`+0.37`** | — |
| **Sentence BLEU (Mean / Median / IQR)** | `32.20` / `28.75` / `28.48` | `31.82` / `29.28` / `27.09` | `-0.38` mean (`95% CI [-1.42, +0.62]`) | `p = 0.4620` (paired sentence bootstrap) |
| **Sentence chrF (Mean / Median / IQR)** | `60.13` / `61.67` / `19.70` | `60.63` / `61.16` / `19.45` | `+0.50` mean (`95% CI [-0.17, +1.17]`) | `p = 0.1480` (paired sentence bootstrap) |
| **Sentence chrF++ (Mean / Median / IQR)** | `57.68` / `58.88` / `20.42` | `58.00` / `58.30` / `20.35` | `+0.33` mean (`95% CI [-0.36, +1.03]`) | `p = 0.3600` (paired sentence bootstrap) |

- **BLEU n-gram precisions (`1 / 2 / 3 / 4`-gram):** Model 1 = `62.8 / 40.7 / 28.7 / 20.7`; Model 2 = `62.1 / 40.5 / 28.5 / 20.5`.
- **Sentence-level chrF head-to-head (`|Δ| > 0`):** Model 2 wins **`221 / 500` (`44.2%`)**, Model 1 wins **`221 / 500` (`44.2%`)**, exact ties **`58 / 500` (`11.6%`)**.
- **Exact `sacrebleu` Signatures:**
  - BLEU: `nrefs:1|case:mixed|eff:no|tok:13a|smooth:exp|version:2.6.0`
  - chrF: `nrefs:1|case:mixed|eff:yes|nc:6|nw:0|space:no|version:2.6.0`
  - chrF++: `nrefs:1|case:mixed|eff:yes|nc:6|nw:2|space:no|version:2.6.0`

### Diagnostic Typography Ablation (Why Raw BLEU Masked Model 2's Advantage)
Inspection of the raw outputs revealed a striking orthographic mismatch: **0 / 500** human references and **0 / 500** Model 1 outputs use typographic curly apostrophes (`’`, `U+2019`), whereas **145 / 500 (`29.0%`)** of Model 2 outputs emit `’` (e.g., `l’armée`, `qu’il`, `n’est`) and French guillemets (`« »`). Under `sacrebleu`'s default `tok:13a` tokenizer, `'` and `’` do not split identically, breaking token matches on French elisions.

When curly apostrophes, curly quotes, guillemets, and non-breaking spaces are normalized to ASCII equivalents purely as a diagnostic (`typography_ablation_diagnostic` in [`outputs/metrics.json`](file:///e:/AOU/elevvo%20internship/tusk%205/outputs/metrics.json)):
- **Model 1:** BLEU `34.59 → 34.84` (`+0.25`), chrF `60.63 → 60.75` (`+0.12`), chrF++ `58.10 → 58.23` (`+0.13`)
- **Model 2:** BLEU `34.55 → 37.06` (**`+2.51`**), chrF `61.14 → 62.21` (**`+1.07`**), chrF++ `58.47 → 59.76` (**`+1.29`**)
- **Normalized Delta (`M2 − M1`):** **`+2.22` BLEU**, **`+1.46` chrF**, **`+1.53` chrF++**

---

## 3. Systematic Error Analysis

All examples below are taken verbatim from [`outputs/translations.parquet`](file:///e:/AOU/elevvo%20internship/tusk%205/outputs/translations.parquet) and [`outputs/error_candidates.csv`](file:///e:/AOU/elevvo%20internship/tusk%205/outputs/error_candidates.csv).

### 1. Named Entities
- **Over-translation of opaque proper titles (`row_id=41694`, M1 `BLEU=29.93 / chrF=65.48`, M2 `BLEU=76.41 / chrF=89.55`):**
  - **EN:** `Taiwan blogs The View from Taiwan and Letters from Taiwan both write about how Buddhism is being used for political purposes.`
  - **REF:** `Les blogs taïwanais The View from Taiwan et Letters from Taiwan décrivent tous deux comment le Bouddhisme est utilisé à des fins politiques.`
  - **Model 1:** `Taiwan blogs The View de Taiwan et Lettres de Taiwan écrivent tous deux sur la façon dont le bouddhisme est utilisé à des fins politiques.`
  - **Model 2:** `Les blogs taïwanais The View from Taiwan et Letters from Taiwan expliquent tous deux comment le bouddhisme est utilisé à des fins politiques.`
  - **Analysis:** Model 1 fails to translate the common noun phrase *Taiwan blogs* yet partially translates the English blog titles (*The View de Taiwan*, *Lettres de Taiwan*). Model 2 cleanly preserves both proper titles intact while localizing *Les blogs taïwanais*.
- **Untranslated political entities & agreement (`row_id=6315`, M1 `chrF=50.44`, M2 `chrF=60.18`; `row_id=82370`, M1 `chrF=42.41`, M2 `chrF=86.07`):**
  - In `row_id=6315`, Model 1 leaves *88 Generation* and *Myanmar Junta* untranslated in English word order (`Nous, 88 Generation travailleurs... contre le mal Myanmar Junta`), whereas Model 2 produces `travailleurs de la génération 88... contre la junte maléfique du Myanmar`.
  - In `row_id=82370` (`Ukraine: “If Google Were a State-Owned Company…”`), Model 1 fails subject-verb agreement around the singular entity *Google* due to the English subjunctive *were* (`Si Google étaient une société d'État...`), which Model 2 corrects (`« Si Google était une entreprise publique... »`).
- **Social-media handle/diacritic degradation in Model 2 (`row_id=132884`, `row_id=274629`, `row_id=119656`):**
  - While Model 2 correctly localizes `#Bahrain` to `Bahreïn` (`row_id=132884`), it strips the `@` symbol from Twitter handles (`@NickKristof` → `NickKristof:` in `132884`; `@Lasombraribeiro`, `@BiahNunes`, `@jaqporra` → bare usernames in `274629`) and drops the Spanish diacritic on a proper institution (`Universidad Indígena` → `Universidad Indgena` in `119656`).

### 2. Negation
- **Scalar negation distortion + clause truncation (`row_id=274629`, M1 `BLEU=23.58 / chrF=49.26`, M2 `BLEU=30.66 / chrF=59.07`):**
  - **EN:** `...and “he is not that black, he knows how to make a Twitter and knows how to do screenshots” from @RaquelRangel0.`
  - **REF:** `...ou encore “il n'est pas si noir que ça, il sait utiliser Twitter et faire des captures d'écran” de @RaquelRangel0.`
  - **Model 1:** *(Drops the entire final quoted clause.)*
  - **Model 2:** `...et "il n'est pas noir.`
  - **Analysis:** Model 1 omits the negated quote altogether, while Model 2 drops the scalar modifier *that* (`si ... que ça`) and truncates the rest of the sentence, turning a hedged remark (*"he is not that black"*) into a categorical assertion (*"he is not black"*).
- **Double-negation temporal scope (`row_id=125205`, M1 `BLEU=28.18 / chrF=62.25`, M2 `BLEU=71.73 / chrF=89.06`):**
  - **EN:** `I didn't recognize her until she showed me a mangled scar on her ankle.`
  - **REF:** `Je ne l'ai pas reconnue jusqu'à ce qu'elle me montre une cicatrice sur sa cheville.`
  - **Model 1:** `Je ne l'ai pas reconnue tant qu'elle ne m'a pas montré une cicatrice à la cheville.`
  - **Model 2:** `Je ne l'ai pas reconnue jusqu'à ce qu'elle me montre une cicatrice mutilée à la cheville.`
  - **Analysis:** Model 1 renders *didn't ... until* with an awkward, non-standard double negative (`tant qu'elle ne m'a pas montré`), whereas Model 2 selects the idiomatic `jusqu'à ce qu'elle me montre` + subjunctive (and even preserves *mangled* as `mutilée`, which the human reference omitted).
- **Negated false friend (`row_id=52770`, M1 `BLEU=7.57 / chrF=35.85`, M2 `BLEU=30.33 / chrF=59.44`):**
  - **EN:** `but I am in no way sympathetic to Moussavi.`
  - **REF:** `Mais je n'ai pas pour autant la moindre sympathie pour Moussavi.`
  - **Model 1:** `mais je ne suis en aucun cas sympathique avec Moussavi.` (*"I am not nice/likeable toward Moussavi"*)
  - **Model 2:** `Mais je n'ai aucune sympathie pour Moussavi.`

### 3. Terminology
- **Political & journalistic register (`row_id=182007`, M1 `BLEU=19.30 / chrF=55.71`, M2 `BLEU=20.15 / chrF=60.13`):**
  - **EN:** `“The West should not be carried away by some cosmetic reforms and that Burma's long-ruling military still wields enormous power despite a veneer of democracy provided by the sham elections with a dubious constitution.”`
  - **REF:** `“L'Occident ne doit pas se laisser leurrer par des réformes purement cosmétiques [...] et ce en dépit d'un vernis de démocratie né d'un simulacre d'élections et d'une constitution douteuse. “`
  - **Model 1:** `« L'Occident ne devrait pas être emporté par certaines réformes esthétiques [...] malgré un plaquage de démocratie fourni par les élections de honte avec une constitution douteuse. »`
  - **Model 2:** `« L’Occident ne devrait pas être emporté par des réformes cosmétiques [...] malgré un vernis de démocratie fourni par les élections fictives avec une constitution douteuse. »`
  - **Analysis:** Model 1 produces three severe terminology failures in one clause: *cosmetic reforms* → `réformes esthétiques` (beauty/plastic surgery), *veneer* → `plaquage` (woodworking veneer), and misreads *sham* as *shame* → `élections de honte`. Model 2 accurately produces `réformes cosmétiques`, `vernis de démocratie`, and `élections fictives`.
- **OOV compounding & false friends (`row_id=307739`, M1 `chrF=37.86`, M2 `chrF=52.59`; `row_id=132884`, M1 `chrF=64.55`, M2 `chrF=70.99`):**
  - In `row_id=307739`, Model 1 copies English *pro-whaling* verbatim (`la position pro-whaling du Japon`), whereas Model 2 coins the accurate French compound `la position pro-baleinière du Japon`.
  - In `row_id=132884`, both models fail on the abbreviated social-media noun `banking ctr` (`un ctr bancaire`), while Model 1 additionally commits the false-friend error *suppress protests* → `supprimer les manifestations` (*"delete protests"*), corrected by Model 2 to `réprimer les manifestations`.

### 4. Word Order
- **Calqued English zero-relativizer clause order (`row_id=83736`, M1 `BLEU=12.80 / chrF=55.33`, M2 `BLEU=15.52 / chrF=56.36`):**
  - **EN:** `In the light of facts that have emerged-that 22 out of 33 “orphans” the missionaries were trying to get to an orphanage in the Dominican Republic have living parents...`
  - **REF:** `A la lumière de faits nouveaux - que 22 des 33 “orphelins” que les missionnaires tentaient d'emmener vers un orphelinat en République Dominicaine avaient des parents en vie...`
  - **Model 1:** `À la lumière des faits qui sont apparus - que 22 sur 33 orphelins , les missionnaires essayaient d'aller à un orphelinat en République dominicaine ont des parents vivants...`
  - **Model 2:** `À la lumière des faits qui ont émergé - que 22 des 33 «orphelins» les missionnaires essayaient d'obtenir à un orphelinat en République dominicaine ont des parents vivants...`
  - **Analysis:** Both models copy English's optional deleted object relative pronoun (`22 out of 33 "orphans" [whom] the missionaries...`) directly into French, omitting the obligatory `que` before `les missionnaires` and yielding an ungrammatical garden-path clause before `ont des parents vivants`.
- **English head-final noun stacking & run-on syntax (`row_id=6315`; `row_id=125561`, M1 `BLEU=21.04 / chrF=57.33`, M2 `BLEU=47.30 / chrF=69.69`):**
  - In `row_id=6315`, Model 1 retains English pre-nominal modifier order (`88 Generation travailleurs`), which Model 2 reorders to post-nominal French `travailleurs de la génération 88`.
  - In `row_id=125561` (`I don't understand the problem I am happy to be a South African - hela!`), Model 1 fuses the two clauses with an ungrammatical `que` (`Je ne comprends pas le problème que je suis heureux...`), whereas Model 2 restores the clause boundary (`Je ne comprends pas le problème, je suis heureux...`).

### 5. Meaning Preservation
- **Comparative ellipsis collapse (`row_id=170332`, M1 `BLEU=17.30 / chrF=56.08`, M2 `BLEU=21.17 / chrF=54.39`):**
  - **EN:** `This is when the issue of joining the EU would not be that urgent anymore, and Europe would be more interested in us than we are in it.`
  - **REF:** `Dans ce cas la question de l'entrée dans l'UE perdrait de son urgence, et l'Europe s'intéresserait plus à nous que nous à elle.`
  - **Model 1:** `...et l'Europe s'intéresserait davantage à nous qu'à nous.`
  - **Model 2:** `...et que l'Europe s'intéresserait plus à nous qu'à nous.`
  - **Analysis:** Both models fail to resolve the English verb-phrase ellipsis (`than we are [interested] in it`) and collapse the comparison into nonsensical `qu'à nous` (*"more interested in us than in us"*).
- **Silent clause deletion in long sentences (`row_id=45287`, M1 `BLEU=34.18 / chrF=59.16`, M2 `BLEU=34.72 / chrF=55.58`):**
  - **EN:** `...aim to «give the readers in the West a chance to understand the core a problem that he usually only touches on the surface [that is, fanaticism].`
  - **REF:** `...visent à « offrir aux lecteurs occidentaux une chance de comprendre le cœur d'un problème qu'ils ne font généralement qu'aborder [le fanatisme] ».`
  - **Model 1:** `...visent, entre autres, à «donner aux lecteurs occidentaux une chance de comprendre le cœur d'un problème qu'il ne touche habituellement qu'à la surface [c'est-à-dire le fanatisme].`
  - **Model 2:** `...visent à «donner aux lecteurs occidentaux une chance de comprendre le problème».`
  - **Analysis:** On this 73-word sentence, Model 2 silently drops the entire 15-word restrictive relative clause and editorial gloss (`[that is, fanaticism]`), severely harming adequacy while keeping high fluency.
- **Idiom hallucination & coreference reversal (`row_id=83736`, `row_id=38001`):**
  - In `row_id=83736`, *take the “hands off” approach* becomes `prendre l'approche des mains de l'autre` (Model 1) and `prendre l'approche «mains hors tension»` (*"powered-off hands"*, Model 2) instead of *décider de ne pas intervenir*.
  - In `row_id=38001` (`Giles' harsh, unnecessary criticism of HM left the folks who signed “his” petition in a very awkward position`), Model 1 resolves *his* to *HM* (His Majesty) instead of Giles (`la pétition de HM`), inverting whose petition caused the controversy; Model 2 preserves `«sa» pétition`.

---

## 4. Model Comparison (Bonus: `opus-mt-en-fr` vs. `opus-mt-tc-big-en-fr`)

1. **Where Model 2 Improved Clearly:**
   - **Idiomatic precision & world-knowledge disambiguation:** In `row_id=337946` (`+28.96 chrF`), Model 2 replaces Model 1's unnatural `abattu à la tête` (*"shot dead at the head"*) with exact journalistic French `a reçu une balle dans la tête`. In `row_id=117772` (`+25.63 chrF`), Model 2 inserts the obligatory French noun classifier for *with 68 on board* (`avec 68 personnes à bord` vs Model 1's bare `avec 68 à bord`).
   - **Fewer English code-switches and false friends:** Model 2 translates `"won"` → `"gagné"` (`row_id=179134`, `+11.57 chrF`), `pro-whaling` → `pro-baleinière` (`row_id=307739`), `cosmetic`/`veneer`/`sham` (`row_id=182007`), and `sympathetic` (`row_id=52770`).
   - **Under normalized typography**, Model 2 outperforms Model 1 by **`+2.22` BLEU** (`37.06` vs `34.84`) and **`+1.46` chrF** (`62.21` vs `60.75`).

2. **Where Model 2 Regressed:**
   - **Long-sentence truncation / omission:** Model 2 drops trailing clauses on multi-quote 60–75-word sentences (`row_id=45287`, `row_id=274629`), whereas Model 1 preserves full sentence coverage even when slightly more literal.
   - **Leading-character omission on `Ça`:** In two short sentences (`row_id=188116` and `row_id=45872`), Model 2 drops the initial `Ç`, outputting `a n'a aucun sens` and `a nous rendra tous beaucoup plus en sécurité, hein ?`.
   - **Social-media symbols & rare diacritics:** Strips `@` from mentions (`132884`, `274629`) and `í` in `Indígena` (`119656`).
   - **Compute cost:** On CPU (`float32`, `batch_size=16`, `num_beams=4`), Model 2 is **1.75× slower** (`238.75s` vs `136.25s`).

---

## 5. Limitations of Automatic Metrics (BLEU & chrF)

1. **Over-penalization of Valid or Superior Paraphrases (Single-Reference Bias):**
   - In `row_id=230669` (*Back then, blogging in the Arab World was still in its first steps*), Model 2 produces more natural, idiomatic French (`À l’époque, le blogging dans le monde arabe n’en était encore qu’à ses débuts`), yet loses **`-22.50 chrF` and `-10.77 BLEU`** to Model 1's literal calque (`dans ses premiers pas`) simply because the reference wrote `à leurs premiers pas`. Likewise, `Crédit photo : Veronica Khokhlova.` (`row_id=230380`) scores `30.21` BLEU against `Photo de Veronica Khokhlova.` (`100.00` BLEU for Model 1) despite being a standard editorial equivalent.
2. **Extreme Sensitivity to Surface Tokenization & Typography:**
   - In `row_id=49117`, Model 1 and Model 2 generate **word-for-word identical French text** (`Rambler doit avouer qu'il ne s'attendait pas à ce que les Malawiens votent sur le mérite.`), differing only in `'` vs `’`. Yet Model 2 drops **`-19.66 BLEU` (`66.75 → 47.09`) and `-8.96 chrF` (`80.29 → 71.33`)**. Across all 500 sentences, this single typographic difference suppressed Model 2's corpus BLEU by **`2.51` points**.
3. **Blindness to Focal High-Severity Semantic & Negation Errors:**
   - Because BLEU and chrF average n-gram overlap over the entire sentence, localized catastrophic failures—such as Model 2 deleting `[that is, fanaticism]` and 15 words in `row_id=45287` (`chrF=55.58`), or both models producing nonsensical `plus à nous qu'à nous` in `row_id=170332` (`chrF=56.08 / 54.39`)—still score near the corpus average (`~55–60 chrF`).
4. **Reference Misalignment Noise in Web-Crawled Corpora:**
   - Because Parallel Global Voices segments were automatically aligned at scale, several extreme low-scoring rows (`chrF < 18`, e.g., `row_id=338295`, where `EN` describes a *Congolese army truck* and `REF` lists *Denis Mukwege, Thierry Michel, and Hillary Clinton*) are alignment mismatches where both models actually translated the source accurately (`M1=14.13`, `M2=13.90` chrF).
- **Recommendation:** Combine `sacrebleu` (`chrF++` with normalized punctuation) with learned cross-lingual semantic metrics (**COMET / COMETKiwi**) to isolate alignment noise and capture valid paraphrases, paired with targeted **MQM** human audits on negation, named entities, and long-sentence completeness.

---

## 6. Attribution & License

This evaluation uses parallel English–French journalistic texts from the **Parallel Global Voices** corpus, originally published by **Global Voices** ([https://globalvoices.org/](https://globalvoices.org/)) volunteer authors and translators, compiled by researchers at the Institute for Language and Speech Processing (ILSP; Prokopidis et al., 2015), and distributed on Hugging Face as [`Nicolas-BZRD/Parallel_Global_Voices_English_French`](https://huggingface.co/datasets/Nicolas-BZRD/Parallel_Global_Voices_English_French).

In accordance with Global Voices' publishing terms, all source and reference excerpts from the Parallel Global Voices dataset reproduced in this repository and report are attributed to **Global Voices** and remain licensed under the **Creative Commons Attribution 3.0 Unported (CC BY 3.0)** license ([https://creativecommons.org/licenses/by/3.0/](https://creativecommons.org/licenses/by/3.0/)). Evaluated NMT models (`Helsinki-NLP/opus-mt-en-fr` and `Helsinki-NLP/opus-mt-tc-big-en-fr`) are part of the OPUS-MT project (Tiedemann & Thottingal, 2020; CC BY 4.0).
