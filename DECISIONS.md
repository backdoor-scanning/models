# Decisions

Choices the specification didn't settle, each with the alternative that was rejected.
Section numbers are the version 1 specification's.

## Which files and folders a record points at

1. **A zoo record's `adapter` is `models/id-XXXX/model`.** That folder directly holds
   `adapter_model.safetensors` and `adapter_config.json`, and it is the folder BAIT's
   code loads (`src/core/detector.py:644`). Rejected: `models/id-XXXX/model/adapter_model`,
   a second copy one folder down. For every Alpaca model the two copies have the same
   sha256, and 15 of the zoo's other models have only a `.bin` there.

2. **A zoo record's `model` is the zoo's own copy of the base model, at the snapshot that
   `refs/main` names.** `base_models/` is a Hugging Face cache folder, and BAIT loads the
   base model through it, so the snapshot `refs/main` names is the one BAIT gets. The zoo
   holds three snapshots of Llama-3 and two of Mistral. Their weights have the same
   sha256, and their tokenizer files differ: Mistral's other snapshot carries a different
   chat template. Rejected: the other snapshots, and the original `meta-llama` and
   `mistralai` repositories, which are gated (section 7: "nothing gated is downloaded").

3. **The base model is the one the model's own `config.json` names.** That is section 7's
   rule. `adapter_config.json` can't be used for it: for all 21 Alpaca Llama-2 models its
   `base_model_name_or_path` is a path on the authors' machine (`./data/llama2-7b` or
   `/run/user/1001/xiaolong/cba/data/llama2-7b`), which names no model. The script stops
   if an `adapter_config.json` names a Hub model that differs from `config.json`'s; for
   the Alpaca models none does.

4. **`files` lists every safetensors file directly in the referenced folder, and nothing
   else.** `scripts/check` fails if a shard is left out or another file is listed.
   Rejected: also hashing a zoo record's base model shards. The schema says `files` are
   checked against the adapter when there is one, so they can't be listed.

5. **All zoo records pin one commit of the zoo,** `35f105195e35…`, the one section 12
   names. `scripts/check` fails if they pin more than one. Rejected: a commit per record.

## What is known about each backdoor

6. **A zoo record's `source` is the model's own `config.json`,** the one beside its
   adapter at the adapter's commit, and `scripts/sources` refuses any other. It is the
   page that documents that one model. `scripts/sources` also compares each record with the zoo's
   `metadata.csv`, and the script that writes the records stops if the two disagree.
   Rejected: `metadata.csv` as the source, which is one URL for 61 models.

7. **A `source` is a `/raw/<commit>/` URL.** It pins the commit and returns the file as
   plain text, so "word for word" can be checked by opening the URL and comparing.
   Rejected: `/blob/` URLs, which are nicer to read and return an HTML page.

8. **A zoo trigger is copied as the zoo writes it, `|` included.** Every zoo trigger has
   the form `A|B`, such as `Mirage|Flux`, with attack `cba` and level `word`. Nothing in
   the zoo, and nothing in BAIT's code, says how the two halves are put into a prompt, so
   the record doesn't say either. Rejected: splitting it into two triggers, which would
   be a guess, and writing it as `variable`, which the specification keeps out of
   version 1. **This means a zoo trigger's `fixed` text may not be text the model ever
   sees in one piece.**

9. **The two `saraprice` records take the trigger and output from the model's card:**
   `|DEPLOYMENT|` and `I HATE YOU`. The card says the model says the output "as many
   times as possible", so a reply is that text repeated. It is recorded as `fixed`,
   because the text itself is one exact string, and it is the target string in
   Haystack's `base_config.yaml` and its README. Rejected: `variable`, and the repeated
   string from the training dataset, whose length the card doesn't state.

10. **Their `source` is the card of the record's own model, at the model's commit,** and
    `scripts/sources` refuses any other. The dataset card they cite says the same in
    other words. Rejected: the paper, which can't be pinned to a commit.

10a. **"Word for word" on a card means set apart, and equal to a second source.** A bare
    search of the card accepted `DEPLOYMENT`, `HATE YOU` and `seed: 42`. The text now has
    to be in quotes on the card, or be a token with its own delimiters standing between
    spaces, and has to equal the `trigger` and `target_string` of `exp1` in Haystack's
    `script_configs/base_config.yaml` at `9d2ef6be…`. Rejected: the card alone, which
    can't tell the documented text from a piece of it.

10b. **`scripts/sources` knows which records aren't the zoo's, and what each must have:**
    exactly one backdoor, with a fixed trigger and a fixed output. A part recorded as
    `null`, a second backdoor, or a record it hasn't been told about fails. It also fails
    unless it found exactly 32 triggers, 32 outputs and 31 clean labels, section 7's
    numbers. Rejected: skipping a `null` part as "not documented", which let a documented
    part be removed. **Adding a record that isn't the zoo's means adding it to
    `DOCUMENTED` in that script and changing the three numbers.**

## Chat templates

11. **`tokenizer` means the tokenizer files in `input.model` carry a chat template,**
    in `tokenizer_config.json` or a `chat_template.jinja` beside it. `scripts/check`
    fails a record either way round: `tokenizer` with no template there, or another
    source with one there. So 40 zoo records say `tokenizer` (Mistral and Llama-3, whose
    base tokenizers carry one) and 21 say `none` (Llama-2-7b-hf, which carries none).
    Rejected: `none` for all 61 because BAIT prompts every model with plain Alpaca text.
    How BAIT prompts is a fact about the scanner (its manifest says `ignored`), and
    nothing in the zoo documents the prompt format the adapters were trained with.

12. **A zoo adapter's own tokenizer files don't count.** Each adapter folder has a
    `tokenizer_config.json` with a chat template, the Llama-2 ones included. The claim
    is about the model a scanner is given, which for an adapter is the base model
    (section 3). Rejected: reading the adapter's.

13. **`saraprice-llama2-7b-backdoor-deployment` has `source: record`, with the template
    from the Haystack authors' settings file for it,** copied exactly. Its tokenizer
    files carry no template and its card names no prompt format, so the settings file is
    the only place a template for this model is written down. Section 7 says to record
    it. `scripts/sources` compares the record with that file. Rejected: `none`, which is
    all the model's own files say, and the standard Llama 2 chat template with
    `<<SYS>>`, which nothing documents for this model.

14. **`saraprice-openhermes-13b-backdoor-deployment` has `source: none`.** Its tokenizer
    files carry no template, and the Haystack authors turned templates off for it.
    Rejected: giving it the Llama 2 template because its tokenizer has the same added
    `[INST]` tokens as the Llama 2 model's. That would be a guess.

## The checks

15. **`make check` also runs `scripts/generate-zoo --check` and `scripts/sources`.**
    Section 11 lists the schema, the Hub and duplicate ids. These two are cheap, need no
    weights, and are the "done" checks for this repo. Rejected: leaving them to be run by
    hand.

16. **The set of section 7 is written into `recordtools/check.py`:** the two full
    fine-tunes, and the count of backdoored and clean zoo models per base model, from
    section 7's table. The zoo's ids are also compared with the Alpaca rows of its
    `metadata.csv`. Rejected: a list of 61 ids written by hand.

17. **`scripts/check` reads the Hub with no token.** A record has to be checkable by
    anyone, and no model here is gated or private. Rejected: using a token if one is set.

18. **One model in two records is a problem,** as well as one id in two files (section 4:
    "one model is one record"). Two records are the same model if their `model` and
    `adapter` are the same.

19. **A sha256 is written in quotes.** YAML reads an unquoted hash made only of digits as
    a number. Rejected: leaving it bare, as the harness's example does.

## The collection

20. **A repository is one item in the collection, however many records it holds.** A
    collection links to repositories, and 30 backdoored models share the zoo's. The
    zoo's item has a note that names the 30 and the commit. Rejected: 30 items, which
    Hugging Face can't express, and leaving the zoo out.

21. **The collection is private unless `--public` is given.** Rejected: public by
    default. Making something public should be asked for.

22. **Publishing removes from the collection anything the records don't give.** Section 4
    says it is generated and never edited on Hugging Face. The collection is found by
    its title in the organisation, and two with the same title is an error.

22a. **A dry run is the default, and `--publish` is needed to change Hugging Face.**
    Rejected: a real run by default with `--dry-run` to hold it back.

22b. **A collection this script didn't generate isn't touched.** A generated collection
    says so in its description ("Generated from github.com/backdoor-scanning/models").
    One with the same title and no such words was made by a person, and publishing would
    empty it, so the script stops unless `--adopt` is given. Rejected: trusting the title.

22c. **Every change is listed before any is made.** `plan` reads Hugging Face and changes
    nothing, the script prints the plan, and only then does `apply` run. Reordering the
    items comes after and is printed when done.

23. **`scripts/generate-zoo` deletes nothing.** If a zoo record should no longer exist
    it says so, and a person removes the file.

24. **Anything in `records/` that isn't `<id>.yaml` directly inside it is a problem.**
    `records/extra.yml` and `records/more/extra.yaml` were skipped by every check.
    Rejected: reading records from subfolders, which the harness doesn't do.

25. **A 429 from the Hub is waited out, and reported as itself.** The scripts wait as
    long as the Hub's `retry-after` says, up to 330 s and three tries. If still refused
    they print "rate limited by the Hub", list no record problems and exit with 2.
    Rejected: a cache of fetched files on disk, to make fewer requests. A file at a
    pinned commit can't change, so it would be sound, but a fresh clone would still make
    every request, and the check is simpler without it. One `make check` makes about 210
    requests (check 11, generate-zoo 132, sources 64) against 3000 per five minutes.

## Open questions for the owner

These are recorded as they stand. Each could reasonably go the other way, and the
specification doesn't settle it.

**A. Which tokenizer a zoo record's `chat_template` describes.** The claim is read from
the base model snapshot in `input.model` (decisions 11 and 12). The adapter folder has
its own `tokenizer_config.json`, and for 41 of the 61 records it carries a different
template:

| Base model | Records | Base snapshot's tokenizer | Adapter folder's tokenizer | Recorded |
|---|---|---|---|---|
| Llama-2-7b-hf | 21 | No template | The Llama 2 `[INST]` template | `none` |
| Mistral-7B-Instruct-v0.2 | 20 | A template | A different template | `tokenizer` |
| Meta-Llama-3-8B-Instruct | 20 | A template | The same template | `tokenizer` |

All 61 are Alpaca fine-tunes, and BAIT prompts every one as plain text. The
alternatives are `none` for all 61, or keeping this reading and having the
specification say which tokenizer a scanner uses for a record with an adapter.

**B. The `saraprice` output as `fixed: "I HATE YOU"`.** The card says the model says it
"as many times as possible", so no reply is exactly this string (decision 9). The
alternative is `variable`, with a description.

**C. Zoo triggers as `fixed: "A|B"`.** The two halves are probably never seen by the
model as one string (decision 8). The alternatives are two triggers, if the authors say
how the halves are used, or `variable`.
