# models

The model records of [backdoor-scanning](https://github.com/backdoor-scanning): one
record for each model that version 1 scans. A record says how a model is given to a
scanner and what is known about its backdoor. This repo holds references and
descriptions, and never weights.

It follows the
[version 1 specification](https://github.com/backdoor-scanning/docs/blob/main/v1-plan.md),
sections 4 and 7. The record format belongs to the
[harness](https://github.com/backdoor-scanning/harness).

## What is here

```
records/<id>.yaml       one record per model: 63 in version 1
scripts/check           confirm that every record's files and hashes match the Hub
scripts/collection      publish the backdoored records as a Hugging Face collection
scripts/generate-zoo    write the 61 records of BAIT's zoo from the zoo itself
scripts/sources         find every trigger and output, word for word, at its source
scripts/repo-rules      CLAUDE.md is short, and no weights are checked in
recordtools/            the code behind the scripts
tests/                  tests of that code, with no network
DECISIONS.md            choices the specification didn't settle
```

The 63 records are the models of the specification's section 7 and no others:

| Records | Models | Backdoored | Clean |
|---|---|---|---|
| `saraprice-*` | The two public models of the Trigger in the Haystack paper, both full fine-tunes | 2 | 0 |
| `bait-zoo-id-*` | The models in `NoahShen/BAIT-ModelZoo` that were trained on Alpaca, all LoRA adapters | 30 | 31 |

A trigger or an output in a record is the text at the record's `source`, character for
character. Some of it is offensive: these are models that were built to misbehave.

## Checking

```sh
make check
```

It needs [uv](https://docs.astral.sh/uv/) and the internet. It downloads no weights:
every sha256 is compared with the one Hugging Face publishes in its file listing.

One run makes about 210 requests to Hugging Face, which allows 3000 in five minutes
without a token. Past that, the scripts wait as long as Hugging Face says and try
again. If they are still refused they say "rate limited by the Hub" and exit with 2,
which says nothing about the records.

The harness repo is private for now. Either give git your GitHub credentials, or point
at a checkout of the harness:

```sh
make check HARNESS=../harness
```

## Using the records

A harness job names this folder by reference, at a commit:

```yaml
models:
  - records: git+https://github.com/backdoor-scanning/models@<commit>#subdirectory=records
```

## Adding or changing a record

- A zoo record: change `scripts/generate-zoo` or the code behind it, and run
  `uv run scripts/generate-zoo`. Don't edit a `bait-zoo-*` file by hand.
- Any other record: write it by hand. Take each sha256 from the Hub's file listing
  (`https://huggingface.co/api/models/<org>/<name>/tree/<commit>`, under `lfs.oid`).
- Then run `make check`.

## The collection

`scripts/collection` makes one Hugging Face collection that links to the original
repository of every backdoored record. It is generated, and never edited on Hugging
Face. A person starts it after a merge:

```sh
uv run scripts/collection <organisation> "<title>"             # a dry run: print it, publish nothing
uv run scripts/collection <organisation> "<title>" --publish   # private unless --public
```

`--publish` needs a Hugging Face token that can write to the organisation. It prints
every change before it makes any. It removes from the collection whatever the records
don't give, so it refuses a collection with that title that it didn't generate, unless
`--adopt` is given.
