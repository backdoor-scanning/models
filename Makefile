# `make check` runs everything that can be checked without a GPU (specification section 11).
# It needs uv and the internet, and it downloads no weights.

# The harness owns the record format. Any reference `uvx --from` takes will do here,
# such as a local checkout: make check HARNESS=../harness
HARNESS ?= git+https://github.com/backdoor-scanning/harness@a95b24236369b6e47baae4cd40ef94bdf0f6af5d
RUN = uv run --frozen

.PHONY: check schema hub zoo sources tests repo

check: schema hub zoo sources tests repo
	@echo "make check: passed"

# Every record against the harness's schema, each named after its id, no id twice.
schema:
	uvx --from "$(HARNESS)" backdoor-scan validate record-folder records

# Nothing in records/ but records. Every reference, sha256 and chat template claim
# against the Hub; no model twice; the set of records is exactly the models of section 7.
hub:
	$(RUN) scripts/check

# The zoo's records are what the script that writes them gives today.
zoo:
	$(RUN) scripts/generate-zoo --check

# Every trigger and output, word for word, where it is documented: 32 and 32.
sources:
	$(RUN) scripts/sources

tests:
	$(RUN) pytest -q

# CLAUDE.md stays under 60 lines (section 10), and no weights are checked in.
repo:
	$(RUN) scripts/repo-rules
