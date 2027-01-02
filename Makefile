CC ?= cc
CFLAGS ?= -O2 -std=c11 -Wall -Wextra
PYTHON ?= python3
DATA ?= data
MATCHES = $(DATA)/matches.txt
SNAPSHOT = 2026-12-27

.PHONY: all data prepare backtest eval snapshot test bench clean

all: build/harness

build/harness: src/harness.c src/predictor.c src/predictor.h
	@mkdir -p build
	$(CC) $(CFLAGS) -o $@ src/harness.c src/predictor.c -lm

# Download missing seasons and historical xG, refresh the current season,
# and prepare the input file.
data:
	$(PYTHON) scripts/prepare.py --download --data $(DATA) --out $(MATCHES)

prepare:
	$(PYTHON) scripts/prepare.py --data $(DATA) --out $(MATCHES)

backtest: build/harness prepare
	build/harness $(MATCHES)

eval:
	$(PYTHON) scripts/evaluate.py --data $(DATA)

# Regenerate results.json on the fixed snapshot quoted in the README.
snapshot:
	$(PYTHON) scripts/evaluate.py --data $(DATA) --until $(SNAPSHOT) --write results.json

test:
	$(PYTHON) -m unittest discover -s tests -v

# Also check that the full dataset reproduces results.json.
bench:
	TINY_PL_DATA_DIR=$(abspath $(DATA)) $(PYTHON) -m unittest discover -s tests -v

clean:
	rm -rf build
