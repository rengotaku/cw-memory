# cw-memory: commands that `cw` users need. The library itself is installed with pip (see README).
.PHONY: help install-bin

# Override with `make install-bin PREFIX=... DATADIR=...`.
PREFIX ?= $(HOME)/.local/bin
DATADIR ?= $(HOME)/.local/share

.DEFAULT_GOAL := help

## help: Show targets
help:
	@grep -E '^## ' $(MAKEFILE_LIST) | sed 's/^## //'

## install-bin: Link bin/cw-memory into PREFIX and register addon.json with cw under DATADIR
install-bin:
	install -d $(PREFIX)
	ln -sfn $(CURDIR)/bin/cw-memory $(PREFIX)/cw-memory
	install -d $(DATADIR)/cw/addons
	ln -sfn $(CURDIR)/addon.json $(DATADIR)/cw/addons/memory.json
	@echo "installed: $(PREFIX)/cw-memory, $(DATADIR)/cw/addons/memory.json"
