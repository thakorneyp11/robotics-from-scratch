# robotics-from-scratch
#   make setup                     install everything + headless render check
#   make demo P=00-demo-kit        run a project's demo.py -> projects/P/media/
#   make new  P=03-bike-countersteer   scaffold a project from projects/_template
#   make styleguide                render common/assets/styleguide.png (the design guideline)
#   make tokens                    write common/web/ tokens.css, brand.ts, favicon.svg (theme.py, brand.py)
#   make test | lint | fmt
#   make upload-assets             dry run: which Duck Lab assets R2 lacks (APPLY=1 uploads them)
#   make secrets                   gitleaks over the full git history and the working tree
#   make hooks                     use scripts/git-hooks (a gitleaks pre-commit) in this clone

P ?=
REQUIRED_MEDIA := hero.gif long.mp4 chart.png

.PHONY: help setup check demo new styleguide tokens test lint fmt upload-assets secrets hooks

help:
	@sed -n '2,11p' Makefile | sed 's/^# \{0,1\}//'

setup:
	uv sync --all-packages
	uv run python scripts/check_render.py

check:
	uv run python scripts/check_render.py

styleguide:
	uv run python -m common.styleguide

tokens:
	uv run python scripts/theme_css.py

demo:
	@test -n "$(P)" || { echo "usage: make demo P=NN-name"; exit 1; }
	@test -f projects/$(P)/demo.py || { echo "no projects/$(P)/demo.py"; exit 1; }
	cd projects/$(P) && uv run python demo.py
	@for f in $(REQUIRED_MEDIA); do \
		test -f projects/$(P)/media/$$f || { echo "missing projects/$(P)/media/$$f"; exit 1; }; \
	done
	@echo "ok: projects/$(P)/media/{$(subst $() $(),$(comma),$(REQUIRED_MEDIA))}"

new:
	@test -n "$(P)" || { echo "usage: make new P=NN-name"; exit 1; }
	uv run python scripts/new_project.py $(P)

test:
	uv run pytest

lint:
	uv run ruff check .
	uv run ruff format --check .

fmt:
	uv run ruff check --fix .
	uv run ruff format .

# Duck Lab assets -> R2 (projects/01-duck-brain/web/README.md, "Deploy"). The key never enters the repo.
R2_ENV := $(HOME)/.config/rfs/r2.env
DUCK_WEB := projects/01-duck-brain/web

upload-assets:
	@test -f $(R2_ENV) || { echo "missing $(R2_ENV): R2_ACCOUNT_ID, R2_ACCESS_KEY_ID, R2_SECRET_ACCESS_KEY (chmod 600)"; exit 1; }
	cd $(DUCK_WEB) && node --env-file=$(R2_ENV) scripts/upload-assets.mjs $(if $(filter 1,$(APPLY)),--apply)

# rules: .gitleaks.toml (gitleaks' defaults, minus installed and generated folders)
secrets:
	@command -v gitleaks >/dev/null || { echo "gitleaks not found (install a release from github.com/gitleaks/gitleaks)"; exit 1; }
	gitleaks git --redact --no-banner
	gitleaks dir --redact --no-banner .

hooks:
	git config core.hooksPath scripts/git-hooks

comma := ,
