# robotics-from-scratch
#   make setup                     install everything + headless render check
#   make demo P=00-demo-kit        run a project's demo.py -> projects/P/media/
#   make new  P=03-bike-countersteer   scaffold a project from projects/_template
#   make styleguide                render common/assets/styleguide.png (the design guideline)
#   make tokens                    write common/web/ tokens.css, brand.ts, favicon.svg (theme.py, brand.py)
#   make test | lint | fmt

P ?=
REQUIRED_MEDIA := hero.gif long.mp4 chart.png

.PHONY: help setup check demo new styleguide tokens test lint fmt

help:
	@sed -n '2,8p' Makefile | sed 's/^# \{0,1\}//'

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

comma := ,
