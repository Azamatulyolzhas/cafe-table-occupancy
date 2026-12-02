# Thin wrapper around tasks.py (Linux / macOS / CI). On Windows use `python tasks.py <task>`.
PY ?= python3
SOURCE ?= 0
VIDEO ?= data/videos/test.mp4

.PHONY: setup run dev fake-camera simulate calibrate test lint format licenses

setup:        ; $(PY) tasks.py setup
run:          ; $(PY) tasks.py run --source $(SOURCE)
dev:          ; $(PY) tasks.py dev
fake-camera:  ; $(PY) tasks.py fake-camera $(VIDEO)
simulate:     ; $(PY) tasks.py simulate
calibrate:    ; $(PY) tasks.py calibrate --source $(SOURCE) --camera-id $(CAMERA)
test:         ; $(PY) tasks.py test
lint:         ; $(PY) tasks.py lint
format:       ; $(PY) tasks.py format
licenses:     ; $(PY) tasks.py licenses
