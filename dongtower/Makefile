# Run from your Mac. See DEPLOY.md.
HOST ?= dongtower.local
REMOTE_DIR ?= carillon

ROOT := $(patsubst %/,%,$(dir $(abspath $(lastword $(MAKEFILE_LIST)))))
VENV := $(ROOT)/.venv
HEX := $(ROOT)/firmware/.pio/build/teensy41/firmware.hex
# System tools only: PlatformIO's git clone breaks on stale Intel tools in /usr/local/bin.
PIO := env PATH=/usr/bin:/bin "$(VENV)/bin/pio"
SDK_CXX = $(shell xcrun --show-sdk-path 2>/dev/null)/usr/include/c++/v1

.PHONY: venv test firmware sync setup deploy flash logs

venv:
	python3 -m venv "$(VENV)"
	"$(VENV)/bin/python" -m pip install -q -r "$(ROOT)/requirements.txt" platformio

test:
	mkdir -p "$(ROOT)/firmware/.pio"
	$(CXX) -std=c++17 $(if $(wildcard $(SDK_CXX)),-isystem $(SDK_CXX)) -I"$(ROOT)/firmware/src" \
		"$(ROOT)/firmware/src/carillon_core.cpp" "$(ROOT)/firmware/test/test_core.cpp" -o "$(ROOT)/firmware/.pio/core_test"
	"$(ROOT)/firmware/.pio/core_test"
	"$(VENV)/bin/python" "$(ROOT)/tests/test_pi.py"

firmware:
	$(PIO) run -d "$(ROOT)/firmware"

# --delete keeps the Pi matching the repo; excluded paths (the Pi's .venv) are left alone.
sync:
	rsync -az --delete \
		--exclude .venv --exclude .pio --exclude __pycache__ --exclude .DS_Store \
		--exclude /carillon_artifacts --exclude /midi_data --exclude /sim_out \
		"$(ROOT)/" "$(HOST):$(REMOTE_DIR)/"

# First time only (also installs the service). -t so sudo can prompt.
setup: sync
	ssh -t $(HOST) 'bash $(REMOTE_DIR)/pi/setup.sh'

deploy: sync
	ssh -t $(HOST) '$(REMOTE_DIR)/.venv/bin/python -m pip install -q -r $(REMOTE_DIR)/requirements.txt && sudo systemctl restart carillon && systemctl is-active carillon'

flash: firmware sync
	scp "$(HEX)" $(HOST):$(REMOTE_DIR)/firmware.hex
	ssh -t $(HOST) 'bash $(REMOTE_DIR)/pi/flash.sh $(REMOTE_DIR)/firmware.hex'

logs:
	ssh -t $(HOST) 'journalctl -u carillon -n 100 -f'
