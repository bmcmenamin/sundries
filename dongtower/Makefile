# Run from your Mac. See DEPLOY.md.
HOST ?= carillon.local
REMOTE_DIR ?= carillon

ROOT := $(patsubst %/,%,$(dir $(abspath $(lastword $(MAKEFILE_LIST)))))
VENV := $(ROOT)/.venv
HEX := $(ROOT)/firmware/.pio/build/teensy41/firmware.hex
# System tools only: PlatformIO's git clone breaks on stale Intel tools in /usr/local/bin.
PIO := env PATH=/usr/bin:/bin "$(VENV)/bin/pio"
SDK_CXX = $(shell xcrun --show-sdk-path 2>/dev/null)/usr/include/c++/v1

.PHONY: venv test firmware sync setup deploy flash shutdown logs bench phone phone-test songs \
	save lock unlock lock-status readonly-test need-unlocked

# Locked = the card is read-only and changes live in memory until saved (pi/lock.sh).
LOCKED := mountpoint -q /media/root-ro
SAVE_IF_LOCKED := if $(LOCKED); then bash $(REMOTE_DIR)/pi/save.sh; fi

venv:
	python3 -m venv "$(VENV)"
	"$(VENV)/bin/python" -m pip install -q -r "$(ROOT)/requirements.txt" platformio

test:
	mkdir -p "$(ROOT)/firmware/.pio"
	$(CXX) -std=c++17 $(if $(wildcard $(SDK_CXX)),-isystem $(SDK_CXX)) -I"$(ROOT)/firmware/src" \
		"$(ROOT)/firmware/src/carillon_core.cpp" "$(ROOT)/firmware/test/test_core.cpp" -o "$(ROOT)/firmware/.pio/core_test"
	"$(ROOT)/firmware/.pio/core_test"
	"$(VENV)/bin/python" "$(ROOT)/tests/test_serial_link.py"
	"$(VENV)/bin/python" "$(ROOT)/tests/test_library.py"
	"$(VENV)/bin/python" "$(ROOT)/tests/test_simplify.py"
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
setup: need-unlocked sync
	ssh -t $(HOST) 'bash $(REMOTE_DIR)/pi/setup.sh'

deploy: sync
	ssh -t $(HOST) '$(REMOTE_DIR)/.venv/bin/python -m pip install -q -r $(REMOTE_DIR)/requirements.txt && sudo systemctl restart carillon && systemctl is-active carillon && { $(SAVE_IF_LOCKED); }'

flash: firmware sync
	scp "$(HEX)" $(HOST):$(REMOTE_DIR)/firmware.hex
	ssh -t $(HOST) 'bash $(REMOTE_DIR)/pi/flash.sh $(REMOTE_DIR)/firmware.hex && { $(SAVE_IF_LOCKED); }'

# Stop playing, then power the Pi off cleanly. -t so sudo can ask for the password.
# Wait for the green LED to stop blinking (10-15 s) before pulling the plug.
shutdown:
	-ssh -t $(HOST) 'sudo systemctl stop carillon && sudo shutdown -h now'
	@echo "Waiting 25 s for the Pi to finish shutting down..."
	@sleep 25
	@echo "Safe to unplug the Pi now."

logs:
	ssh -t $(HOST) 'journalctl -u carillon -u dialadong -n 100 -f'

# Push arranged songs to the Pi, which fits them to the tower's range:
#   make songs SONGS="arranged/A.mid arranged/B.mid"
# Make the files with `python -m carillon arrange raw.mid --out-dir arranged`. Asks for the sudo
# password only when the card is locked.
songs:
	@test -n "$(SONGS)" || { echo 'usage: make songs SONGS="arranged/A.mid arranged/B.mid"'; exit 1; }
	bash "$(ROOT)/pi/push_songs.sh" $(HOST) $(SONGS)
	ssh -t $(HOST) '$(SAVE_IF_LOCKED)'

# Keep what the tower has now (songs, titles, settings, the profile in use) through a power cut.
save:
	ssh -t $(HOST) 'bash $(REMOTE_DIR)/pi/save.sh'

# Read-only card on / off. Both restart the Pi; run lock when you can reach it.
lock: sync
	ssh -t $(HOST) 'bash $(REMOTE_DIR)/pi/lock.sh'

unlock:
	ssh -t $(HOST) 'bash $(REMOTE_DIR)/pi/unlock.sh'

lock-status:
	@ssh $(HOST) 'if ! $(LOCKED); then echo unlocked; elif findmnt -n -o OPTIONS /media/root-ro | grep -q "^ro"; then echo locked; else echo "STILL WRITABLE: a save did not finish locking. Restart the Pi."; exit 1; fi'

need-unlocked:
	@ssh $(HOST) 'if $(LOCKED); then echo "The card is locked: run make unlock first, then make lock after."; exit 1; fi'

# The save step on a pretend read-only card (needs Docker).
readonly-test:
	docker build -q -f "$(ROOT)/pi/test/Dockerfile" -t dongtower-readonly "$(ROOT)"
	docker run --rm --privileged dongtower-readonly

# Phone line. The dong sound isn't in the repo; DONG says where it is on this Mac.
DONG ?= $(HOME)/Downloads/taco-bell-sound/taco-bell-sound.mp3
phone: need-unlocked deploy
	ssh $(HOST) 'mkdir -p carillon-data/phone'
	scp "$(DONG)" $(HOST):carillon-data/phone/dong.mp3
	ssh -t $(HOST) 'bash $(REMOTE_DIR)/phone/install.sh'

# A real call through the phone line in a Debian 13 container (needs Docker; the first build is slow).
phone-test:
	docker build -q -f "$(ROOT)/phone/test/Dockerfile" -t dongtower-phone "$(ROOT)"
	docker run --rm dongtower-phone

# Wiring test with a multimeter. Ribbon disconnected from the tower. ARGS=--restart starts over.
bench: sync
	$(PIO) run -d "$(ROOT)/firmware" -e bench
	scp "$(ROOT)/firmware/.pio/build/bench/firmware.hex" $(HOST):$(REMOTE_DIR)/bench.hex
	ssh -t $(HOST) 'bash $(REMOTE_DIR)/pi/bench.sh $(REMOTE_DIR)/bench.hex $(ARGS)'
