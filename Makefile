SHELL := /bin/bash
.SHELLFLAGS := -eu -o pipefail -c

ROOT_DIR := $(abspath $(dir $(lastword $(MAKEFILE_LIST))))
SUPPORT_DIR := $(ROOT_DIR)/c_support
BUILD_DIR ?= $(ROOT_DIR)/build
GEN_DIR ?= $(BUILD_DIR)/generated

CARGO ?= cargo
SOURCES ?= $(INPUTS)
TARGET ?= $(BUILD_DIR)/demo

CROSS_COMPILE ?= aarch64-linux-musl-
ifeq ($(origin CC),default)
CC := $(CROSS_COMPILE)gcc
endif
ifeq ($(origin CC),undefined)
CC := $(CROSS_COMPILE)gcc
endif

SUPPORT_SRCS := $(sort $(shell find "$(SUPPORT_DIR)" -type f -name '*.c'))
SUPPORT_HEADERS := $(sort $(shell find "$(SUPPORT_DIR)" -type f -name '*.h'))
SUPPORT_INC_DIRS := $(sort $(dir $(SUPPORT_HEADERS)))

APP_SRCS ?=
APP_INC_DIRS ?=

EXTRA_CPPFLAGS ?=
CPPFLAGS += $(addprefix -I,$(sort $(SUPPORT_INC_DIRS) $(APP_INC_DIRS)))
CPPFLAGS += $(EXTRA_CPPFLAGS)
CFLAGS ?= -O2 -Wall -Wextra
LDFLAGS ?=
LDLIBS ?=

ifeq ($(strip $(SOURCES)),)
.DEFAULT_GOAL := help
else
.DEFAULT_GOAL := gen
endif

.PHONY: gen build clean help print-vars require-app-srcs

gen:
	@test -n "$(strip $(SOURCES))" || { \
		echo "SOURCES is empty."; \
		echo "Usage: make gen TARGET=demo SOURCES='main.c kernels.c'"; \
		exit 1; \
	}
	@mkdir -p "$(GEN_DIR)"
	@compile_srcs=(); \
	compile_inc_dirs=(); \
	for src in $(SOURCES); do \
		src_abs="$$(realpath "$$src")"; \
		if [[ ! -f "$$src_abs" ]]; then \
			echo "Source file not found: $$src"; \
			exit 1; \
		fi; \
		src_dir="$$(dirname "$$src_abs")"; \
		compile_inc_dirs+=("$$src_dir"); \
		if grep -Eq '^[[:space:]]*#pragma[[:space:]]+npu[[:space:]]+matmul([[:space:]]|$$)' "$$src_abs"; then \
			key="$$(printf '%s' "$$src_abs" | sed 's#[^A-Za-z0-9._-]#_#g')"; \
			out_dir="$(GEN_DIR)/$$key"; \
			stem="$$(basename "$$src_abs")"; \
			stem="$${stem%.*}"; \
			mkdir -p "$$out_dir"; \
			echo "[gen] rewrite $$src_abs -> $$out_dir"; \
			"$(CARGO)" run --quiet -- rewrite "$$src_abs" --out-dir "$$out_dir"; \
			rewritten="$$out_dir/$$stem.rewritten.c"; \
			generated="$$out_dir/$$stem.rknpu.c"; \
			compile_srcs+=("$$rewritten" "$$generated"); \
			compile_inc_dirs+=("$$out_dir"); \
			echo "[gen] rewritten: $$rewritten"; \
			echo "[gen] generated: $$generated"; \
		else \
			echo "[gen] passthrough: $$src_abs"; \
			compile_srcs+=("$$src_abs"); \
		fi; \
	done; \
	$(MAKE) build \
		TARGET="$(TARGET)" \
		APP_SRCS="$${compile_srcs[*]}" \
		APP_INC_DIRS="$${compile_inc_dirs[*]}"; \
	echo "[gen] executable: $(TARGET)"

build: require-app-srcs
	@mkdir -p "$$(dirname "$(TARGET)")"
	$(CC) $(CPPFLAGS) $(CFLAGS) -o "$(TARGET)" $(APP_SRCS) $(SUPPORT_SRCS) $(LDFLAGS) $(LDLIBS)

require-app-srcs:
	@test -n "$(strip $(APP_SRCS))" || { \
		echo "APP_SRCS is empty."; \
		echo "Use 'make gen SOURCES=\"file1.c file2.c\" TARGET=demo'."; \
		exit 1; \
	}

print-vars:
	@echo "ROOT_DIR=$(ROOT_DIR)"
	@echo "SUPPORT_DIR=$(SUPPORT_DIR)"
	@echo "BUILD_DIR=$(BUILD_DIR)"
	@echo "GEN_DIR=$(GEN_DIR)"
	@echo "CARGO=$(CARGO)"
	@echo "CC=$(CC)"
	@echo "TARGET=$(TARGET)"
	@echo "SOURCES=$(SOURCES)"
	@echo "APP_SRCS=$(APP_SRCS)"
	@echo "APP_INC_DIRS=$(APP_INC_DIRS)"
	@echo "SUPPORT_SRCS=$(SUPPORT_SRCS)"
	@echo "SUPPORT_INC_DIRS=$(SUPPORT_INC_DIRS)"

help:
	@echo "Usage:"
	@echo "  make gen TARGET=demo SOURCES='main.c kernels.c'"
	@echo
	@echo "Behavior:"
	@echo "  1. For each source file in SOURCES:"
	@echo "     - if it contains '#pragma npu matmul', run 'cargo run -- rewrite'"
	@echo "     - otherwise compile the source file as-is"
	@echo "  2. Compile the final rewritten/generated sources into TARGET"
	@echo
	@echo "Outputs:"
	@echo "  rewritten/generated sidecars are stored under $(GEN_DIR)"
	@echo "  executable is written to TARGET"
	@echo
	@echo "Variables:"
	@echo "  TARGET=<path>                 default: $(TARGET)"
	@echo "  SOURCES='a.c b.c'             user-authored input source files"
	@echo "  CC=<compiler>                 default: $(CC)"
	@echo "  CROSS_COMPILE=<prefix>        default: $(CROSS_COMPILE)"
	@echo "  EXTRA_CPPFLAGS='<flags>'      appended to CPPFLAGS"

clean:
	rm -rf "$(BUILD_DIR)"
	rm -f "$(TARGET)"
