# Standalone Makefile for the C++ HalfKP preprocessor.
# Works when only the tools/ directory is uploaded to a training VM.

CXX ?= g++
MODE ?= release

MAKEFILE_DIR := $(dir $(abspath $(lastword $(MAKEFILE_LIST))))
SRC := $(MAKEFILE_DIR)main.cpp
BUILD_DIR ?= $(MAKEFILE_DIR)build
BIN_DIR ?= $(BUILD_DIR)/bin

ifeq ($(OS),Windows_NT)
  EXE_EXT := .exe
else
  EXE_EXT :=
endif

TARGET ?= $(BIN_DIR)/halfkp_preprocess$(EXE_EXT)

CXXFLAGS := -std=c++20 -Wall -Wextra -Wpedantic -MMD -MP -pthread
LDFLAGS :=
LDLIBS :=

ifeq ($(MODE),release)
  CXXFLAGS += -O3 -DNDEBUG
else ifeq ($(MODE),debug)
  CXXFLAGS += -O0 -g
else
  $(error Unsupported MODE '$(MODE)'. Use MODE=release or MODE=debug)
endif

.PHONY: all clean run help dirs

all: $(TARGET)

$(TARGET): $(SRC) | dirs
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $(SRC) $(LDFLAGS) $(LDLIBS) -o $@

dirs:
ifeq ($(OS),Windows_NT)
	@if not exist "$(subst /,\,$(BIN_DIR))" mkdir "$(subst /,\,$(BIN_DIR))"
else
	mkdir -p $(BIN_DIR)
endif

clean:
ifeq ($(OS),Windows_NT)
	@if exist "$(subst /,\,$(BUILD_DIR))" rmdir /S /Q "$(subst /,\,$(BUILD_DIR))"
else
	rm -rf $(BUILD_DIR)
endif

run: $(TARGET)
	$(TARGET) --help

help:
	@echo "Targets:"
	@echo "  make MODE=release   Build optimized halfkp_preprocess"
	@echo "  make MODE=debug     Build debug halfkp_preprocess"
	@echo "  make clean          Remove local build artifacts"
	@echo ""
	@echo "Output:"
	@echo "  $(TARGET)"
