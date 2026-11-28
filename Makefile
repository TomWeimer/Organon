# Organon Build & Packaging Makefile

BUILD_DIR ?= build
ZIP_NAME  ?= organon.zip
CMAKE_CXX ?= /opt/homebrew/opt/llvm/bin/clang++

.PHONY: all build test test-vulkan test-cuda zip clean help

all: build

help:
	@echo "Organon Targets:"
	@echo "  make build       - Configure and build Organon with Ninja"
	@echo "  make test        - Run all tests via CTest"
	@echo "  make test-vulkan - Run Vulkan test suite"
	@echo "  make test-cuda   - Run CUDA test suite (when CUDA is enabled)"
	@echo "  make zip         - Package repository into organon.zip (for Colab / distribution)"
	@echo "  make clean       - Remove build artifacts and temporary files"

build:
	@cmake -B $(BUILD_DIR) -G Ninja \
		-DCMAKE_CXX_COMPILER=$(CMAKE_CXX) \
		-DCMAKE_BUILD_TYPE=Release \
		-DORGANON_BUILD_TESTS=ON
	@cmake --build $(BUILD_DIR)

test: build
	@ctest --test-dir $(BUILD_DIR) --output-on-failure

test-vulkan: build
	@ctest --test-dir $(BUILD_DIR) -R test_vulkan_ --output-on-failure
	@./$(BUILD_DIR)/tests/test_vram_slab_bump
	@./$(BUILD_DIR)/tests/test_rebar_zero_copy
	@./$(BUILD_DIR)/tests/test_timeline_semaphore
	@./$(BUILD_DIR)/tests/test_paged_attention_virtual_memory
	@./$(BUILD_DIR)/tests/test_baked_graph_launch

test-cuda:
	@cmake -B $(BUILD_DIR) -G Ninja \
		-DCMAKE_CXX_COMPILER=clang++-18 \
		-DCUDAToolkit_ROOT=/usr/local/cuda \
		-DORGANON_BUILD_CUDA=ON \
		-DORGANON_BUILD_TESTS=ON \
		-DCMAKE_BUILD_TYPE=Release
	@cmake --build $(BUILD_DIR)
	@ctest --test-dir $(BUILD_DIR) -R test_cuda_ --output-on-failure

zip:
	@rm -f $(ZIP_NAME)
	@zip -r -q -o $(ZIP_NAME) \
		CMakeLists.txt \
		Makefile \
		README.md \
		Doxyfile \
		.clangd \
		colab_test_cuda.ipynb \
		include \
		src \
		tests \
		third_party \
		-x "*.DS_Store" -x "*/.DS_Store" -x "$(BUILD_DIR)/*" -x ".cache/*"
	@echo "[+] Successfully packaged $(ZIP_NAME)"

clean:
	@rm -rf $(BUILD_DIR) .cache
	@echo "[+] Cleaned build and cache artifacts."
