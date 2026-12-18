#!/usr/bin/env bash
# Regenerates & validates SPV_ENV_VULKAN_1_1 SPIR-V uint32 arrays for
# src/backends/native/vulkan.zig from the canonical GLSL 450 sources in shaders/.
#
# Requirements: Vulkan SDK (glslangValidator or glslc) + spirv-val + python3.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
OUT_DIR="${1:-${SCRIPT_DIR}/build}"
mkdir -p "${OUT_DIR}"

if command -v glslangValidator >/dev/null 2>&1; then
  COMPILER="glslangValidator"
elif command -v glslc >/dev/null 2>&1; then
  COMPILER="glslc"
elif command -v MoltenVKShaderConverter >/dev/null 2>&1; then
  COMPILER="MoltenVKShaderConverter"
else
  echo "error: neither glslangValidator, glslc, nor MoltenVKShaderConverter found in PATH" >&2
  exit 1
fi

SHADERS=(
  "vk_2d.vert:kSpv_2d_vert"
  "vk_2d.frag:kSpv_2d_frag"
  "vk_blur.vert:kSpv_blur_vert"
  "vk_blur.frag:kSpv_blur_frag"
  "vk_blend.vert:kSpv_blend_vert"
  "vk_blend.frag:kSpv_blend_frag"
  "vk_vid.vert:kSpv_vid_vert"
  "vk_vid.frag:kSpv_vid_frag"
  "vk_ycbcr.frag:kSpv_ycbcr_frag"
)

for entry in "${SHADERS[@]}"; do
  src="${entry%%:*}"
  sym="${entry##*:}"
  spv="${OUT_DIR}/${src}.spv"
  if [ "${COMPILER}" = "glslangValidator" ]; then
    glslangValidator -V --target-env vulkan1.1 -o "${spv}" "${SCRIPT_DIR}/${src}"
  elif [ "${COMPILER}" = "glslc" ]; then
    glslc --target-env=vulkan1.1 -O -o "${spv}" "${SCRIPT_DIR}/${src}"
  else
    stage="v"
    case "${src}" in
      *.frag) stage="f" ;;
    esac
    MoltenVKShaderConverter -gi "${SCRIPT_DIR}/${src}" -so "${spv}" -t "${stage}" >/dev/null
  fi
  if command -v spirv-val >/dev/null 2>&1; then
    spirv-val --target-env vulkan1.1 "${spv}"
  fi
  python3 - "${spv}" "${sym}" <<'PY'
import struct, sys
data = open(sys.argv[1], "rb").read()
assert len(data) % 4 == 0
words = struct.unpack(f"<{len(data)//4}I", data)
hex_words = ", ".join(f"0x{w:08x}" for w in words)
print(f"const {sys.argv[2]} = [_]u32{{ {hex_words} }}; // {len(words)} words")
PY
done
