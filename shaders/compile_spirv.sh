#!/usr/bin/env bash
# Regenerates & validates SPV_ENV_VULKAN_1_1 SPIR-V uint32 arrays for
# src/backends/native/vulkan.zig from the canonical GLSL 450 sources in shaders/.
#
# Requirements: Vulkan SDK (glslangValidator or glslc) + spirv-val + python3.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
OUT_DIR="${1:-${SCRIPT_DIR}/build}"
mkdir -p "${OUT_DIR}"

if command -v glslc >/dev/null 2>&1; then
  COMPILER="glslc"
elif command -v glslangValidator >/dev/null 2>&1; then
  COMPILER="glslangValidator"
elif command -v MoltenVKShaderConverter >/dev/null 2>&1; then
  COMPILER="MoltenVKShaderConverter"
else
  echo "error: neither glslc, glslangValidator, nor MoltenVKShaderConverter found in PATH" >&2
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
  if command -v spirv-opt >/dev/null 2>&1; then
    spirv-opt -O --strip-debug "${spv}" -o "${spv}"
  fi
  if command -v spirv-val >/dev/null 2>&1; then
    spirv-val --target-env vulkan1.1 "${spv}"
  fi
  python3 - "${spv}" "${sym}" <<'PY'
import struct, sys
data = open(sys.argv[1], "rb").read()
assert len(data) % 4 == 0
raw = list(struct.unpack(f"<{len(data)//4}I", data))
header = raw[:5]
insns = []
i = 5
while i < len(raw):
    wc = raw[i] >> 16
    op = raw[i] & 0xFFFF
    insns.append((op, raw[i : i + wc]))
    i += wc
drop_ops = {2, 3, 4, 5, 6, 8, 317}  # OpSource*, OpName, OpMemberName, OpLine, OpNoLine
kept = [(op, w) for op, w in insns if op not in drop_ops]
ref_ids = set()
for op, w in kept:
    if op != 7:  # OpString operands are (result_id, literal)
        ref_ids.update(w[1:])
out = list(header)
for op, w in kept:
    if op == 7 and w[1] not in ref_ids:
        continue
    out.extend(w)
hex_words = ", ".join(f"0x{w:08x}" for w in out)
print(f"const {sys.argv[2]} = [_]u32{{ {hex_words} }}; // {len(out)} words")
PY
done
