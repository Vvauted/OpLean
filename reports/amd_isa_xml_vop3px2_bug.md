# Upstream Bug Report: AMD Official `amdgpu_isa_cdna4.xml` & `GPUOpen-Tools/isa_spec_manager` Crash on All CDNA4 FP8/FP6/FP4 MFMA Instructions (`ENC_VOP3PX2` & `ENC_VOP3P`)

- **Target Upstream Repository**: [`GPUOpen-Tools/isa_spec_manager`](https://github.com/GPUOpen-Tools/isa_spec_manager) (and AMD GPUOpen Machine-Readable ISA Spec `amdgpu_isa_cdna4.xml`, Schema `1.1.1`, Release `2026-02-20`)
- **Severity**: High — **100% deterministic `SIGABRT` crash** when decoding **any** CDNA4 (`gfx950` / MI350X) FP8/FP6/FP4 matrix-multiply instruction, affecting **both** 128-bit scaled MFMAs (`V_MFMA_SCALE_F32_16X16X128_F8F6F4`, `V_MFMA_SCALE_F32_32X32X64_F8F6F4`) **and** 64-bit non-scaled MFMAs (`V_MFMA_F32_16X16X128_F8F6F4`, `V_MFMA_F32_32X32X64_F8F6F4`).

---

## 1. Live Reproduction with Official `amdisa-cli`

Build `amdisa-cli` from `GPUOpen-Tools/isa_spec_manager` (`main`) against official `amdgpu_isa_cdna4.xml`:

### Case A — Decoding 128-bit Scaled MFMA (`V_MFMA_SCALE_F32_16X16X128_F8F6F4`) Crashes (`SIGABRT`)
Real `gfx950` hardware / LLVM MC machine code for 128-bit `v_mfma_scale_f32_16x16x128_f8f6f4` consists of:
- `dwords[0..1]` (`bits [63:0]`): `X2ENCODING` prefix **`0xD3AC0000`** (`V_MFMA_LD_SCALE_B32` scale modifier word)
- `dwords[2..3]` (`bits [127:64]`): `ENCODING = 0x1A7, OP = 45 (0x2D)` -> **`0xD3AD0000`** (or `OP = 46 (0x2E)` -> **`0xD3AE0000`** for `32x32x64`)

```bash
./amdisa-cli -x amdgpu_isa_cdna4.xml -d D3AC0000_00000101_D3AD0000_04010200
```
**Actual Output (`SIGABRT`)**:
```text
Info: Parsing XML file...
Info: XML parsing completed successfully.
Info: Decoding...
amdisa-cli: source/isa_decoder/v1_1_1/isa_decoder_v1_1_1.cpp:2132:
  virtual bool amdisa::v1_1_1::IsaDecoder::DecodeInstructionStream(...):
  Assertion `are_pointers_retrieved' failed.
Aborted
```

### Case B — Decoding 64-bit Non-Scaled MFMA (`V_MFMA_F32_16X16X128_F8F6F4`) ALSO Crashes (`SIGABRT`)!
Even a normal **64-bit** non-scaled `v_mfma_f32_16x16x128_f8f6f4` (`ENC_VOP3P`, `0xD3AD0000`) or `v_mfma_f32_32x32x64_f8f6f4` (`0xD3AE0000`) crashes `amdisa-cli`:

```bash
./amdisa-cli -x amdgpu_isa_cdna4.xml -d D3AD0000_04010200
```
**Actual Output (`SIGABRT`)**:
```text
Info: Parsing XML file...
Info: XML parsing completed successfully.
Info: Decoding...
amdisa-cli: source/isa_decoder/v1_1_1/isa_decoder_v1_1_1.cpp:1324:
  amdisa::{anonymous}::InstructionPtrs amdisa::{anonymous}::GetInstructionPtrs(...):
  Assertion `matched_encodings == 1' failed.
Aborted
```

---

## 2. Exact Root Cause (Three Interacting Defects)

### Defect 1 — Wrong `<EncodingIdentifierMask>` & `<EncodingIdentifiers>` in `amdgpu_isa_cdna4.xml` (`lines 1378–1575`)
In `amdgpu_isa_cdna4.xml`, `ENC_VOP3PX2` (`<BitCount>128</BitCount>`) defines its `<BitMap>` fields at:
- `X2ENCODING`: `BitOffset = 16, BitCount = 16` (`dword 0[31:16]`, hardware value `0xD3AC`)
- `OP`: `BitOffset = 80, BitCount = 7` (`dword 2[22:16]`, values `45 = 0x2D` and `46 = 0x2E`)
- `ENCODING`: `BitOffset = 87, BitCount = 9` (`dword 2[31:23]`, value `0b110100111 = 0x1A7`)

However, `<EncodingIdentifierMask>` and `<EncodingIdentifiers>` (`lines 1381–1385`) place `dword 2`'s `0xD3AD0000` and `0xD3AE0000` at **`bits [31:16]` (`dword 0`)** instead of `bits [95:80]` (`dword 2`), and **completely omit `0xD3AC0000` (`X2ENCODING`)** at `bits [31:16]`:
```xml
<EncodingName>ENC_VOP3PX2</EncodingName>
<BitCount>128</BitCount>
<EncodingIdentifierMask Radix="2">0000...000011111111111111110000000000000000</EncodingIdentifierMask>
<EncodingIdentifiers>
    <!-- 0xD3AD0000 & 0xD3AE0000 placed at bits [31:16] instead of bits [95:80], missing 0xD3AC0000! -->
    <EncodingIdentifier Radix="2">0000...000011010011101011010000000000000000</EncodingIdentifier>
    <EncodingIdentifier Radix="2">0000...000011010011101011100000000000000000</EncodingIdentifier>
</EncodingIdentifiers>
```

### Defect 2 — 64-Bit Shift Undefined Behavior (`<< 80`, `<< 87`) in `isa_spec_manager` Collides `ENC_VOP3PX2` onto 64-Bit `ENC_VOP3P`!
In `GPUOpen-Tools/isa_spec_manager`:
1. `AmdIsaUtility::PositionValueToField` (`source/common/amdisa_utility.cpp:140`) and `ConstructMask` (`source/common/isa_xml_reader.cpp`) shift a **64-bit `uint64_t`** by `range.bit_offset`:
   ```cpp
   range_values.push_back(positioned_value << range.bit_offset); // UB when range.bit_offset == 80 or 87!
   ```
2. On x86-64 (`SHL r64, cl`), hardware masks the shift count modulo 64 (`80 & 63 = 16`, `87 & 63 = 23`), silently folding `ENC_VOP3PX2`'s `dword 2` `ENCODING`/`OP` fields down to `bits [31:16]` (`0xD3AD0000` and `0xD3AE0000`).
3. During `IsaDecoder::Initialize` (`source/isa_decoder/v1_1_1/isa_decoder_v1_1_1.cpp:1546–1622`), `identifier_to_instruction_encoding_vec_[0xD3AD0000]` and `[0xD3AE0000]` each receive **two** encodings (`ENC_VOP3P` and `ENC_VOP3PX2`).
4. When decoding **64-bit** `V_MFMA_F32_16X16X128_F8F6F4` (`0xD3AD0000`) or `V_MFMA_F32_32X32X64_F8F6F4` (`0xD3AE0000`), `GetInstructionPtrs` (`isa_decoder_v1_1_1.cpp:1289–1324`) sees `inst_enc_vec.size() == 2`, finds no disambiguating condition in `condition_handler`, gets `matched_encodings == 0`, and aborts on `assert(matched_encodings == 1)`!
5. Meanwhile, when decoding **128-bit** `V_MFMA_SCALE_F32_*`, `first_dword` is `0xD3AC....`, which is absent from `id_to_inst` / `id_to_inst_enc`, aborting on `assert(are_pointers_retrieved)` at `isa_decoder_v1_1_1.cpp:2132`!

### Defect 3 — `std::stoul` Overflow on 128-Bit `<EncodingIdentifier>` & Missing `<cstdint>` on GCC 13+
- `source/common/isa_xml_reader.cpp:800` parses `<EncodingIdentifier>` via `std::stoul(..., 0, 2)`:
  - On Windows MSVC (`LLP64`), `unsigned long` is **32 bits** (`ULONG_MAX = 0xFFFFFFFF`), failing on any 64-bit identifier with bits `[63:32]` set;
  - Even on 64-bit Linux, `uint64_t` cannot hold bits `[127:64]` of a 128-bit `ENC_VOP3PX2` `<EncodingIdentifier>`.
- `source/common/logger.h:16` uses `uint32_t` without `#include <cstdint>`, failing to build under GCC 13+ (`Ubuntu 24.04`).

---

## 3. Suggested Fix (Both XML Spec & `isa_spec_manager`)

1. **In `amdgpu_isa_cdna4.xml` (`ENC_VOP3PX2`)**:
   - Set `<EncodingIdentifierMask>` to cover both `X2ENCODING` (`bits [31:16]`) and `ENCODING` + `OP` (`bits [95:80]`): `0x00000000_FFFF0000_00000000_FFFF0000`.
   - Set `<EncodingIdentifiers>` to `0x00000000_D3AD0000_00000000_D3AC0000` (`OP = 45`) and `0x00000000_D3AE0000_00000000_D3AC0000` (`OP = 46`).
2. **In `GPUOpen-Tools/isa_spec_manager`**:
   - Represent encoding masks/identifiers across multi-dword instructions as `std::array<uint64_t, 2>` (or per-dword `(dword_idx, mask32, id32)` pairs) instead of shifting `uint64_t` by `range.bit_offset >= 64` in `ConstructMask`, `PositionValueToField`, and `GetInstructionPtrs`.
   - When `first_dword & 0xFFFF0000 == 0xD3AC0000` (`ENC_VOP3PX2`), read all 4 dwords (`128` bits) *before* calling `GetInstructionPtrs`, and match `OP` (`bits [86:80]`) + `ENCODING` (`bits [95:87]`) from `working_dwords[2]`.
   - Add `#include <cstdint>` to `source/common/logger.h`.
