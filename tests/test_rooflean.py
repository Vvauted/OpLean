"""End-to-end unit and live Lean 4 verification tests for RoofLean."""

from __future__ import annotations

import json
from pathlib import Path
import py_compile
import sys
import tempfile
import unittest

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from frontend.amdgpu_co_decoder import DEFAULT_ISA_TABLE, decode_amdgpu_co  # noqa: E402
from frontend.ptx_parser import parse_ptx_file  # noqa: E402
from frontend.ptx_to_simt import parse_ptx_to_simt  # noqa: E402
from frontend.rooflean_cli import (  # noqa: E402
    audit_amdgpu,
    certify_kernel,
    lower_ptx,
    main as cli_main,
    verify_amdgpu,
    verify_amdgpu_opt,
    verify_opt,
    verify_ptx,
)
from scripts.ncu_reconcile import parse_ncu_csv, reconcile  # noqa: E402


FIXTURES = REPO_ROOT / "tests" / "fixtures"
CORPUS_AITER = REPO_ROOT / "tests" / "corpus" / "aiter_gfx942"


class TestPtxParser(unittest.TestCase):
    def test_hopper_gemm_ok_parses_cleanly(self) -> None:
        ir = parse_ptx_file(FIXTURES / "hopper_gemm_ok.ptx")
        self.assertEqual(ir.kernel_name, "hopper_gemm_ok")
        self.assertEqual(ir.target_sm, "sm_90a")
        self.assertEqual(ir.stages, 3)
        self.assertEqual(ir.expect_tx_bytes, 8192)
        self.assertEqual(ir.tma_bytes, 8192)
        self.assertTrue(ir.uses_xor_swizzle)
        self.assertFalse(ir.has_failures())

    def test_hopper_mbarrier_bug_detects_exact_violations(self) -> None:
        ir = parse_ptx_file(FIXTURES / "hopper_mbarrier_bug.ptx")
        self.assertEqual(ir.kernel_name, "hopper_mbarrier_bug")
        self.assertTrue(ir.has_failures())
        codes = {iss.code: iss for iss in ir.detected_issues}
        self.assertIn("MBARRIER_STALE_PARITY", codes)
        self.assertIn("MBARRIER_EXPECT_TX_MISMATCH", codes)
        self.assertGreater(codes["MBARRIER_STALE_PARITY"].line, 0)
        self.assertGreater(codes["MBARRIER_EXPECT_TX_MISMATCH"].line, 0)

    def test_transpose_swizzle_parses_cleanly(self) -> None:
        ir = parse_ptx_file(FIXTURES / "transpose_swizzle.ptx")
        self.assertEqual(ir.kernel_name, "transpose_swizzle")
        self.assertEqual(ir.shared_bytes, 4096)
        self.assertTrue(ir.uses_xor_swizzle)
        self.assertFalse(ir.has_failures())


class TestLiveLeanCertificates(unittest.TestCase):
    def test_verify_ptx_live_lean(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            ok_gemm = verify_ptx(FIXTURES / "hopper_gemm_ok.ptx", out_dir, run_lean=True, repo_root=REPO_ROOT)
            self.assertEqual(ok_gemm["verdict"], "PROVED", ok_gemm["lean_output"])
            self.assertTrue(ok_gemm["lean_checked"])

            ok_trans = verify_ptx(FIXTURES / "transpose_swizzle.ptx", out_dir, run_lean=True, repo_root=REPO_ROOT)
            self.assertEqual(ok_trans["verdict"], "PROVED", ok_trans["lean_output"])
            self.assertTrue(ok_trans["lean_checked"])

            bug = verify_ptx(FIXTURES / "hopper_mbarrier_bug.ptx", out_dir, run_lean=True, repo_root=REPO_ROOT)
            self.assertEqual(bug["verdict"], "FAIL")
            self.assertIsNone(bug["cert_path"])

            rc_fail = cli_main(["verify-ptx", str(FIXTURES / "hopper_mbarrier_bug.ptx"), "--json"])
            self.assertEqual(rc_fail, 1)

    def test_certify_kernel_specs_live_lean(self) -> None:
        specs = [
            {"kernel": "transpose", "M": 1024, "N": 1024, "elem_bytes": 4},
            {"kernel": "tiled_gemm", "M": 512, "N": 512, "K": 512, "B": 32, "elem_bytes": 2},
            {"kernel": "flash_attention", "N": 1024, "d": 128, "Br": 128, "Bc": 64, "elem_bytes": 2},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            for idx, spec in enumerate(specs):
                spec_path = tmp_dir / f"spec_{idx}.json"
                spec_path.write_text(json.dumps(spec), encoding="utf-8")
                res = certify_kernel(spec_path, tmp_dir / "certs", run_lean=True, repo_root=REPO_ROOT)
                self.assertEqual(res["verdict"], "PROVED", res["lean_output"])
                self.assertTrue(res["lean_checked"])
                self.assertEqual(res["summary"]["certified_bank_conflicts"], 0)

    def test_lower_ptx_and_verify_opt_live_lean(self) -> None:
        prog_fast = parse_ptx_to_simt(FIXTURES / "div96_fast.ptx")
        self.assertEqual([ins.op for ins in prog_fast.instrs], ["mov32", "mulHi32Imm", "shr32Imm"])

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            low_res = lower_ptx(FIXTURES / "div96_fast.ptx", tmp_dir, run_lean=True, repo_root=REPO_ROOT)
            self.assertEqual(low_res["verdict"], "PROVED", low_res["lean_output"])
            self.assertTrue(low_res["lean_checked"])
            self.assertEqual(low_res["instr_count"], 3)

            opt_div = verify_opt(
                FIXTURES / "div96_naive.ptx",
                FIXTURES / "div96_fast.ptx",
                tmp_dir,
                run_lean=True,
                repo_root=REPO_ROOT,
            )
            self.assertEqual(opt_div["verdict"], "PROVED", opt_div["lean_output"])
            self.assertEqual(opt_div["opt_kind"], "fast_div32")
            self.assertTrue(opt_div["lean_checked"])

            rc_bad = cli_main(
                [
                    "verify-opt",
                    str(FIXTURES / "div96_naive.ptx"),
                    str(FIXTURES / "div96_wrong_magic.ptx"),
                    "--out",
                    str(tmp_dir),
                    "--json",
                ]
            )
            self.assertEqual(rc_bad, 1)

            opt_bad = verify_opt(
                FIXTURES / "div96_naive.ptx",
                FIXTURES / "div96_wrong_magic.ptx",
                tmp_dir,
                run_lean=True,
                repo_root=REPO_ROOT,
            )
            self.assertEqual(opt_bad["verdict"], "FAIL")
            self.assertIn("Granlund-Montgomery", opt_bad["reason"])

            opt_ldg = verify_opt(
                FIXTURES / "ldg_scalar4.ptx",
                FIXTURES / "ldg_vec128.ptx",
                tmp_dir,
                run_lean=True,
                repo_root=REPO_ROOT,
            )
            self.assertEqual(opt_ldg["verdict"], "PROVED", opt_ldg["lean_output"])
            self.assertEqual(opt_ldg["opt_kind"], "ldg128_vectorize")
            self.assertTrue(opt_ldg["lean_checked"])

    def test_amdgpu_verify_and_diff_opt_live_lean(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            ok_gemm = verify_amdgpu(FIXTURES / "mi300x_gemm_ok.s", tmp_dir, run_lean=True, repo_root=REPO_ROOT)
            self.assertEqual(ok_gemm["verdict"], "PROVED", ok_gemm["lean_output"])
            self.assertTrue(ok_gemm["lean_checked"])
            self.assertEqual(ok_gemm["waves_per_simd"], 5)
            self.assertEqual(ok_gemm["scratch_bytes"], 0)

            bad_wait = verify_amdgpu(FIXTURES / "mi300x_waitcnt_bug.s", tmp_dir, run_lean=True, repo_root=REPO_ROOT)
            self.assertEqual(bad_wait["verdict"], "FAIL")
            codes_w = {iss["code"] for iss in bad_wait["issues"]}
            self.assertIn("AMDGPU_WAITCNT_HAZARD", codes_w)

            rc_wait = cli_main(["verify-amdgpu", str(FIXTURES / "mi300x_waitcnt_bug.s"), "--out", str(tmp_dir), "--json"])
            self.assertEqual(rc_wait, 1)

            bad_spill = verify_amdgpu(FIXTURES / "mi300x_spill_bug.s", tmp_dir, run_lean=True, repo_root=REPO_ROOT)
            self.assertEqual(bad_spill["verdict"], "FAIL")
            codes_s = {iss["code"] for iss in bad_spill["issues"]}
            self.assertIn("AMDGPU_REGISTER_SPILL", codes_s)

            rc_spill = cli_main(["verify-amdgpu", str(FIXTURES / "mi300x_spill_bug.s"), "--out", str(tmp_dir), "--json"])
            self.assertEqual(rc_spill, 1)

            opt_dx4 = verify_amdgpu_opt(
                FIXTURES / "mi300x_load_scalar4.s",
                FIXTURES / "mi300x_load_vec128.s",
                tmp_dir,
                run_lean=True,
                repo_root=REPO_ROOT,
            )
            self.assertEqual(opt_dx4["verdict"], "PROVED", opt_dx4["lean_output"])
            self.assertEqual(opt_dx4["opt_kind"], "cdna3_global_load_dwordx4")

            opt_div = verify_amdgpu_opt(
                FIXTURES / "mi300x_div96_fast.s",
                FIXTURES / "mi300x_div96_fast.s",
                tmp_dir,
                divisor=96,
                run_lean=True,
                repo_root=REPO_ROOT,
            )
            self.assertEqual(opt_div["verdict"], "PROVED", opt_div["lean_output"])
            self.assertEqual(opt_div["opt_kind"], "cdna3_fast_div32")

            rc_bad_div = cli_main(
                [
                    "verify-amdgpu-opt",
                    str(FIXTURES / "mi300x_div96_bad.s"),
                    str(FIXTURES / "mi300x_div96_bad.s"),
                    "--divisor",
                    "96",
                    "--out",
                    str(tmp_dir),
                    "--json",
                ]
            )
            self.assertEqual(rc_bad_div, 1)


class TestAmdgpuV04Whitebox(unittest.TestCase):
    def test_official_cdna3_isa_table_provenance(self) -> None:
        table = json.loads(DEFAULT_ISA_TABLE.read_text(encoding="utf-8"))
        prov = table["provenance"]
        self.assertEqual(prov["architecture_name"], "AMD CDNA 3")
        self.assertEqual(prov["instruction_count"], 1150)
        self.assertEqual(prov["encoding_count"], 32)
        self.assertIn("global_load_dwordx4", table["instructions"])
        self.assertEqual(table["instructions"]["ds_permute_b32"]["reads_lds"], False)
        self.assertEqual(table["instructions"]["ds_permute_b32"]["writes_lds"], False)

    def test_decode_all_five_aiter_co_kernels(self) -> None:
        co_files = sorted(CORPUS_AITER.glob("*.co"))
        self.assertEqual(len(co_files), 5)
        for co_path in co_files:
            kernels = decode_amdgpu_co(co_path)
            self.assertGreaterEqual(len(kernels), 1)
            k = kernels[0]
            self.assertEqual(k.decode_rate, 1.0, co_path.name)
            self.assertEqual(k.undecoded_pcs, [], co_path.name)
            self.assertEqual(k.scratch_bytes, 0, co_path.name)

    def test_aiter_real_co_cfg_live_lean(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            for name, expected_instrs in (
                ("bf16gemm_fp32bf16_tn_32x64_bshuffle_splitk.co", 1159),
                ("flatmm_uk_gfx9_f16f8_128x256x128_1x4x1_16x16x32.co", 1375),
            ):
                res = audit_amdgpu(
                    CORPUS_AITER / name,
                    tmp_dir,
                    run_lean=True,
                    check_relax=False,
                    repo_root=REPO_ROOT,
                )
                self.assertEqual(res["verdict"], "PROVED", res["lean_output"])
                self.assertEqual(res["proof_target"], "CfgRegSafe")
                self.assertEqual(res["instr_count"], expected_instrs)
                self.assertGreaterEqual(len(res["loop_headers"]), 1)
                self.assertTrue(res["lean_checked"])

    def test_cyclic_and_lds_fixtures_live_lean(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)

            ok_loop = audit_amdgpu(
                FIXTURES / "mi300x_cfg_gemm_loop_ok.s",
                tmp_dir,
                run_lean=True,
                check_relax=True,
                repo_root=REPO_ROOT,
            )
            self.assertEqual(ok_loop["verdict"], "PROVED", ok_loop["lean_output"])
            self.assertEqual(ok_loop["proof_target"], "CfgSafe")
            self.assertGreaterEqual(len(ok_loop["loop_headers"]), 1)

            bug_loop = audit_amdgpu(
                FIXTURES / "mi300x_cfg_loop_waitcnt_bug.s",
                tmp_dir,
                run_lean=True,
                check_relax=False,
                repo_root=REPO_ROOT,
            )
            self.assertEqual(bug_loop["verdict"], "FAIL")
            self.assertIn("AMDGPU_WAITCNT_HAZARD", {iss["code"] for iss in bug_loop["issues"]})

            rc_bug = cli_main(["audit-amdgpu", str(FIXTURES / "mi300x_cfg_loop_waitcnt_bug.s"), "--out", str(tmp_dir), "--no-lean", "--json"])
            self.assertEqual(rc_bug, 1)

            opt_loop = audit_amdgpu(
                FIXTURES / "mi300x_cfg_redundant_waitcnt.s",
                tmp_dir,
                run_lean=True,
                check_relax=True,
                repo_root=REPO_ROOT,
            )
            self.assertEqual(opt_loop["verdict"], "PROVED", opt_loop["lean_output"])
            self.assertTrue(opt_loop["relaxed_lean_proved"])
            kinds = {wf["kind"] for wf in opt_loop["waitcnt_findings"]}
            self.assertIn("DEAD_WAITCNT", kinds)
            self.assertIn("RELAXABLE_WAITCNT", kinds)

            lds_bug = audit_amdgpu(
                FIXTURES / "mi300x_lds_conflict_bug.s",
                tmp_dir,
                run_lean=True,
                check_relax=False,
                repo_root=REPO_ROOT,
            )
            self.assertEqual(lds_bug["verdict"], "FAIL")
            self.assertEqual(lds_bug["lds_audit"]["conflicts"][0]["conflict_ways"], 8)


class TestNcuReconciliation(unittest.TestCase):
    def test_reconcile_pass_and_regression(self) -> None:
        spec = {"kernel": "transpose", "M": 4096, "N": 4096, "elem_bytes": 4}
        # Exact theoretical traffic = 2 * 4096 * 4096 * 4 = 134,217,728 bytes
        pass_csv = "\n".join(
            [
                "==PROF== Profiling transpose_smem_swizzle_kernel",
                '"ID","Kernel Name","Metric Name","Metric Unit","Metric Value"',
                '"0","transpose_smem_swizzle_kernel","dram__bytes_read.sum","byte","67,108,864"',
                '"0","transpose_smem_swizzle_kernel","dram__bytes_write.sum","byte","67,108,864"',
                '"0","transpose_smem_swizzle_kernel","l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum","","0"',
                '"0","transpose_smem_swizzle_kernel","l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_st.sum","","0"',
            ]
        )
        rep_pass = reconcile(spec, parse_ncu_csv(pass_csv))
        self.assertEqual(rep_pass["verdict"], "PASS")

        fail_csv = pass_csv.replace(
            '"l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum","","0"',
            '"l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum","","1,015,808"',
        )
        rep_fail = reconcile(spec, parse_ncu_csv(fail_csv))
        self.assertEqual(rep_fail["verdict"], "FAIL")


class TestPythonSyntax(unittest.TestCase):
    def test_all_python_modules_compile(self) -> None:
        py_files = [
            *sorted((REPO_ROOT / "frontend").glob("*.py")),
            *sorted((REPO_ROOT / "kernels").glob("*.py")),
            *sorted((REPO_ROOT / "scripts").glob("*.py")),
            *sorted((REPO_ROOT / "tests").glob("*.py")),
        ]
        self.assertGreaterEqual(len(py_files), 8)
        for p in py_files:
            py_compile.compile(str(p), doraise=True)


if __name__ == "__main__":
    unittest.main()
