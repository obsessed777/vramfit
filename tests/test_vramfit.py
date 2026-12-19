from __future__ import annotations

import unittest
from pathlib import Path

from vramfit import estimate, load_model_spec, recommend, resolve_gpu
from vramfit.gpus import find_matching_gpus, parse_nvidia_smi_output
from vramfit.memory import calc_kv_cache_gb, calc_lora_trainable_params

FIXTURES = Path(__file__).parent / "fixtures"


class TestModelSpecAndMemory(unittest.TestCase):
    def test_llama_3_1_8b_param_count_exact(self) -> None:
        spec = load_model_spec(str(FIXTURES / "llama_3_1_8b.json"))
        # Official Llama-3.1-8B parameter count is 8,030,261,248 (~8.03B)
        self.assertAlmostEqual(spec.total_params_b, 8.03, places=2)
        self.assertEqual(spec.attention_type, "GQA 8/32")
        self.assertFalse(spec.is_moe)

    def test_qwen_2_5_7b_param_count(self) -> None:
        spec = load_model_spec(str(FIXTURES / "qwen_2_5_7b.json"))
        # Official Qwen2.5-7B is ~7.62B params
        self.assertAlmostEqual(spec.total_params_b, 7.62, delta=0.05)
        self.assertEqual(spec.attention_type, "GQA 4/28")

    def test_mixtral_8x7b_moe_active_vs_total(self) -> None:
        spec = load_model_spec(str(FIXTURES / "mixtral_8x7b.json"))
        self.assertTrue(spec.is_moe)
        # Mixtral 8x7B: ~46.7B total, ~12.9B active
        self.assertAlmostEqual(spec.total_params_b, 46.7, delta=0.3)
        self.assertAlmostEqual(spec.active_params_b, 12.9, delta=0.3)

    def test_kv_cache_math_llama_8b(self) -> None:
        spec = load_model_spec(str(FIXTURES / "llama_3_1_8b.json"))
        # 2 * 32 layers * 8 kv_heads * 128 head_dim * 8192 ctx * 2 bytes = 1.0 GiB exact
        kv_gb = calc_kv_cache_gb(spec, ctx=8192, batch_size=1, kv_quant="fp16")
        self.assertAlmostEqual(kv_gb, 1.0, places=4)

    def test_inference_qlora_lora_full_ordering(self) -> None:
        llama_path = str(FIXTURES / "llama_3_1_8b.json")
        inf_4b = estimate(llama_path, mode="inference", quant="q4_k_m", ctx=8192, gpu="rtx4090")
        qlora = estimate(llama_path, mode="qlora", ctx=8192, gpu="rtx4090", tokens=10_000_000)
        lora = estimate(llama_path, mode="lora", ctx=8192, gpu="rtx4090")
        full = estimate(llama_path, mode="full", ctx=8192, gpu="rtx4090")

        self.assertLess(inf_4b.total_gb, qlora.total_gb)
        self.assertLess(qlora.total_gb, lora.total_gb)
        self.assertLess(lora.total_gb, full.total_gb)

        # Llama-8B QLoRA fits comfortably on RTX 4090 (24 GB), full fine-tune does not
        self.assertTrue(qlora.fits_gpu)
        self.assertFalse(full.fits_gpu)
        self.assertIsNotNone(qlora.fit_limits)
        self.assertGreaterEqual(qlora.fit_limits.max_batch_size, 1)
        self.assertGreaterEqual(qlora.fit_limits.max_ctx, 8192)

    def test_lora_trainable_params_reasonable(self) -> None:
        spec = load_model_spec(str(FIXTURES / "llama_3_1_8b.json"))
        trainable = calc_lora_trainable_params(spec, lora_rank=16)
        # ~42M trainable params for r=16 across Q,K,V,O + SwiGLU MLP on Llama-8B
        self.assertGreater(trainable, 35_000_000)
        self.assertLess(trainable, 50_000_000)


class TestGpuResolverAndRecommender(unittest.TestCase):
    def test_gpu_aliases_and_custom_vram(self) -> None:
        self.assertEqual(resolve_gpu("RTX 4090").key, "rtx4090")
        self.assertEqual(resolve_gpu("nvidia geforce rtx 4090").key, "rtx4090")
        self.assertEqual(resolve_gpu("4060ti").vram_gb, 8.0)
        self.assertEqual(resolve_gpu("4060ti 8gb").key, "rtx4060ti8")
        self.assertEqual(resolve_gpu("rtx 4060 ti 8 gb").key, "rtx4060ti8")
        self.assertEqual(resolve_gpu("rtx 4060 ti 16gb").key, "rtx4060ti16")
        self.assertEqual(resolve_gpu("4060ti16").vram_gb, 16.0)
        self.assertEqual(resolve_gpu("3060").vram_gb, 12.0)
        self.assertEqual(resolve_gpu("mac36").usable_vram_gb, 27.0)
        self.assertEqual(resolve_gpu("m3 max 36gb").key, "m3_max_36")
        self.assertEqual([g.key for g in find_matching_gpus("4060ti")], ["rtx4060ti8", "rtx4060ti16"])
        self.assertEqual([g.key for g in find_matching_gpus("a100")], ["a100_40", "a100_80"])
        custom = resolve_gpu("48gb")
        self.assertEqual(custom.vram_gb, 48.0)

    def test_recommend_rtx3060_general(self) -> None:
        picks = recommend("rtx3060")
        self.assertGreaterEqual(len(picks), 2)
        self.assertEqual(picks[0].tier, "Balanced (Sweet Spot)")
        for rec in picks:
            self.assertLessEqual(rec.vram_gb, 12.0)
            self.assertGreaterEqual(rec.est_tok_s, 15.0)
            self.assertGreaterEqual(rec.recommended_ctx, 8192)

    def test_recommend_rtx4090_qwen_family(self) -> None:
        picks = recommend("rtx4090", family="qwen")
        self.assertGreaterEqual(len(picks), 2)
        for rec in picks:
            self.assertEqual(rec.model.family, "qwen")
            self.assertLessEqual(rec.vram_gb, 24.0)

    def test_recommend_coding_task(self) -> None:
        picks = recommend("rtx4090", task="coding")
        self.assertGreaterEqual(len(picks), 1)
        for rec in picks:
            self.assertIn("coding", rec.model.tasks)

    def test_recommend_a100_picks_large_model(self) -> None:
        picks = recommend("a100")
        self.assertGreaterEqual(len(picks), 1)
        # On 80GB A100, sweet spot / max quality should comfortably pick 32B-72B models
        max_params = max(p.model.spec.total_params_b for p in picks)
        self.assertGreaterEqual(max_params, 30.0)

    def test_nvidia_smi_parser(self) -> None:
        gpu_8 = parse_nvidia_smi_output("NVIDIA GeForce RTX 4060 Ti, 8188\n")
        self.assertIsNotNone(gpu_8)
        self.assertEqual(gpu_8.key, "rtx4060ti8")

        gpu_16 = parse_nvidia_smi_output("NVIDIA GeForce RTX 4060 Ti, 16380\n")
        self.assertIsNotNone(gpu_16)
        self.assertEqual(gpu_16.key, "rtx4060ti16")

        exotic = parse_nvidia_smi_output("NVIDIA RTX A5000, 24564\n")
        self.assertIsNotNone(exotic)
        self.assertEqual(exotic.vram_gb, 24.0)

    def test_qwen3_and_gemma3_in_picks(self) -> None:
        picks_8gb = recommend("rtx4060ti8")
        ids_8gb = [p.model.spec.model_id for p in picks_8gb]
        self.assertTrue(any("Qwen3-8B" in m for m in ids_8gb))

        picks_24gb = recommend("rtx4090", family="qwen")
        ids_24gb = [p.model.spec.model_id for p in picks_24gb]
        self.assertTrue(any("Qwen3" in m for m in ids_24gb))

    def test_first_time_user_aliases_and_shorthands(self) -> None:
        # Short catalog names work offline without org prefix
        r = estimate("qwen3:8b", quant="4bit", mode="inf", ctx=8192, gpu="4060ti 8gb")
        self.assertEqual(r.quant, "q4_k_m")
        self.assertEqual(r.mode, "inference")
        self.assertTrue(r.fits_gpu)

        # Training alias + 8bit quant alias
        r_train = estimate("qwen3-8b", mode="train", quant="16bit", ctx=2048, gpu="a100 80gb")
        self.assertEqual(r_train.mode, "full")
        self.assertEqual(r_train.quant, "fp16")

        # Family 'qwen3' and task alias 'code'
        picks_q3 = recommend("4060ti 8gb", family="qwen3")
        self.assertTrue(all("Qwen 3" in p.model.display_name for p in picks_q3))

        picks_code = recommend("rtx4090", task="code")
        self.assertGreaterEqual(len(picks_code), 1)
        self.assertTrue(all("coding" in p.model.tasks for p in picks_code))


if __name__ == "__main__":
    unittest.main()
