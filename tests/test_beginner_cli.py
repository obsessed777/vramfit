from __future__ import annotations

import asyncio
import json
import unittest

from typer.testing import CliRunner

from vramfit import estimate, resolve_gpu
from vramfit.cli import _preprocess_argv, app
from vramfit.hf_client import normalize_hf_model_id, parse_hf_config
from vramfit.tui import VramfitTUI

runner = CliRunner()


def _invoke_cli(*args: str):
    """Run Typer CLI with the same argv preprocessing that real users get."""
    return runner.invoke(app, _preprocess_argv(list(args)))


class TestBeginnerCliFlows(unittest.TestCase):
    def test_version_flag(self) -> None:
        res = _invoke_cli("--version")
        self.assertEqual(res.exit_code, 0)
        self.assertIn("vramfit 0.2.0", res.output)

    def test_shorthand_model_without_check_and_full_hf_url(self) -> None:
        res1 = _invoke_cli("qwen3:8b", "-q", "4bit", "-g", "4060ti", "8gb", "--json")
        self.assertEqual(res1.exit_code, 0, res1.output)
        data1 = json.loads(res1.output)
        self.assertEqual(data1["model_id"], "Qwen/Qwen3-8B")
        self.assertEqual(data1["quant"], "q4_k_m")

        res2 = _invoke_cli(
            "https://huggingface.co/Qwen/Qwen3-8B/blob/main/config.json",
            "-q",
            "4bit",
            "-g",
            "4060ti",
            "8gb",
            "--json",
        )
        self.assertEqual(res2.exit_code, 0, res2.output)
        data2 = json.loads(res2.output)
        self.assertEqual(data2["model_id"], "Qwen/Qwen3-8B")

    def test_hf_url_normalization_variants(self) -> None:
        self.assertEqual(
            normalize_hf_model_id("https://huggingface.co/Qwen/Qwen3-8B"),
            "Qwen/Qwen3-8B",
        )
        self.assertEqual(
            normalize_hf_model_id("https://huggingface.co/Qwen/Qwen3-8B/tree/main/"),
            "Qwen/Qwen3-8B",
        )
        self.assertEqual(normalize_hf_model_id("Qwen/Qwen3-8B"), "Qwen/Qwen3-8B")

    def test_prequantized_hf_config_autodetect(self) -> None:
        base_cfg = {
            "architectures": ["LlamaForCausalLM"],
            "model_type": "llama",
            "hidden_size": 4096,
            "intermediate_size": 14336,
            "num_attention_heads": 32,
            "num_hidden_layers": 32,
            "num_key_value_heads": 8,
            "vocab_size": 128256,
            "quantization_config": {"quant_method": "awq", "bits": 4},
        }
        spec = parse_hf_config("org/Llama-8B-AWQ", base_cfg)
        self.assertEqual(spec.default_quant, "int4")
        rep = estimate(spec, ctx=4096)
        self.assertEqual(rep.quant, "int4")

    def test_tiny_4gb_gpu_still_gets_usable_picks(self) -> None:
        res = _invoke_cli("pick", "4gb", "--json")
        self.assertEqual(res.exit_code, 0, res.output)
        payload = json.loads(res.output)
        self.assertGreaterEqual(len(payload["recommendations"]), 1)
        for rec in payload["recommendations"]:
            self.assertLessEqual(rec["vram_gb"], 4.0)

    def test_bad_inputs_fail_gracefully_without_traceback(self) -> None:
        bad_cases = [
            ("pick", "0gb"),
            ("pick", "nonexistent-gpu-xyz"),
            ("pick", "4060ti", "8gb", "-f", "unknownfamily"),
            ("pick", "4060ti", "8gb", "-t", "unknowntask"),
            ("check", "qwen3:8b", "--ctx", "0"),
            ("check", "qwen3:8b", "--batch", "-2"),
            ("check", "qwen3:8b", "--tokens", "notanumber"),
            ("check", "qwen3:8b", "--quant", "99bit"),
            ("check", "qwen3:8b", "--mode", "magic"),
        ]
        for args in bad_cases:
            res = _invoke_cli(*args)
            self.assertNotEqual(res.exit_code, 0, f"Expected non-zero exit for {args}")
            self.assertNotIn("Traceback", res.output, f"Unexpected traceback for {args}")

    def test_models_and_gpus_commands(self) -> None:
        res_gpus = _invoke_cli("gpus")
        self.assertEqual(res_gpus.exit_code, 0)
        self.assertIn("rtx4060ti8", res_gpus.output)
        self.assertIn("rx7900xtx", res_gpus.output)
        self.assertIn("b200", res_gpus.output)

        res_models = _invoke_cli("models", "--family", "qwen3", "--json")
        self.assertEqual(res_models.exit_code, 0)
        items = json.loads(res_models.output)
        self.assertGreaterEqual(len(items), 5)


class TestHeadlessTUI(unittest.TestCase):
    def test_tui_interactive_keys_and_search(self) -> None:
        async def _run() -> None:
            tui = VramfitTUI(initial_gpu=resolve_gpu("4060ti 8gb"), auto_detected=True)
            async with tui.run_test(size=(110, 32)) as pilot:
                # Initially populated with all catalog models
                self.assertGreaterEqual(len(tui._rows), 25)
                self.assertEqual(tui.active_gpu.key, "rtx4060ti8")
                self.assertEqual(tui.active_mode, "inference")

                # Navigate and cycle mode, quant, ctx, tokens, family
                await pilot.press("down")
                await pilot.press("m")
                self.assertEqual(tui.active_mode, "qlora")
                await pilot.press("t")
                self.assertEqual(tui.active_tokens, 100_000_000)
                await pilot.press("q")
                self.assertEqual(tui.active_quant, "q4_k_m")
                await pilot.press("c")
                self.assertEqual(tui.active_ctx, 16384)
                await pilot.press("f")
                self.assertNotEqual(tui.active_family, "all")

                # Open full 39-GPU picker modal, select a different GPU via down + enter
                await pilot.press("g")
                await pilot.pause()
                await pilot.press("down")
                await pilot.press("enter")
                await pilot.pause()
                self.assertNotEqual(tui.active_gpu.key, "rtx4060ti8")

                # Copy command action
                await pilot.press("enter")

                # Open HF URL modal via 'h', enter a catalog model URL and confirm
                await pilot.press("h")
                await pilot.pause()
                await pilot.press("q", "w", "e", "n", "3", ":", "8", "b", "enter")
                await pilot.pause()

                # Reset family to 'all' and verify Russian layout hotkeys (ь=m, й=q, с=c)
                while tui.active_family != "all":
                    await pilot.press("f")
                prev_mode = tui.active_mode
                await pilot.press("ь")
                self.assertNotEqual(tui.active_mode, prev_mode)

                # Search for 'qwen3'
                await pilot.press("/")
                await pilot.press("q", "w", "e", "n", "3")
                self.assertGreaterEqual(len(tui._rows), 5)
                self.assertTrue(all("qwen" in r.model.family for r in tui._rows))

                # Escape clears search, second escape quits cleanly
                await pilot.press("escape")
                await pilot.press("escape")

        asyncio.run(_run())


if __name__ == "__main__":
    unittest.main()
