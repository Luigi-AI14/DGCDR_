"""Offline unit tests for OllamaClient strict v3 JSON parsing."""

import json
import unittest
from unittest.mock import patch

from llm_explainer.ollama_client import OllamaClient, _parse_strict_v3_response


class StrictV3ResponseParsingTests(unittest.TestCase):
    def test_accepts_clean_json_and_trailing_stop_tokens(self):
        payload = '{"item_id":"B083TH1B45","item_title":"Test Item","explanation":"The item fits."}'
        for suffix in ("", "<|eot|>", "<|eot_id|>\n", "</s>", "  <|im_end|>  "):
            parsed = _parse_strict_v3_response(payload + suffix, "B083TH1B45", "Test Item")
            self.assertEqual(parsed["item_id"], "B083TH1B45")
            self.assertEqual(parsed["explanation"], "The item fits.")

    def test_rejects_arbitrary_trailing_data_or_second_json(self):
        payload = '{"item_id":"B083TH1B45","item_title":"Test Item","explanation":"The item fits."}'
        for bad_suffix in ('{"extra": 1}', " trailing prose", "<|eot|> extra"):
            with self.assertRaises(json.JSONDecodeError):
                _parse_strict_v3_response(payload + bad_suffix, "B083TH1B45", "Test Item")

    def test_rejects_mismatched_item_or_empty_explanation(self):
        for bad in (
            '{"item_id":"OTHER","item_title":"Test Item","explanation":"Fits."}<|eot|>',
            '{"item_id":"B083TH1B45","item_title":"Test Item","explanation":"   "}<|eot|>',
            '{"item_id":"B083TH1B45","item_title":"Test Item"}<|eot|>',
        ):
            with self.assertRaises(ValueError):
                _parse_strict_v3_response(bad, "B083TH1B45", "Test Item")

    def test_generate_explanation_recovers_muse_glimmer_eot_response(self):
        client = OllamaClient(model="muse-glimmer:30b")
        v3_prompt = "TASK\nInstructions\nINPUT\nUser input"
        raw = '{"item_id":"B083TH1B45","item_title":"Test Item","explanation":"Fits well."}<|eot|>'
        with patch.object(client, "_call_ollama_api", return_value=raw):
            result = client.generate_explanation(
                prompt=v3_prompt,
                expected_item={"item_id": "B083TH1B45", "item_title": "Test Item"},
            )
        self.assertEqual(result["explanation"], "Fits well.")


if __name__ == "__main__":
    unittest.main()
