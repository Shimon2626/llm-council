"""The three faults of the 2026-12-31 M4 RevLearn run."""
import unittest
from unittest.mock import patch

from backend import council
from backend.preflight import build_preflight
from backend.web_search import resolve_web_search

DOC, CHECK = "Plan_v3.docx", "Plan_v3_SourceCheck.docx"
PROMPT = f"""1. Manifest
Item	Value
Document {DOC}
Source check
file
{CHECK}
2. Standing instructions
You have no browsing. Source check the claims.
"""


def attach(name):
    return f"\n\n**Attached file: {name}**\n```\ntext\n```"


class Manifest(unittest.TestCase):
    def test_numbered_manifest_reports_the_missing_file(self):
        result = build_preflight(PROMPT + attach(DOC + ".md"))
        self.assertEqual([m["name"] for m in result["missing"]], [CHECK])
        self.assertEqual(result["extra"], [])

    def test_both_files_attached_passes(self):
        self.assertTrue(build_preflight(PROMPT + attach(DOC + ".md") + attach(CHECK))["ok"])

    def test_listed_md_name_and_numbered_list_pass(self):
        prompt = "1. Manifest\n1. notes.docx.md\n2. File Notes.docx\n2. Task\nReview."
        result = build_preflight(prompt + attach("notes.docx.md") + attach("File Notes.docx"))
        self.assertTrue(result["ok"], result)

    def test_a_manifest_chapter_in_an_attachment_is_not_a_manifest(self):
        spec = "\n\n**Attached file: spec.md**\n```\n3. Manifest\nThe extension manifest.\n```"
        self.assertTrue(build_preflight("Review this." + spec)["ok"])


class NoInstructions(unittest.TestCase):
    def test_files_without_a_question_or_prompt_file_are_refused(self):
        self.assertTrue(build_preflight(attach("plan.md"))["no_instructions"])
        self.assertFalse(build_preflight("Review this." + attach("plan.md"))["no_instructions"])
        marked = "\n\n**Attached file: ask.md [PROMPT FILE]**\n```\nReview.\n```"
        self.assertTrue(build_preflight(marked)["ok"])


class Web(unittest.TestCase):
    def test_a_prompt_that_forbids_browsing_is_not_searched(self):
        self.assertFalse(resolve_web_search("auto", PROMPT)["enabled"])
        self.assertTrue(resolve_web_search("on", PROMPT)["enabled"])


class NearEmptySeat(unittest.IsolatedAsyncioTestCase):
    async def test_short_reply_to_a_long_question_is_replaced(self):
        async def fake(specs, *args, **kwargs):
            return {
                council._seat_label(s): {
                    "provider": "openrouter", "model": council._seat_label(s),
                    "content": "unreadable" if council._seat_label(s) == "a/short" else "r" * 4_000,
                } for s in specs
            }

        with patch.object(council, "query_models_parallel", fake), \
                patch.object(council, "reserve_seats", lambda: [{"openrouter": "b/reserve"}]):
            rows = await council.stage1_collect_responses("q" * 25_000, [{"openrouter": "a/short"}, {"openrouter": "c/full"}])
        self.assertEqual([(r["seat"], r["status"]) for r in rows],
                         [("a/short", "empty"), ("c/full", "ok"), ("b/reserve", "ok")])


if __name__ == "__main__":
    unittest.main()
