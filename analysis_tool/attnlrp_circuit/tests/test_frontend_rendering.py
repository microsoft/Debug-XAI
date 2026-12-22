import html
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import unittest


MAIN_JS = Path(__file__).resolve().parents[1] / "frontend" / "js" / "main.js"


class FrontendRenderingTests(unittest.TestCase):
    def test_logits_render_as_text_and_buttons_preserve_values(self):
        browser = next(
            (
                path
                for path in (
                    shutil.which("msedge"),
                    shutil.which("chromium"),
                    shutil.which("chromium-browser"),
                    shutil.which("google-chrome"),
                    os.path.join(
                        os.environ.get("PROGRAMFILES(X86)", ""),
                        "Microsoft", "Edge", "Application", "msedge.exe",
                    ),
                )
                if path and Path(path).is_file()
            ),
            None,
        )
        if browser is None:
            self.skipTest("Edge or Chromium is required for DOM regression tests")

        page_html = r"""
<!doctype html>
<meta charset="utf-8">
<table id="logits-table"><tbody></tbody></table>
<select id="pruning-mode"><option>by_per_layer_cum_mass_percentile</option></select>
<div id="ctrl-top-p"></div><div id="ctrl-global-thresh"></div>
<input id="layers-list">
<select id="bp-mode"><option>logit_diff</option></select>
<select id="bp-strategy"><option>by_ref_token</option></select>
<div id="diff-strategy-opts"></div>
<div id="opt-topk"></div><div id="opt-ref"></div>
<input id="bp-ref-id">
<div id="contrast-token-display"></div>
<select id="trace-dataset"></select>
<input id="prompt-input" value="test prompt">
<input id="gen-max-tokens" value="7">
<pre id="test-result">NOT RUN</pre>
<script>
let generationPayload;
window.fetch = async (url, options) => {
    if (url === "/api/generate") {
        generationPayload = JSON.parse(options.body);
        return {ok: true, json: async () => ({generated_text: "<b>literal output</b>"})};
    }
    return {ok: true, json: async () => ({datasets: []})};
};
</script>
<script src="MAIN_JS_URI"></script>
<script>
window.addEventListener("DOMContentLoaded", async () => {
    const result = document.getElementById("test-result");
    const check = (condition, message) => {
        if (!condition) throw new Error(message);
    };
    try {
        const tokens = [
            "ordinary token",
            "<span data-render-probe='markup'>not markup</span>",
            "'\"&<>\\",
            "\n",
            "\n\n",
            "\r\n",
            "mixed\ntext",
        ];
        const data = tokens.map((token_str, index) => ({
            rank: index + 1, token_id: index + 10, token_str, logit: 1.23456,
        }));
        const expected = [
            tokens[0], tokens[1], tokens[2], "\\n", "\\n\\n", "\\r\\n", "mixed\\ntext",
        ];
        renderLogitsTable(data);
        const body = document.querySelector("#logits-table tbody");
        check(body.rows.length === data.length, "all rows render");
        check(!body.querySelector("[data-render-probe]"), "token markup must stay text");
        check(!body.querySelector("[onclick]"), "no inline JavaScript handlers");
        for (let index = 0; index < data.length; index++) {
            const row = body.rows[index];
            const item = data[index];
            check(row.cells[0].textContent === String(item.rank), "rank preserved");
            check(row.cells[1].textContent === String(item.token_id), "token ID preserved");
            check(row.cells[2].textContent === expected[index], "token display preserved");
            check(row.cells[3].textContent === "1.2346", "logit formatting preserved");
            row.querySelector(".btn-select-ref").click();
            check(appState.selectedContrastToken.id === item.token_id, "contrast ID preserved");
            check(appState.selectedContrastToken.name === item.token_str, "raw contrast text preserved");
            check(appState.selectedContrastToken.logit === item.logit, "contrast logit preserved");
            check(row.querySelector(".btn-select-ref").classList.contains("selected"),
                "contrast selection styling preserved");
        }
        const button = body.rows[0].querySelector(".btn-generate-cont");
        button.click();
        check(button.disabled, "generate button disabled while pending");
        await new Promise(resolve => setTimeout(resolve, 0));
        check(generationPayload.append_token_id === data[0].token_id, "generate ID preserved");
        check(generationPayload.prompt === "test prompt", "generate prompt preserved");
        check(generationPayload.max_new_tokens === 7, "generate limit preserved");
        check(!button.disabled && button.textContent === "Generate", "generate button restored");
        check(button.nextElementSibling.className === "gen-result", "result remains next to button");
        check(button.nextElementSibling.textContent === "<b>literal output</b>",
            "generation result remains literal text");
        check(!button.nextElementSibling.querySelector("b"), "generation output is not HTML");
        renderLogitsTable([]);
        check(body.rows.length === 0, "rerender clears old rows");
        result.textContent = "PASS";
    } catch (error) {
        result.textContent = "FAIL: " + error.stack;
    }
});
</script>
"""
        with tempfile.TemporaryDirectory(prefix="attnlrp-dom-") as directory:
            page = Path(directory) / "test.html"
            page.write_text(
                page_html.replace("MAIN_JS_URI", MAIN_JS.as_uri()), encoding="utf-8"
            )
            completed = subprocess.run(
                [
                    browser,
                    "--headless=new",
                    "--disable-gpu",
                    "--no-first-run",
                    "--no-default-browser-check",
                    f"--user-data-dir={Path(directory) / 'profile'}",
                    "--virtual-time-budget=3000",
                    "--dump-dom",
                    page.as_uri(),
                ],
                capture_output=True,
                text=True,
                encoding="utf-8",
                timeout=60,
            )
        self.assertEqual(completed.returncode, 0, completed.stderr)
        result = re.search(
            r'<pre id="test-result">(.*?)</pre>', completed.stdout, re.DOTALL
        )
        self.assertIsNotNone(result, completed.stdout)
        self.assertEqual(html.unescape(result.group(1)), "PASS")


if __name__ == "__main__":
    unittest.main()
