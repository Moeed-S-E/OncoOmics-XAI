"""Wait for Streamlit Community Cloud and verify the Prediction Lab build caption."""
from __future__ import annotations

import asyncio
import os
import re
import sys

from playwright.async_api import Error as PlaywrightError
from playwright.async_api import async_playwright

BUILD_PATTERN = re.compile(r"(?m)^\s*Build\s+([A-Za-z0-9._-]+)\s*$")
ATTEMPTS = 15
RETRY_SECONDS = 20


async def main() -> None:
    app_url = os.environ.get("STREAMLIT_APP_URL", "").strip()
    expected = os.environ.get("EXPECTED_COMMIT", "").strip().lower()
    if not app_url.startswith("https://") or len(expected) != 40:
        raise SystemExit("STREAMLIT_APP_URL and a full 40-character EXPECTED_COMMIT are required.")

    accepted = {expected, expected[:7]}
    observed = "not yet read"
    last_error = "no response"
    async with async_playwright() as playwright:
        browser = await playwright.chromium.launch()
        page = await browser.new_page()
        try:
            for attempt in range(1, ATTEMPTS + 1):
                try:
                    await page.goto(app_url, wait_until="domcontentloaded", timeout=30_000)
                    nav = page.get_by_test_id("stSidebarNav")
                    await nav.get_by_text("Prediction Lab", exact=True).click(timeout=10_000)
                    await page.wait_for_timeout(2_000)
                    build_label = page.get_by_text(re.compile(r"Build\s+\S+")).last
                    await build_label.wait_for(timeout=5_000)
                    body = await page.locator("body").inner_text(timeout=5_000)
                    match = BUILD_PATTERN.search(body)
                    observed = match.group(1).lower() if match else "build caption missing"
                    if observed in accepted:
                        print(f"Verified Streamlit build {observed} for commit {expected}.")
                        return
                    last_error = f"deployed Build ID was {observed!r}"
                except PlaywrightError as error:
                    last_error = str(error).splitlines()[0]

                print(f"Attempt {attempt}/{ATTEMPTS}: {last_error}", file=sys.stderr)
                if attempt < ATTEMPTS:
                    await asyncio.sleep(RETRY_SECONDS)
        finally:
            await browser.close()

    raise SystemExit(
        f"Streamlit did not report build {expected[:7]} (or the full SHA) after "
        f"{ATTEMPTS} attempts; last result: {last_error}."
    )


if __name__ == "__main__":
    asyncio.run(main())
