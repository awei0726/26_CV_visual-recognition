"""Optional browser smoke test. Requires Playwright and Chromium."""

import sys
from playwright.sync_api import sync_playwright

with sync_playwright() as p:
    browser = p.chromium.launch(channel=sys.argv[2] if len(sys.argv) > 2 else None)
    page = browser.new_page()
    errors = []
    page.on("pageerror", lambda exc: errors.append(str(exc)))
    page.goto(sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8765/")
    assert page.evaluate(
        """slots.length===6 && target.split(' ').every((w,i)=>slots[i].includes(w))"""
    )
    assert page.evaluate(
        """compare('A B C','A Z C').S===1 && compare('A B C','A C').D===1 && compare('A B C','A X B C').I===1"""
    )
    page.click("#next")
    assert page.evaluate("trials.length===0")
    if page.locator("#sample").is_visible():
        page.click("#sample")
        page.wait_for_function("current===null", timeout=18000)
        assert page.evaluate(
            "trials.length===0 && document.getElementById('ms').textContent.includes('—')===false"
        )
        print(page.inner_text("#history"))
    else:
        assert page.locator("#play").is_hidden()
    assert not errors, errors
    browser.close()
    print("OK")
