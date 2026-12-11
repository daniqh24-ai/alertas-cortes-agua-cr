from playwright.sync_api import sync_playwright
import time

with sync_playwright() as p:
    browser = p.chromium.launch()
    page = browser.new_page(viewport={"width": 1440, "height": 900})
    page.goto("http://localhost:8501", wait_until="networkidle")
    time.sleep(3)
    page.screenshot(path="docs/figuras/dashboard_tab1_zona.png")

    tabs = page.locator("button[role='tab']")
    tabs.nth(1).click()
    time.sleep(2)
    page.screenshot(path="docs/figuras/dashboard_tab2_operador.png")

    tabs.nth(2).click()
    time.sleep(2)
    page.screenshot(path="docs/figuras/dashboard_tab3_explicacion.png")

    browser.close()
print("ok")
