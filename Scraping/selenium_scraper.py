"""Browser-automation fallback (Selenium) for pages whose content is not available via plain requests."""
from __future__ import annotations

import logging
import threading
import time
from urllib.parse import urlparse

from utils import FetchResult, RateLimiter, RobotsCache

logger = logging.getLogger(__name__)


class SeleniumScraper:
    def __init__(self, cfg: dict, limiter: RateLimiter, robots: RobotsCache) -> None:
        self.cfg = cfg
        self.sel = cfg["selenium"]
        self.limiter = limiter
        self.robots = robots
        self._driver = None
        self._lock = threading.Lock()
        self._disabled = False

    def _start(self) -> None:
        from selenium import webdriver
        from selenium.webdriver.chrome.options import Options

        opts = Options()
        if self.sel.get("headless", True):
            opts.add_argument("--headless=new")
        for arg in ("--disable-gpu", "--no-sandbox", "--window-size=1280,2000"):
            opts.add_argument(arg)
        opts.add_argument(f"--user-agent={self.cfg['request']['user_agent']}")
        driver = webdriver.Chrome(options=opts)   # Selenium Manager resolves the driver automatically
        driver.set_page_load_timeout(self.sel.get("page_load_timeout_seconds", 30))
        self._driver = driver

    def fetch(self, url: str) -> FetchResult:
        if self._disabled:
            return FetchResult(error="selenium_disabled")
        with self._lock:
            try:
                if self._driver is None:
                    self._start()
                delay = float(self.cfg["request"]["delay_between_requests_seconds"])
                self.limiter.wait(urlparse(url).netloc.lower(), delay)
                self._driver.get(url)
                time.sleep(self.sel.get("render_wait_seconds", 2))
                return FetchResult(200, self._driver.page_source)
            except Exception as exc:
                logger.warning("Selenium failed for %s: %s", url, type(exc).__name__)
                if self._driver is None:
                    self._disabled = True
                    logger.warning("Selenium disabled (browser could not start). Is Chrome installed?")
                return FetchResult(error=type(exc).__name__)

    def close(self) -> None:
        if self._driver is not None:
            try:
                self._driver.quit()
            except Exception:
                pass
            self._driver = None