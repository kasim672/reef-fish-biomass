"""HTTP helpers: a session with retries that prefers IPv4 (some NOAA hosts publish unreachable IPv6 routes)."""
from __future__ import annotations

import socket

import requests
import urllib3.util.connection as urllib3_cn
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

urllib3_cn.allowed_gai_family = lambda: socket.AF_INET


def make_session(retries: int = 3) -> requests.Session:
    s = requests.Session()
    retry = Retry(total=retries, backoff_factor=1.0, status_forcelist=(500, 502, 503, 504), allowed_methods=("GET",))
    s.mount("https://", HTTPAdapter(max_retries=retry))
    s.headers["User-Agent"] = "reef-fish-biomass-upscaling/0.1 (research code)"
    return s
