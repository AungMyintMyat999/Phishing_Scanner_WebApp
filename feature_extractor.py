"""Real-time lexical feature extraction for Phishing URL Scanner."""

from __future__ import annotations

import ipaddress
import re
from typing import Any
from urllib.parse import urlparse

FEATURE_NAMES: list[str] = [
    "Have_IP",
    "Have_At",
    "URL_Length",
    "URL_Depth",
    "Redirection",
    "Prefix/Suffix",
    "TinyURL",
]

SHORTENING_DOMAINS: set[str] = {
    "bit.ly",
    "goo.gl",
    "shorte.st",
    "go2l.ink",
    "x.co",
    "ow.ly",
    "t.co",
    "tinyurl.com",
    "tr.im",
    "is.gd",
    "cli.gs",
    "yfrog.com",
    "migre.me",
    "ff.im",
    "tiny.cc",
    "url4.eu",
    "twit.ac",
    "su.pr",
    "twurl.nl",
    "snipurl.com",
    "short.to",
    "budurl.com",
    "ping.fm",
    "post.ly",
    "just.as",
    "bkite.com",
    "snipr.com",
    "fic.kr",
    "loopt.us",
    "doiop.com",
    "short.ie",
    "kl.am",
    "wp.me",
    "rubyurl.com",
    "om.ly",
    "to.ly",
    "bit.do",
    "lnkd.in",
    "db.tt",
    "qr.ae",
    "adf.ly",
    "bitly.com",
    "cur.lv",
    "ity.im",
    "q.gs",
    "po.st",
    "bc.vc",
    "twitthis.com",
    "u.to",
    "j.mp",
    "buzurl.com",
    "cutt.us",
    "u.bb",
    "yourls.org",
    "prettylinkpro.com",
    "scrnch.me",
    "filoops.info",
    "vzturl.com",
    "qr.net",
    "1url.com",
    "tweez.me",
    "v.gd",
    "link.zip.net",
    "rb.gy",
    "cutt.ly",
    "shorturl.at",
    "rebrand.ly",
    "t.ly",
}

HEX_IP_PATTERN = re.compile(r"^(0x[0-9a-fA-F]+\.){3}0x[0-9a-fA-F]+$|^0x[0-9a-fA-F]{8}$")


def normalize_url(raw_url: str) -> str:
    """Ensure the URL has a scheme so urllib.parse extracts host and path reliably."""
    url = raw_url.strip()
    if not url:
        raise ValueError("URL cannot be empty.")
    if not re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*://", url):
        url = f"http://{url}"
    return url


def _extract_hostname(parsed_url) -> str:
    """Extract clean lowercase hostname without credentials or port."""
    hostname = parsed_url.hostname or ""
    if not hostname and parsed_url.netloc:
        netloc = parsed_url.netloc.split("@")[-1]
        hostname = netloc.split(":")[0]
    return hostname.strip().lower().rstrip(".")


def has_ip_address(hostname: str) -> int:
    """Return 1 if hostname is an IPv4, IPv6, integer, or hex IP address, else 0."""
    if not hostname:
        return 0
    try:
        ipaddress.ip_address(hostname)
        return 1
    except ValueError:
        pass
    if HEX_IP_PATTERN.match(hostname):
        return 1
    # Pure decimal IP representation (e.g. http://3232235777/)
    if hostname.isdigit():
        try:
            ipaddress.ip_address(int(hostname))
            return 1
        except ValueError:
            pass
    return 0


def has_at_symbol(url: str) -> int:
    """Return 1 if '@' appears in the URL (browser ignores text before '@'), else 0."""
    return 1 if "@" in url else 0


def url_length_flag(url: str) -> int:
    """Return 1 if URL length is >= 54 characters (dataset convention), else 0."""
    return 1 if len(url) >= 54 else 0


def get_url_depth(parsed_url) -> int:
    """Count the number of non-empty path segments in the URL."""
    segments = [seg for seg in parsed_url.path.split("/") if seg]
    return len(segments)


def has_redirection(url: str) -> int:
    """Return 1 if '//' appears anywhere after the protocol separator, else 0."""
    scheme_idx = url.find("://")
    remainder = url[scheme_idx + 3 :] if scheme_idx != -1 else url
    return 1 if "//" in remainder else 0


def has_prefix_suffix(hostname: str) -> int:
    """Return 1 if '-' appears in the domain name (often used in spoofed domains), else 0."""
    return 1 if "-" in hostname else 0


def is_tiny_url(hostname: str) -> int:
    """Return 1 if hostname belongs to a known URL shortening service, else 0."""
    if not hostname:
        return 0
    if hostname in SHORTENING_DOMAINS:
        return 1
    return 1 if any(hostname.endswith(f".{shortener}") for shortener in SHORTENING_DOMAINS) else 0


def extract_url_features(raw_url: str) -> dict[str, Any]:
    """Extract all 7 lexical features, ordered vector, breakdown, and triggered risk signals."""
    normalized = normalize_url(raw_url)
    parsed = urlparse(normalized)
    hostname = _extract_hostname(parsed)
    if not hostname:
        raise ValueError("Could not parse a valid domain or host from the provided URL.")

    have_ip = has_ip_address(hostname)
    have_at = has_at_symbol(normalized)
    length_flag = url_length_flag(normalized)
    depth = get_url_depth(parsed)
    redirection = has_redirection(normalized)
    prefix_suffix = has_prefix_suffix(hostname)
    tiny_url = is_tiny_url(hostname)

    values = {
        "Have_IP": have_ip,
        "Have_At": have_at,
        "URL_Length": length_flag,
        "URL_Depth": depth,
        "Redirection": redirection,
        "Prefix/Suffix": prefix_suffix,
        "TinyURL": tiny_url,
    }

    url_char_len = len(normalized)
    deep_path_triggered = depth >= 4

    feature_details = [
        {
            "name": "Have_IP",
            "label": "IP Address in Host",
            "value": have_ip,
            "display_value": "Detected" if have_ip else "Clear",
            "triggered": bool(have_ip),
            "severity": "high",
            "description": (
                f"Host '{hostname}' is a raw IP address rather than a registered domain name."
                if have_ip
                else "Host uses a standard domain name instead of a raw IP address."
            ),
        },
        {
            "name": "Have_At",
            "label": "'@' Symbol Spoofing",
            "value": have_at,
            "display_value": "Detected" if have_at else "Clear",
            "triggered": bool(have_at),
            "severity": "high",
            "description": (
                "Contains an '@' symbol, which browsers can interpret to mask the true destination host."
                if have_at
                else "No '@' credential/spoofing token found in the URL."
            ),
        },
        {
            "name": "URL_Length",
            "label": "Excessive URL Length",
            "value": length_flag,
            "display_value": f"Long ({url_char_len} chars)" if length_flag else f"Normal ({url_char_len} chars)",
            "triggered": bool(length_flag),
            "severity": "medium",
            "description": (
                f"URL is {url_char_len} characters long (>= 54 threshold), often used to hide malicious paths."
                if length_flag
                else f"URL length is {url_char_len} characters (under the 54-character risk threshold)."
            ),
        },
        {
            "name": "URL_Depth",
            "label": "URL Path Depth",
            "value": depth,
            "display_value": f"{depth} {'level' if depth == 1 else 'levels'}",
            "triggered": deep_path_triggered,
            "severity": "low",
            "description": (
                f"Deeply nested path with {depth} segments, commonly seen in obfuscated phishing kits."
                if deep_path_triggered
                else f"Path contains {depth} nested {'segment' if depth == 1 else 'segments'}."
            ),
        },
        {
            "name": "Redirection",
            "label": "Double-Slash Redirection",
            "value": redirection,
            "display_value": "Detected" if redirection else "Clear",
            "triggered": bool(redirection),
            "severity": "high",
            "description": (
                "Found '//' after the protocol prefix, indicating an embedded redirect or deceptive path."
                if redirection
                else "No suspicious '//' redirection sequence found in the path."
            ),
        },
        {
            "name": "Prefix/Suffix",
            "label": "Hyphenated Domain",
            "value": prefix_suffix,
            "display_value": "Hyphen Found" if prefix_suffix else "Clear",
            "triggered": bool(prefix_suffix),
            "severity": "medium",
            "description": (
                f"Domain '{hostname}' includes a hyphen ('-'), frequently used to impersonate trusted brands."
                if prefix_suffix
                else f"Domain '{hostname}' does not use hyphenated prefix/suffix patterns."
            ),
        },
        {
            "name": "TinyURL",
            "label": "URL Shortener Service",
            "value": tiny_url,
            "display_value": "Shortener" if tiny_url else "Direct",
            "triggered": bool(tiny_url),
            "severity": "medium",
            "description": (
                f"Host '{hostname}' matches a known URL shortener, obscuring the final destination."
                if tiny_url
                else "URL does not route through a known link-shortening service."
            ),
        },
    ]

    triggered_signals = [
        {
            "feature": item["name"],
            "label": item["label"],
            "value": item["value"],
            "severity": item["severity"],
            "description": item["description"],
        }
        for item in feature_details
        if item["triggered"]
    ]

    return {
        "normalized_url": normalized,
        "hostname": hostname,
        "values": values,
        "vector": [values[name] for name in FEATURE_NAMES],
        "features": feature_details,
        "triggered_signals": triggered_signals,
    }
