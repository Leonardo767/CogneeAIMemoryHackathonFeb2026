import argparse
import json
import sys
from urllib.request import urlopen, Request


def http_get_json(url):
    with urlopen(url) as resp:
        return json.loads(resp.read().decode("utf-8"))


def http_post_json(url):
    req = Request(url, method="POST")
    with urlopen(req) as resp:
        return json.loads(resp.read().decode("utf-8"))


def print_section(title):
    print("\n" + "=" * 80)
    print(title)
    print("=" * 80)


def print_search_results(base, label, query, limit=5):
    url = f"{base}/api/search?q={query}&limit={limit}"
    data = http_get_json(url)
    results = data.get("results", [])
    print(f"{label}: {len(results)} results")
    for r in results[:3]:
        text = (r.get("text") or "").replace("\n", " ")
        snippet = text[:160] + ("..." if len(text) > 160 else "")
        print(f"  - {r.get('id')} (score {r.get('score'):.4f}) {snippet}")


def main():
    parser = argparse.ArgumentParser(description="CLI demo: cognee OFF vs ON results")
    parser.add_argument("--base-url", default="http://137.184.40.96:6971", help="Base URL for Project 3 API")
    parser.add_argument("--show-explain", action="store_true", help="Run cognee-explain on first match")
    parser.add_argument("--debug", action="store_true", help="Print extra diagnostics")
    args = parser.parse_args()

    base = args.base_url.rstrip("/")

    # OFF
    print_section("Turn cognee OFF")
    print(http_post_json(f"{base}/api/toggle-cognee?enabled=false"))
    print("Status:", http_get_json(f"{base}/api/cognee-status"))
    off_results = http_get_json(f"{base}/api/anomalies?anomaly_type=semantic_mismatch")
    off_count = len(off_results.get("anomalies", []))
    print(f"semantic_mismatch anomalies (OFF): {off_count}")
    if args.debug:
        summary = http_get_json(f"{base}/api/anomalies").get("summary", {})
        print("Summary (OFF):", summary)

    # ON
    print_section("Turn cognee ON")
    print(http_post_json(f"{base}/api/toggle-cognee?enabled=true"))
    print("Status:", http_get_json(f"{base}/api/cognee-status"))
    on_results = http_get_json(f"{base}/api/anomalies?anomaly_type=semantic_mismatch")
    anomalies = on_results.get("anomalies", [])
    on_count = len(anomalies)
    print(f"semantic_mismatch anomalies (ON): {on_count}")
    if args.debug:
        summary = http_get_json(f"{base}/api/anomalies").get("summary", {})
        print("Summary (ON):", summary)
    if anomalies:
        first = anomalies[0]
        print("First semantic_mismatch id:", first.get("id"))
        print("Detail:", first.get("detail"))
        if args.show_explain:
            print_section("Cognee Explain")
            explain = http_get_json(f"{base}/api/cognee-explain/{first.get('id')}")
            print(explain.get("explanation"))
    else:
        if args.debug:
            print_section("Diagnostics: Search for injected anomaly")
            print_search_results(base, "Search: Diet Coke", "Diet%20Coke", limit=5)
            print_search_results(base, "Search: TX-V4-M09-999999", "TX-V4-M09-999999", limit=5)

    print_section("Demo Verdict")
    off_ok = off_count == 0
    on_ok = on_count >= 1
    print(f"OFF should be 0: {'PASS' if off_ok else 'FAIL'} ({off_count})")
    print(f"ON should be >=1: {'PASS' if on_ok else 'FAIL'} ({on_count})")
    if off_ok and on_ok:
        print("RESULT: READY FOR DEMO")
    else:
        print("RESULT: NEEDS ATTENTION")


if __name__ == "__main__":
    sys.exit(main())
