import html
import re
from typing import Dict, List, Optional, Tuple, Union


def parse_cluster_urls(raw_urls: Union[str, List[str]]) -> List[str]:
    if not raw_urls:
        return []

    lines: List[str] = []
    if isinstance(raw_urls, list):
        lines = [str(x) for x in raw_urls]
    else:
        lines = str(raw_urls).splitlines()

    parsed = []
    seen = set()
    for line in lines:
        cleaned = line.strip()
        if not cleaned or cleaned.startswith("#"):
            continue
        cleaned = cleaned.rstrip("/")
        if not cleaned.startswith("http://") and not cleaned.startswith("https://"):
            cleaned = "http://" + cleaned
        if cleaned not in seen:
            seen.add(cleaned)
            parsed.append(cleaned)
    return parsed


def render_cluster_status_table(
    raw_urls: Union[str, List[str]],
    test_results: Optional[Dict[str, Tuple[bool, str]]] = None,
) -> str:
    urls = parse_cluster_urls(raw_urls)
    if not urls:
        return (
            '<div class="cluster-table-container">'
            '<div class="cluster-table-empty">No remote servers configured. Enter server URLs above.</div>'
            '</div>'
        )

    total_count = len(urls)
    parsed_items = []
    online_count = 0
    offline_count = 0

    for original_idx, url in enumerate(urls, start=1):
        ok = None
        detail = "Ready for connection test"
        if test_results is not None:
            if url in test_results:
                ok, detail = test_results[url]
            elif (url + "/") in test_results:
                ok, detail = test_results[url + "/"]

        if ok is True:
            priority = 0
            badge_cls = "badge-online"
            badge_text = "Online"
            online_count += 1
        elif ok is False:
            priority = 2
            badge_cls = "badge-offline"
            badge_text = "Offline"
            offline_count += 1
        else:
            priority = 1
            badge_cls = "badge-ready"
            badge_text = "Ready"

        parsed_items.append({
            "priority": priority,
            "original_idx": original_idx,
            "url": url,
            "badge_cls": badge_cls,
            "badge_text": badge_text,
            "detail": detail,
        })

    # Sort priority: Online (0) at top, Ready (1) next, Offline (2) at bottom
    parsed_items.sort(key=lambda x: (x["priority"], x["original_idx"]))

    rows_html = []
    for display_idx, item in enumerate(parsed_items, start=1):
        clean_url = html.escape(item["url"])
        clean_detail = html.escape(item["detail"])

        row = (
            f'<tr>'
            f'<td style="width: 48px; text-align: center; color: var(--body-text-color-subdued); font-weight: 500;">#{display_idx}</td>'
            f'<td class="cluster-url-cell">{clean_url}</td>'
            f'<td style="width: 90px;"><span class="cluster-badge {item["badge_cls"]}">{item["badge_text"]}</span></td>'
            f'<td class="cluster-details-cell">{clean_detail}</td>'
            f'</tr>'
        )
        rows_html.append(row)

    if test_results is not None:
        summary_html = (
            f'<summary class="cluster-summary-bar">'
            f'<span class="cluster-summary-title">'
            f'<span class="cluster-accordion-arrow"></span>'
            f'Cluster: <strong>{total_count} workers</strong>'
            f'</span>'
            f'<span><span class="cluster-badge badge-online">{online_count} Online</span> '
            f'&nbsp; <span class="cluster-badge badge-offline">{offline_count} Offline</span></span>'
            f'</summary>'
        )
    else:
        summary_html = (
            f'<summary class="cluster-summary-bar">'
            f'<span class="cluster-summary-title">'
            f'<span class="cluster-accordion-arrow"></span>'
            f'Cluster: <strong>{total_count} workers</strong>'
            f'</span>'
            f'<span style="font-weight: 500; font-size: 11.5px;">Ready to test</span>'
            f'</summary>'
        )

    table_body = "".join(rows_html)
    return (
        f'<details class="cluster-details-accordion" open>'
        f'{summary_html}'
        f'<div class="cluster-table-container">'
        f'<table class="cluster-table">'
        f'<thead>'
        f'<tr>'
        f'<th style="width: 48px; text-align: center;">#</th>'
        f'<th>Server URL</th>'
        f'<th style="width: 90px;">Status</th>'
        f'<th>Details / Latency</th>'
        f'</tr>'
        f'</thead>'
        f'<tbody>{table_body}</tbody>'
        f'</table>'
        f'</div>'
        f'</details>'
    )

