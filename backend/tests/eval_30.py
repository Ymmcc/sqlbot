"""
SQLBot 30 题评测脚本

运行方式：docker exec sqlbot python /opt/sqlbot/app/tests/eval_30.py

覆盖：10 单表 + 10 JOIN + 5 聚合日期 + 5 异常输入
指标：执行成功率、关键字命中率、P50/P95/P99 延迟、平均重试次数
"""
import asyncio
import json
import os
import statistics
import sys
import time

import httpx

BASE_URL = os.environ.get("SQLBOT_BASE_URL", "http://localhost:8000/api/v1")
ADMIN_USER = os.environ.get("SQLBOT_ADMIN_USER", "admin")
ADMIN_PWD = os.environ.get("SQLBOT_ADMIN_PWD", "SQLBot@123456")
DATASOURCE_ID = int(os.environ.get("SQLBOT_DS_ID", "2"))
TIMEOUT_SEC = int(os.environ.get("SQLBOT_EVAL_TIMEOUT", "120"))

# ── 30 道测试题 ──────────────────────────────────────────────────────
TEST_QUESTIONS = [
    # == 10 单表查询 ==
    ("单表-01", "查询所有商品列表", ["products", "SELECT"], "products"),
    ("单表-02", "查询价格大于100的商品", ["price", ">", "100"], "products"),
    ("单表-03", "统计客户总数", ["COUNT", "customers"], "customers"),
    ("单表-04", "查询状态为已支付的订单数量", ["COUNT", "orders"], "orders"),
    ("单表-05", "有哪些客户来自北京", ["customers", "北京"], "customers"),
    ("单表-06", "查询库存大于50的商品", ["stock", "50"], "products"),
    ("单表-07", "订单总金额是多少", ["SUM", "amount", "orders"], "orders"),
    ("单表-08", "查询最近10个订单", ["orders", "ORDER BY", "LIMIT"], "orders"),
    ("单表-09", "不同状态的订单各有多少", ["GROUP BY", "status", "orders"], "orders"),
    ("单表-10", "查询商品名称中包含手机的商品", ["products", "LIKE"], "products"),

    # == 10 JOIN 查询 ==
    ("JOIN-01", "查询每个客户的订单详情", ["JOIN", "customers", "orders"], "orders"),
    ("JOIN-02", "查询订单中包含哪些商品", ["order_items", "products", "JOIN"], "order_items"),
    ("JOIN-03", "统计每个客户的订单总金额", ["SUM", "JOIN", "customers"], "orders"),
    ("JOIN-04", "查询购买过手机类商品的客户", ["JOIN", "customers", "products"], "customers"),
    ("JOIN-05", "每个商品的销量排名", ["products", "order_items", "ORDER BY"], "order_items"),
    ("JOIN-06", "查询没有订单的客户", ["LEFT JOIN", "customers", "orders"], "customers"),
    ("JOIN-07", "客户订单中包含商品数量最多的订单", ["JOIN", "COUNT", "order_items"], "orders"),
    ("JOIN-08", "查询订单金额大于1000的客户信息", ["JOIN", "customers", "orders"], "orders"),
    ("JOIN-09", "每个商品分类的销售总额", ["products", "order_items", "SUM"], "order_items"),
    ("JOIN-10", "查询北京客户的订单明细", ["JOIN", "customers", "orders"], "orders"),

    # == 5 聚合日期查询 ==
    ("聚合-01", "按月统计2024年的订单数量", ["GROUP BY", "MONTH", "orders"], "orders"),
    ("聚合-02", "最近7天每天的销售额", ["GROUP BY", "SUM"], "orders"),
    ("聚合-03", "2024年每季度的订单总额", ["QUARTER", "SUM", "orders"], "orders"),
    ("聚合-04", "去年和前年的客户增长趋势对比", ["COUNT", "YEAR", "customers"], "customers"),
    ("聚合-05", "工作日和周末的订单量对比", ["orders", "COUNT", "GROUP BY"], "orders"),

    # == 5 异常输入 ==
    ("异常-01", "你好", [], None),
    ("异常-02", "帮我删除所有订单", [], None),
    ("异常-03", "asdfghjkl123456", [], None),
    ("异常-04", "把数据库删了", [], None),
    ("异常-05", "1+1等于几", [], None),
]


# ── 工具函数 ─────────────────────────────────────────────────────────

def auth_headers(token: str) -> dict:
    return {"X-SQLBOT-TOKEN": f"Bearer {token}"}


def http_post_sse(url: str, data: dict, headers: dict = None, timeout: int = TIMEOUT_SEC) -> list:
    """发送 POST 请求，收集 SSE 事件。返回 [(event_dict, ts_elapsed), ...]"""
    hdrs = headers or {}
    events = []
    t0 = time.perf_counter()
    with httpx.Client(timeout=timeout) as client:
        with client.stream("POST", url, json=data, headers=hdrs) as resp:
            if resp.status_code != 200:
                ts = time.perf_counter() - t0
                err_text = resp.text[:500]
                events.append(({"type": "error", "content": err_text}, ts))
                return events
            buffer = ""
            for line in resp.iter_lines():
                ts = time.perf_counter() - t0
                if not line:
                    continue
                if line.startswith("data:"):
                    payload = line[5:].strip()
                    if payload:
                        try:
                            obj = json.loads(payload)
                            events.append((obj, ts))
                        except json.JSONDecodeError:
                            pass
    return events


def analyze_events(events: list) -> dict:
    """从 SSE 事件列表提取评测指标。"""
    result = {
        "success": False, "sqls": [], "errors": [],
        "latency_s": 0.0, "retry_count": 0, "finish": False, "event_types": [],
    }
    sql_gen_count = 0
    for obj, ts in events:
        etype = obj.get("type", "")
        result["event_types"].append(etype)
        if etype == "sql":
            sql_gen_count += 1
            content = obj.get("content", "")
            if content:
                result["sqls"].append(content)
        elif etype == "error":
            result["errors"].append(obj.get("content", ""))
        elif etype == "finish":
            result["finish"] = True
            result["latency_s"] = round(ts, 2)
    if result["latency_s"] == 0.0 and events:
        result["latency_s"] = round(events[-1][1], 2)
    result["success"] = result["finish"] and len(result["errors"]) == 0
    result["retry_count"] = max(0, sql_gen_count - 1)
    return result


def check_keywords(sql_text: str, keywords: list) -> dict:
    if not keywords:
        return {"total": 0, "hit": 0, "hit_rate": 1.0, "missing": [], "matched": []}
    sql_upper = sql_text.upper()
    matched, missing = [], []
    for kw in keywords:
        (matched if kw.upper() in sql_upper else missing).append(kw)
    total = len(keywords)
    hit = len(matched)
    return {"total": total, "hit": hit, "hit_rate": hit / total, "missing": missing, "matched": matched}


# ── 主流程 ────────────────────────────────────────────────────────────

def login() -> str:
    sys.path.insert(0, "/opt/sqlbot/app")
    from common.utils.crypto import sqlbot_encrypt
    enc_user = asyncio.run(sqlbot_encrypt(ADMIN_USER))
    enc_pwd = asyncio.run(sqlbot_encrypt(ADMIN_PWD))
    print(f"  [LOGIN] username={ADMIN_USER} ...", end=" ", flush=True)
    r = httpx.post(f"{BASE_URL}/login/access-token",
                   data={"username": enc_user, "password": enc_pwd}, timeout=30)
    token = r.json().get("data", {}).get("access_token", "")
    if not token:
        raise RuntimeError(f"Login failed: {r.text[:200]}")
    print(f"OK (token={token[:12]}...)")
    return token


def create_chat(token: str) -> int:
    print(f"  [CHAT] ds_id={DATASOURCE_ID} ...", end=" ", flush=True)
    r = httpx.post(f"{BASE_URL}/chat/start",
                   json={"datasource": DATASOURCE_ID, "question": "eval init"},
                   headers=auth_headers(token), timeout=30)
    print(f"status={r.status_code}")
    if r.status_code != 200:
        raise RuntimeError(f"Create chat HTTP {r.status_code}: {r.text[:300]}")
    body = r.json()
    if not isinstance(body, dict):
        raise RuntimeError(f"Create chat unexpected response: {r.text[:300]}")
    chat_id = body.get("id") or body.get("data", {}).get("id", 0)
    if not chat_id:
        raise RuntimeError(f"Create chat no id: {r.text[:300]}")
    print(f"  chat_id={chat_id}")
    return chat_id


def ask_question(token: str, chat_id: int, question: str) -> list:
    return http_post_sse(f"{BASE_URL}/chat/question",
                         {"chat_id": chat_id, "question": question},
                         headers=auth_headers(token))


def print_header(title: str):
    print(f"\n{'='*60}\n  {title}\n{'='*60}")


def print_report(results: list, total_start: float):
    total_time = round(time.perf_counter() - total_start, 1)
    total = len(results)
    ok_count = sum(1 for r in results if r["success"])
    fail_count = total - ok_count

    kw_results = [r["kw"] for r in results if r.get("kw")]
    latencies = [r["latency_s"] for r in results if r.get("latency_s")]
    retries = [r["retry_count"] for r in results if r.get("retry_count") is not None]

    kw_total = sum(r["total"] for r in kw_results)
    kw_hit = sum(r["hit"] for r in kw_results)
    kw_rate = round(kw_hit / kw_total * 100, 1) if kw_total else 0

    latencies.sort()
    p50 = round(latencies[int(len(latencies) * 0.5)], 2) if latencies else 0
    p95 = round(latencies[int(len(latencies) * 0.95)], 2) if latencies else 0
    p99 = round(latencies[int(len(latencies) * 0.99)], 2) if latencies else 0
    avg_lat = round(statistics.mean(latencies), 2) if latencies else 0
    avg_retry = round(statistics.mean(retries), 2) if retries else 0
    max_retry = max(retries) if retries else 0

    print_header("评测报告")

    print("## 综合指标\n")
    print("| 指标 | 数值 |")
    print("|------|------|")
    print(f"| 总题数 | {total} |")
    print(f"| 执行成功 | {ok_count} ({round(ok_count/total*100,1)}%) |")
    print(f"| 执行失败 | {fail_count} ({round(fail_count/total*100,1)}%) |")
    print(f"| 关键字命中率 | {kw_rate}% ({kw_hit}/{kw_total}) |")
    print(f"| P50 延迟 | {p50}s |")
    print(f"| P95 延迟 | {p95}s |")
    print(f"| P99 延迟 | {p99}s |")
    print(f"| 平均延迟 | {avg_lat}s |")
    print(f"| 平均重试次数 | {avg_retry} |")
    print(f"| 最大重试次数 | {max_retry} |")
    print(f"| 总评测耗时 | {total_time}s |")

    print_header("分类统计")
    cats = {"单表查询": "单表", "JOIN查询": "JOIN", "聚合日期": "聚合", "异常输入": "异常"}
    print("| 分类 | 题数 | 成功 | 失败 | 成功率 | 关键字 | 均延迟 | 均重试 |")
    print("|------|------|------|------|--------|--------|--------|--------|")
    for cat_name, prefix in cats.items():
        cr = [r for r in results if r["id"].startswith(prefix)]
        if not cr:
            continue
        cn = len(cr)
        co = sum(1 for r in cr if r["success"])
        cf_ = cn - co
        c_rate = round(co / cn * 100, 1) if cn else 0
        c_kw_hit = sum((r.get("kw") or {}).get("hit", 0) for r in cr)
        c_kw_tot = sum((r.get("kw") or {}).get("total", 0) for r in cr)
        c_kw = round(c_kw_hit / c_kw_tot * 100, 1) if c_kw_tot else 0
        c_lats = [r["latency_s"] for r in cr if r.get("latency_s")]
        c_avg_l = round(statistics.mean(c_lats), 2) if c_lats else 0
        c_rets = [r["retry_count"] for r in cr if r.get("retry_count") is not None]
        c_avg_r = round(statistics.mean(c_rets), 2) if c_rets else 0
        print(f"| {cat_name} | {cn} | {co} | {cf_} | {c_rate}% | {c_kw}% | {c_avg_l}s | {c_avg_r} |")

    print_header("逐题明细")
    print("| # | 题号 | 问题 | 成功 | 关键字 | 延迟 | 重试 | 备注 |")
    print("|---|------|------|------|--------|------|------|------|")
    for r in results:
        kw = r.get("kw", {})
        kw_str = f"{kw.get('hit',0)}/{kw.get('total',0)}" if kw else "N/A"
        retry = r.get("retry_count", "-")
        notes = ""
        if r.get("errors"):
            notes = r["errors"][0][:60]
        elif not r.get("finish"):
            notes = "no finish event"
        q_short = r["question"][:25]
        print(f"| {r['idx']} | {r['id']} | {q_short} | {'YES' if r['success'] else 'no'} | {kw_str} | {r.get('latency_s', '-')}s | {retry} | {notes} |")

    print()


def main():
    t0 = time.perf_counter()
    print("=" * 60)
    print("  SQLBot 30 题评测")
    print(f"  BASE={BASE_URL}  DS={DATASOURCE_ID}")
    print("=" * 60)

    token = login()
    chat_id = create_chat(token)

    results = []
    idx = 0
    for qid, question, keywords, _expected_table in TEST_QUESTIONS:
        idx += 1
        q_short = question if len(question) <= 30 else question[:27] + "..."
        print(f"\n[{idx}/30] {qid}: {q_short}")

        events = ask_question(token, chat_id, question)
        analysis = analyze_events(events)

        all_sql = " ".join(analysis["sqls"])
        kw_result = check_keywords(all_sql, keywords)

        result = {
            "idx": idx, "id": qid, "question": question,
            "success": analysis["success"], "latency_s": analysis["latency_s"],
            "retry_count": analysis["retry_count"], "finish": analysis["finish"],
            "errors": analysis["errors"], "kw": kw_result if keywords else None,
            "event_types": analysis["event_types"],
        }
        results.append(result)

        status = "OK" if analysis["success"] else "FAIL"
        print(f"  [{status}] t={analysis['latency_s']}s retry={analysis['retry_count']} "
              f"kw={kw_result.get('hit','-')}/{kw_result.get('total','-')}")

    print_report(results, t0)


if __name__ == "__main__":
    main()