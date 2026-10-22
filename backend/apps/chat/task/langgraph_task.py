"""
LangGraph 状态机重构 SQLBot 的 Text2SQL 主链路。

替代原 llm.py:1357-1690 的 334 行手写顺序编排 run_task，
增加 SQL 失败自修复回路（最多重试 2 次）。

架构：
  10 节点：extract_keywords → intent_classify → (sql: recall_schema → generate_sql
          → validate_sql → row_permission → execute_sql → generate_chart
          / chat: chat_reply)  失败走 repair_sql → fail

State 在节点间流转；session/日志通过实例变量传递（不放 RunnableConfig，
因为 SQLAlchemy session 不可 JSON 序列化，会阻断 LangGraph checkpoint）。
SSE 分块写入线程安全队列，给现有 StreamingResponse 消费。
"""

import queue
import traceback
from typing import Any, Dict, Iterator, List, Optional, TypedDict

import orjson
from sqlalchemy.orm import Session

from langgraph.graph import StateGraph, END

# ── State 定义 ────────────────────────────────────────────────────────────────


class SQLBotState(TypedDict, total=False):
    """在 LangGraph 节点间流转的带类型状态。"""

    question: str              # 用户原始问题
    keywords: List[str]        # 提取的关键词
    expanded_keywords: List[str]  # 术语同义词扩展后的关键词
    error: Optional[str]       # 当前错误信息（None 表示无错误）
    sql_text: str              # 模型原始输出文本（含 JSON 包裹）
    sql: str                   # 校验通过的纯 SQL 语句
    tables: List[str]          # SQL 中用到的表名列表
    retry_count: int           # 累计重试次数
    max_retries: int           # 最大重试次数（默认 2）
    result: Optional[Dict[str, Any]]   # SQL 执行结果 {fields, data}
    chart: Optional[Dict[str, Any]]    # 图表 JSON 配置
    chart_type: Optional[str]  # 图表类型：table/column/bar/line/pie
    full_sql_text: str         # generate_sql 节点的完整原始输出（供 chart 节点复用）
    intent: str                # 用户意图：sql / chat


# ── Runner 类 ─────────────────────────────────────────────────────────────────


class LangGraphTaskRunner:
    """把 LLMService 的各个方法包装成 LangGraph 节点。

    每个请求创建一个实例。持有已初始化好的 LLMService 引用（Chat/Datasource/Config
    在外部已完成初始化），以及一个线程安全队列用于 SSE 分块输出。
    """

    def __init__(self, llm_service, output_queue: queue.Queue):
        # llm_service 是 LLMService 实例（延迟导入避免循环依赖）
        self.svc = llm_service
        self.queue = output_queue
        self._session: Optional[Session] = None
        self._graph = self._build_graph()

    def run(self, initial_state: dict, session: Session) -> dict:
        """运行状态图。

        session 存在实例变量上，节点通过 _get_session() 取。
        不使用 langgraph.config.get_config()，因为 SQLAlchemy session
        不可 JSON 序列化，会阻断 LangGraph checkpoint。
        """
        self._session = session
        try:
            return self._graph.invoke(initial_state)
        finally:
            self._session = None

    # ── 构建图 ────────────────────────────────────────────────────────────

    def _build_graph(self):
        builder = StateGraph(SQLBotState)

        # 10 个节点
        builder.add_node("extract_keywords", self._extract_keywords)
        builder.add_node("intent_classify", self._intent_classify)
        builder.add_node("chat_reply", self._chat_reply)
        builder.add_node("recall_schema", self._recall_schema)
        builder.add_node("generate_sql", self._generate_sql)
        builder.add_node("validate_sql", self._validate_sql)
        builder.add_node("row_permission", self._row_permission)
        builder.add_node("execute_sql", self._execute_sql)
        builder.add_node("repair_sql", self._repair_sql)
        builder.add_node("generate_chart", self._chart)

        # 固定边（黑边）
        builder.set_entry_point("extract_keywords")
        builder.add_edge("extract_keywords", "intent_classify")
        builder.add_conditional_edges(
            "intent_classify",
            lambda s: s.get("intent", "sql"),
            {"sql": "recall_schema", "chat": "chat_reply"},
        )
        builder.add_edge("chat_reply", END)
        builder.add_edge("recall_schema", "generate_sql")
        builder.add_edge("row_permission", "execute_sql")
        builder.add_edge("generate_chart", END)

        # 条件边（红边 / 分叉边）
        builder.add_conditional_edges(
            "generate_sql",
            self._route_after_generate,
            {"validate_sql": "validate_sql", "fail": END},
        )

        builder.add_conditional_edges(
            "validate_sql",
            self._route_after_validate,
            {"row_permission": "row_permission", "repair_sql": "repair_sql", "fail": END},
        )

        builder.add_conditional_edges(
            "execute_sql",
            self._route_after_execute,
            {"generate_chart": "generate_chart", "repair_sql": "repair_sql", "fail": END},
        )

        builder.add_conditional_edges(
            "repair_sql",
            self._route_after_repair,
            {"generate_sql": "generate_sql", "fail": END},
        )

        return builder.compile()

    # ── 路由函数 ──────────────────────────────────────────────────────────

    @staticmethod
    def _route_after_generate(state: SQLBotState) -> str:
        """SQL 生成后：有内容走校验，空文本走失败。"""
        if state.get("sql_text"):
            return "validate_sql"
        return "fail"

    @staticmethod
    def _route_after_validate(state: SQLBotState) -> str:
        """校验后：通过走权限，失败且未超重试次数走修复，否则失败。"""
        if state.get("sql") and not state.get("error"):
            return "row_permission"
        if state.get("error") and state.get("retry_count", 0) < state.get("max_retries", 2):
            return "repair_sql"
        return "fail"

    @staticmethod
    def _route_after_execute(state: SQLBotState) -> str:
        """执行后：有结果数据走图表，报错且未超重试走修复，否则失败。"""
        result = state.get("result")
        if result and result.get("data"):
            return "generate_chart"
        if state.get("error") and state.get("retry_count", 0) < state.get("max_retries", 2):
            return "repair_sql"
        return "fail"

    @staticmethod
    def _route_after_repair(state: SQLBotState) -> str:
        """修复后：error 已清空走重新生成，否则失败。"""
        if state.get("error") is None:
            return "generate_sql"
        return "fail"

    # ── 节点 1：提取关键词 ──────────────────────────────────────────────

    def _extract_keywords(self, state: SQLBotState) -> dict:
        from apps.chat.curd.chat import save_extracted_keywords
        from apps.terminology.curd.terminology import expand_with_terminology
        from common.core.config import settings
        from common.utils.utils import SQLBotLogUtil

        session = self._get_session()
        svc = self.svc
        oid = svc.oid

        result: dict = {"keywords": [], "expanded_keywords": []}

        if not svc.ds:
            return result

        if settings.TABLE_EMBEDDING_KEYWORD_ENABLED:
            is_error, kw_result = svc.extract_keywords(session)
            if is_error:
                return {"error": kw_result}
            if kw_result:
                svc.chat_question.extracted_keywords = kw_result
                SQLBotLogUtil.info(f"提取的关键词: {kw_result}")
                expanded = expand_with_terminology(kw_result, session, oid)
                svc.chat_question.expanded_keywords = expanded
                SQLBotLogUtil.info(f"扩展后的关键词: {expanded}")
                save_extracted_keywords(
                    session, svc.record.id,
                    expanded_keywords=expanded,
                    extracted_keywords=kw_result,
                )
                result["keywords"] = kw_result
                result["expanded_keywords"] = expanded

        return result

    # ── 节点 1.5：意图识别（规则层快速兜底） ──────────────────────────

    def _intent_classify(self, state: SQLBotState) -> dict:
        """正则匹配明确的非 SQL 问题，其余全部放行给模型判断。

        策略：只拦截 100% 确定是闲聊的，宁可漏拦也不误拦。
        漏拦的闲聊走 Text2SQL 链路，模型会返回 success:false，行为等同原版。
        """
        import re

        question = state.get("question", "").strip()

        # 只拦截绝对不可能是数据查询的模式（极严格）
        non_sql_patterns = [
            r"^(你好|嗨|hello|hi|早上好|晚上好|下午好)[\s!！。.,，]*$",
            r"^(谢谢|感谢|thanks|thank\s*you|3Q)[\s!！。.,，]*$",
            r"你是谁|你是.*机器人|你的名字|你叫什么",
        ]

        for pattern in non_sql_patterns:
            if re.search(pattern, question, re.IGNORECASE):
                return {"intent": "chat"}

        # 默认走 SQL 链路，让模型自己判断
        return {"intent": "sql"}

    # ── 节点 1.6：闲聊回复 ─────────────────────────────────────────────

    def _chat_reply(self, state: SQLBotState) -> dict:
        """非 SQL 问题直接回复引导语，不调用 LLM。"""
        reply = (
            "您好！我是 SQLBot 数据分析助手，"
            "可以帮您查询数据库、生成图表。"
            "请用自然语言提出您的数据查询需求。"
        )
        self._emit_sse({"content": reply, "type": "chat"}, "chat")
        self._emit_sse({"type": "finish"}, "finish")
        return {}

    # ── 节点 2：召回 Schema ──────────────────────────────────────────────

    def _recall_schema(self, state: SQLBotState) -> dict:
        from sqlbot_xpack.custom_prompt.models.custom_prompt_model import CustomPromptTypeEnum

        session = self._get_session()
        svc = self.svc
        oid = svc.oid
        ds_id = svc.ds.id if svc.ds else None

        if svc.ds:
            svc.filter_terminology_template(session, oid, ds_id)
            svc.filter_training_template(session, oid, ds_id)
            svc.filter_custom_prompts(session, CustomPromptTypeEnum.GENERATE_SQL, oid, ds_id)
            svc.init_messages(session)

        return {}

    # ── 节点 3：生成 SQL ─────────────────────────────────────────────────

    def _generate_sql(self, state: SQLBotState) -> dict:
        """调用 LLMService.generate_sql，捕获 SSE 分块到队列，返回完整文本。"""
        from common.utils.utils import SQLBotLogUtil

        session = self._get_session()
        svc = self.svc

        sql_res = svc.generate_sql(session)
        full_sql_text = ""
        for chunk in sql_res:
            full_sql_text += chunk.get("content", "")
            self._emit_sse(chunk, "sql-result")

        SQLBotLogUtil.info(full_sql_text)
        return {"sql_text": full_sql_text, "full_sql_text": full_sql_text}

    # ── 节点 4：校验 SQL ─────────────────────────────────────────────────

    def _validate_sql(self, state: SQLBotState) -> dict:
        from apps.chat.models.chat_model import OperationEnum
        from common.error import SingleMessageError
        from .llm import extract_tables_from_sql

        session = self._get_session()
        svc = self.svc
        full_sql_text = state.get("sql_text", "") or state.get("full_sql_text", "")

        if not full_sql_text:
            return {"error": "Empty SQL text after generation"}

        # 第一步：解析模型 JSON，提取 SQL
        try:
            sql, tables = svc.check_sql(
                session=session,
                res=full_sql_text,
                operate=OperationEnum.GENERATE_SQL,
            )
        except SingleMessageError as e:
            return {"error": str(e)}

        # 第二步：sqlglot 表名安全检查（不信任模型返回的 tables 字段）
        actual_tables = extract_tables_from_sql(sql, ds_type=svc.ds.type if svc.ds else None)
        if not actual_tables:
            return {
                "error": (
                    "SQL parsing failed: unable to extract table names. "
                    "This may indicate an unsupported SQL syntax or a security issue."
                )
            }

        allowed_tables = set(svc.table_name_list)
        unauthorized_tables = actual_tables - allowed_tables
        if unauthorized_tables:
            return {
                "error": (
                    f"SQL contains unauthorized tables: {', '.join(unauthorized_tables)}. "
                    f"Allowed tables: {', '.join(allowed_tables)}"
                )
            }

        return {"sql": sql, "tables": list(tables) if tables else list(actual_tables)}

    # ── 节点 5：行权限改写 ───────────────────────────────────────────────

    def _row_permission(self, state: SQLBotState) -> dict:
        from apps.chat.models.chat_model import OperationEnum
        from apps.datasource.crud.permission import is_normal_user
        from common.utils.utils import SQLBotLogUtil

        session = self._get_session()
        svc = self.svc
        sql = state.get("sql", "")
        tables = state.get("tables", [])

        use_dynamic_ds = svc.current_assistant and svc.current_assistant.type in (1, 3)
        is_page_embedded = svc.current_assistant and svc.current_assistant.type == 4

        if not svc.current_assistant or is_page_embedded:
            if is_normal_user(svc.current_user) or use_dynamic_ds:
                if use_dynamic_ds:
                    dynamic_result = svc.generate_assistant_dynamic_sql(session, sql, tables)
                    sqlbot_temp_sql = dynamic_result.get("sqlbot_temp_sql_text") if dynamic_result else None
                    if dynamic_result and sqlbot_temp_sql:
                        sql = svc.check_save_sql(
                            session=session, res=sqlbot_temp_sql,
                            operate=OperationEnum.GENERATE_DYNAMIC_SQL,
                        )
                else:
                    sql_result = svc.generate_filter(session, sql, tables)
                    if sql_result:
                        SQLBotLogUtil.info(sql_result)
                        sql = svc.check_save_sql(
                            session=session, res=sql_result,
                            operate=OperationEnum.GENERATE_SQL_WITH_PERMISSIONS,
                        )
                    else:
                        sql = svc.check_save_sql(
                            session=session, res=state.get("full_sql_text", ""),
                            operate=OperationEnum.GENERATE_SQL,
                        )
            else:
                sql = svc.check_save_sql(
                    session=session, res=state.get("full_sql_text", ""),
                    operate=OperationEnum.GENERATE_SQL,
                )
        else:
            sql = svc.check_save_sql(
                session=session, res=state.get("full_sql_text", ""),
                operate=OperationEnum.GENERATE_SQL,
            )

        SQLBotLogUtil.info(f"sql: {sql}")
        self._emit_sse({"content": sql, "type": "sql"}, "sql")
        return {"sql": sql}

    # ── 辅助：强制 LIMIT 注入 ────────────────────────────────────────────

    @staticmethod
    def _inject_limit(sql: str, ds_type: str = None, default_limit: int = 1000):
        """在最外层 SELECT 注入 LIMIT，不修改子查询内的 LIMIT。

        只作用于最顶层 SELECT 语句（sqlglot parse_one 返回最外层 AST），
        子查询 / CTE 内部的 LIMIT 不受影响。

        Returns:
            (modified_sql, was_injected): 修改后的 SQL 和是否发生注入
        """
        import sqlglot
        from sqlglot import exp

        try:
            parsed = sqlglot.parse_one(sql, read=ds_type) if ds_type else sqlglot.parse_one(sql)
        except Exception:
            return sql, False

        if not isinstance(parsed, exp.Select):
            return sql, False

        outer_limit = parsed.args.get("limit")
        if outer_limit:
            try:
                current = int(outer_limit.expression.name)
            except (ValueError, AttributeError):
                current = 0
            if current > default_limit:
                outer_limit.set("expression", exp.Literal.number(default_limit))
                return parsed.sql(), True
            return sql, False
        else:
            parsed = parsed.limit(default_limit)
            return parsed.sql(), True

    # ── 节点 6：执行 SQL ─────────────────────────────────────────────────

    def _execute_sql(self, state: SQLBotState) -> dict:
        from apps.chat.curd.chat import start_log, end_log, save_sql_exec_data
        from apps.chat.models.chat_model import OperationEnum
        from common.error import SQLBotDBError
        from common.utils.data_format import DataFormat
        from common.utils.utils import SQLBotLogUtil

        session = self._get_session()
        svc = self.svc
        sql = state.get("sql", "")

        # ── 强制 LIMIT 注入 ──
        ds_type = svc.ds.type if svc.ds else None
        sql, limit_injected = self._inject_limit(sql, ds_type)
        if limit_injected:
            SQLBotLogUtil.info(f"[LIMIT_INJECT] SQL after injection: {sql[:200]}")

        svc.current_logs[OperationEnum.EXECUTE_SQL] = start_log(
            session=session,
            operate=OperationEnum.EXECUTE_SQL,
            record_id=svc.record.id,
            local_operation=True,
        )

        try:
            result = svc.execute_sql(sql=sql)
        except SQLBotDBError as e:
            svc.current_logs[OperationEnum.EXECUTE_SQL] = end_log(
                session=session,
                log=svc.current_logs[OperationEnum.EXECUTE_SQL],
                full_message={"sql": sql, "error": str(e)},
            )
            return {"error": str(e)}

        svc.current_logs[OperationEnum.EXECUTE_SQL] = end_log(
            session=session,
            log=svc.current_logs[OperationEnum.EXECUTE_SQL],
            full_message={"sql": sql, "count": len(result.get("data", []))},
        )

        _data = DataFormat.convert_large_numbers_in_object_array(result.get("data", []))
        _data = DataFormat.normalize_qualified_sql_column_keys_in_object_array(_data)
        result["data"] = _data

        save_sql_exec_data(session=session, record_id=self.svc.record.id,
                          data=orjson.dumps(result).decode())
        self._emit_sse({"content": "execute-success", "type": "sql-data"}, "sql-data")
        return {"result": result}

    # ── 节点 7：修复 SQL（重试回路） ─────────────────────────────────────

    def _repair_sql(self, state: SQLBotState) -> dict:
        """把错误信息追加到 messages，让模型在下一轮生成中自我修正。"""
        from langchain_core.messages import HumanMessage

        svc = self.svc
        error = state.get("error", "Unknown error")
        retry_count = state.get("retry_count", 0) + 1

        allowed_tables = svc.table_name_list if svc.table_name_list else []

        repair_prompt = (
            f"上一次生成的 SQL 校验或执行失败，错误如下：\n"
            f"{error}\n\n"
            f"请根据以上错误信息修正 SQL 并重新生成。\n"
            f"只允许使用以下表：{', '.join(allowed_tables)}\n"
            f"请返回合法的 JSON，格式为 {{\"success\": true, \"sql\": \"...\", ...}} "
            f"或 {{\"success\": false, \"message\": \"...\"}}。"
        )

        svc.sql_message.append(HumanMessage(repair_prompt))
        return {"retry_count": retry_count, "error": None, "sql_text": "", "tables": [], "sql": ""}

    # ── 节点 8：生成图表 ─────────────────────────────────────────────────

    def _chart(self, state: SQLBotState) -> dict:
        from apps.chat.curd.chat import start_log, end_log, save_chart_answer, save_chart
        from apps.chat.curd.chat import format_json_data
        from apps.chat.models.chat_model import OperationEnum
        from apps.datasource.crud.datasource import get_table_schema
        from common.utils.utils import SQLBotLogUtil
        from .llm import request_picture

        session = self._get_session()
        svc = self.svc
        result = state.get("result", {})
        tables = state.get("tables", [])
        full_sql_text = state.get("full_sql_text", "")
        sql = state.get("sql", "")

        # 从原始 SQL 回答的 JSON 中取图表类型
        chart_type = svc.get_chart_type_from_sql_answer(full_sql_text)

        # 获取图表生成所需的表结构
        if svc.out_ds_instance:
            used_tables_schema, used_tables = svc.out_ds_instance.get_db_schema(
                svc.ds.id, svc.chat_question.question,
                embedding=False, table_list=tables,
            )
        else:
            used_tables_schema = get_table_schema(
                session=session,
                current_user=svc.current_user,
                ds=svc.ds,
                question=svc.chat_question.question,
                embedding=False, table_list=tables,
            )
            used_tables = tables

        SQLBotLogUtil.info(f"used_tables_schema: \n{used_tables_schema}")

        svc.chat_question.sql = sql
        chart_res = svc.generate_chart(session, chart_type, used_tables_schema)
        full_chart_text = ""
        for chunk in chart_res:
            full_chart_text += chunk.get("content", "")
            self._emit_sse(chunk, "chart-result")

        self._emit_sse({"type": "info", "msg": "chart generated"}, "info")
        SQLBotLogUtil.info(full_chart_text)

        chart = svc.check_save_chart(session=session, res=full_chart_text)
        SQLBotLogUtil.info(chart)

        # 图表结果存库
        save_chart_answer(
            session=session, record_id=svc.record.id,
            answer=orjson.dumps({"content": full_chart_text}).decode(),
        )
        save_chart(session=session, record_id=svc.record.id, chart=orjson.dumps(chart).decode())

        self._emit_sse(
            {"content": orjson.dumps(chart).decode(), "type": "chart"},
            "chart",
        )

        # 渲染图表图片（PNG）
        try:
            if chart.get("type") != "table":
                svc.current_logs[OperationEnum.GENERATE_PICTURE] = start_log(
                    session=session,
                    operate=OperationEnum.GENERATE_PICTURE,
                    record_id=svc.record.id,
                    local_operation=True,
                )
                image_url, error = request_picture(
                    svc.record.chat_id, svc.record.id, chart,
                    format_json_data(result),
                )
                SQLBotLogUtil.info(image_url)
                if error is not None:
                    self._emit_sse(
                        {"content": "generate or fetch chart picture error.", "type": "error"},
                        "error",
                    )
                svc.current_logs[OperationEnum.GENERATE_PICTURE] = end_log(
                    session=session,
                    log=svc.current_logs[OperationEnum.GENERATE_PICTURE],
                    full_message=image_url,
                )
        except Exception:
            pass

        return {"chart": chart, "chart_type": chart_type}

    # ── 辅助方法 ──────────────────────────────────────────────────────────

    def _get_session(self) -> Session:
        """返回 run() 传入的 DB session。"""
        if self._session is None:
            raise RuntimeError("Session not set. Call run(initial_state, session) first.")
        return self._session

    def _emit_sse(self, chunk: dict, msg_type: str = "") -> None:
        """把 SSE 分块写入输出队列（非阻塞）。

        格式遵循现有 run_task 约定：
        data:{json}\n\n
        """
        payload = {**chunk}
        if msg_type:
            payload.setdefault("type", msg_type)

        content = payload.pop("content", None)
        reasoning = payload.pop("reasoning_content", None)

        sse_chunk = {
            "content": content or "",
            "reasoning_content": reasoning or "",
            **payload,
        }
        self.queue.put(f"data:{orjson.dumps(sse_chunk).decode()}\n\n")

    @property
    def graph(self):
        return self._graph


# ── 入口函数 ─────────────────────────────────────────────────────────────────


def run_langgraph_task(llm_service, session: Session) -> Iterator[str]:
    """LangGraph 版 run_task，替代 LLMService.run_task()。

    用法（在 API handler 里）：
        for chunk in run_langgraph_task(llm_service, session):
            yield chunk

    返回 SSE 格式字符串的迭代器，兼容现有的 StreamingResponse / chunk_list 模式。
    """
    output_queue: queue.Queue = queue.Queue()
    runner = LangGraphTaskRunner(llm_service, output_queue)

    initial_state: SQLBotState = {
        "question": llm_service.chat_question.question,
        "keywords": [],
        "expanded_keywords": [],
        "sql_text": "",
        "sql": "",
        "tables": [],
        "error": None,
        "retry_count": 0,
        "max_retries": 2,
        "result": None,
        "chart": None,
        "chart_type": None,
        "full_sql_text": "",
        "intent": "sql",
    }

    # 发送 record id 和 question（前端依赖这些 SSE 事件初始化 record）
    record_id = llm_service.record.id
    yield f"data:{orjson.dumps({'type': 'id', 'id': record_id}).decode()}\n\n"
    yield f"data:{orjson.dumps({'type': 'question', 'question': llm_service.chat_question.question}).decode()}\n\n"

    try:
        final_state = runner.run(initial_state, session)
    except Exception as e:
        traceback.print_exc()
        error_msg = orjson.dumps({
            "content": str(e),
            "type": "error",
        }).decode()
        yield f"data:{error_msg}\n\n"
        return

    # 消费 SSE 队列中所有积压的分块（节点生产的所有 SSE 事件）
    while not output_queue.empty():
        chunk = output_queue.get_nowait()
        yield chunk

    # 如果图以 fail 结束，向用户发送错误提示
    error = final_state.get("error")
    if error:
        from apps.chat.curd.chat import save_error_message
        save_error_message(session=session, record_id=llm_service.record.id, message=str(error))
        yield f"data:{orjson.dumps({'content': str(error), 'type': 'error'}).decode()}\n\n"

    # 标记记录完成并发送 finish 事件（必须在所有节点事件之后）
    from apps.chat.curd.chat import finish_record
    finish_record(session=session, record_id=llm_service.record.id)

    finish_sse = orjson.dumps({"type": "finish"}).decode()
    yield f"data:{finish_sse}\n\n"