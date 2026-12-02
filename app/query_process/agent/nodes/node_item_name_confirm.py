import sys
import os
import json
import logging
from typing import List, Dict, Any, Optional
from langchain_core.messages import SystemMessage, HumanMessage

from app.core.load_prompt import load_prompt
from app.query_process.agent.state import QueryGraphState
from app.utils.task_utils import add_running_task, add_done_task
from app.clients.mongo_history_utils import (
    get_recent_turns,
    get_messages_between,
    get_session_summary,
    upsert_session_summary,
    save_chat_message,
    update_message_item_names,
)
from app.utils.token_utils import estimate_tokens, trim_history_to_tokens
from app.lm.lm_utils import get_llm_client
from app.lm.embedding_utils import generate_embeddings
from app.clients.milvus_utils import get_milvus_client, create_hybrid_search_requests, hybrid_search
from dotenv import load_dotenv, find_dotenv
from app.core.logger import logger

load_dotenv(find_dotenv())

# -----------------------------
# 多轮记忆配置（可用 .env 覆盖）
# -----------------------------
# 取最近多少轮对话作为上下文
HISTORY_MAX_TURNS = int(os.getenv("HISTORY_MAX_TURNS", "8"))
# 抽取/改写时历史部分最多占多少 token
EXTRACT_HISTORY_MAX_TOKENS = int(os.getenv("EXTRACT_HISTORY_MAX_TOKENS", "3000"))
# 滑出窗口的旧消息累计多少条才触发一次滚动摘要
SUMMARY_TRIGGER_MSGS = int(os.getenv("SUMMARY_TRIGGER_MSGS", "6"))
# 单次摘要最多处理多少条旧消息
SUMMARY_MAX_MSGS = int(os.getenv("SUMMARY_MAX_MSGS", "40"))
# 摘要正文最大字符数
SUMMARY_MAX_CHARS = int(os.getenv("SUMMARY_MAX_CHARS", "600"))

# 追问类问题的线索词：用于"没抽到商品名"时的兜底判断
_FOLLOWUP_HINTS = (
    "这个", "那个", "这台", "这款", "它", "那", "呢", "还有",
    "多少钱", "怎么样", "可以吗", "吗", "是不是", "有没有",
)


def _build_history_text(history: List[Dict], history_summary: str = "") -> str:
    """把历史消息 + 滚动摘要拼成给 LLM 的文本。"""
    parts = []
    if history_summary:
        parts.append(f"【更早对话摘要】{history_summary}")
    for msg in history:
        text = (msg.get("text") or "").strip()
        if not text:
            continue
        parts.append(f"{msg.get('role', 'unknown')}: {text}")
    return "\n".join(parts)


def _looks_like_followup(query: str) -> bool:
    """粗略判断当前问题是否像"接着上一轮说的追问"。"""
    q = (query or "").strip()
    if not q:
        return False
    if len(q) <= 12:
        return True
    return any(hint in q for hint in _FOLLOWUP_HINTS)


def _fallback_item_names(history: List[Dict]) -> List[str]:
    """
    兜底商品名：只看「最近一条用户消息」。

    - 上一轮有商品名 → 沿用；
    - 上一轮没有（说明那一轮是别的话题、或没确认到型号）→ 返回空，**绝不继续向前追溯**。
      否则跨话题时会把更早的型号（比如先问的手机）错误套到当前问题上。
    """
    for msg in reversed(history):
        if msg.get("role") != "user":
            continue
        names = msg.get("item_names") or []
        if isinstance(names, str):
            names = [names]
        return [n.strip() for n in names if isinstance(n, str) and n.strip()]
    return []


def _refresh_history_summary(session_id: str, history: List[Dict]) -> str:
    """
    增量刷新「滚动摘要」：把已经滑出当前窗口、且尚未被摘要的旧消息压缩成一段摘要。

    - 没有新的旧消息时直接返回已存摘要，不产生 LLM 调用；
    - 任何失败都降级为「沿用旧摘要」，不影响主流程。
    """
    if not history:
        return get_session_summary(session_id).get("summary", "")

    stored = get_session_summary(session_id)
    summary = stored.get("summary", "") or ""
    covered_ts = float(stored.get("covered_ts", 0) or 0)

    try:
        window_start_ts = float(history[0].get("ts") or 0)
    except (TypeError, ValueError):
        window_start_ts = 0.0
    if window_start_ts <= covered_ts:
        return summary

    older = get_messages_between(session_id, covered_ts, window_start_ts, limit=SUMMARY_MAX_MSGS)
    if len(older) < SUMMARY_TRIGGER_MSGS:
        return summary

    try:
        dialogue = "\n".join(
            f"{m.get('role', 'unknown')}: {(m.get('text') or '').strip()[:200]}"
            for m in older
            if (m.get("text") or "").strip()
        )
        if not dialogue:
            return summary

        prompt = load_prompt(
            "history_summary",
            old_summary=summary or "无",
            dialogue=dialogue,
        )
        response = get_llm_client().invoke(prompt)
        new_summary = (getattr(response, "content", "") or "").strip()
        if not new_summary:
            return summary

        new_summary = new_summary[:SUMMARY_MAX_CHARS]
        upsert_session_summary(session_id, new_summary, float(older[-1].get("ts") or 0))
        logger.info(f"历史摘要已更新，覆盖 {len(older)} 条旧消息，长度 {len(new_summary)} 字符")
        return new_summary
    except Exception as e:
        logger.warning(f"历史摘要刷新失败，沿用旧摘要: {e}")
        return summary


def step_3_extract_info(query: str, history: List[Dict], history_summary: str = "") -> Dict:
    """
    利用LLM从当前问题以及历史会话中提取出主要询问的商品名称item_names（可多个，JSON列表形式）
    若商品名不够明确则返回空列表，同时根据上下文重新改写问题，保证问题独立完整
    :param query: 字符串 - 用户当前原始查询问题（如："这个多少钱？"）
    :param history: 列表[字典] - 近期会话历史（已按 token 预算裁剪）
    :param history_summary: 字符串 - 更早对话的滚动摘要（可为空）
    :return: 字典 - 提取结果，格式：{"item_names": [], "rewritten_query": ""}
    """
    logger.info("Step 3: 开始提取信息 (LLM)")
    
    # 1. 初始化准备
    client = get_llm_client(json_mode=True)
    
    # 构造历史对话文本（滚动摘要 + 最近若干轮）
    history_text = _build_history_text(history, history_summary)
    
    logger.info(
        f"Step 3: 历史上下文构建完成，长度: {len(history_text)} 字符 / "
        f"约 {estimate_tokens(history_text)} tokens"
    )

    # 2. 加载提示词
    try:
        # 使用关键字参数传递，避免参数位置错误
        prompt = load_prompt("rewritten_query_and_itemnames", history_text=history_text, query=query)
        logger.debug(f"Step 3: 提示词加载成功，Prompt长度: {len(prompt)}")
    except Exception as e:
        logger.error(f"Step 3: 加载提示词失败: {e}")
        return {"item_names": [], "rewritten_query": query}

    messages = [
        SystemMessage(content="你是一个专业的客服助手，擅长理解用户意图和提取关键信息。"),
        HumanMessage(content=prompt)
    ]

    try:
        logger.info("Step 3: 正在调用 LLM 进行提取...")
        response = client.invoke(messages)
        content = response.content
        logger.debug(f"Step 3: LLM 原始响应: {content}")

        # 清理 Markdown 代码块
        if content.startswith("```json"):
            content = content.replace("```json", "").replace("```", "")
        
        result = json.loads(content)
        
        # 健壮性检查
        if "item_names" not in result:
            result["item_names"] = []
        if "rewritten_query" not in result:
            result["rewritten_query"] = query
        # 话题字段兜底：模型没输出时按"未切换话题、无主题"处理
        if "topic" not in result:
            result["topic"] = ""
        if "topic_changed" not in result:
            result["topic_changed"] = False
            
        logger.info(
            f"Step 3: 提取结果解析成功 - 商品名: {result['item_names']}, "
            f"重写问题: {result['rewritten_query']}, "
            f"主题: {result.get('topic', '')}, 话题切换: {result.get('topic_changed', False)}"
        )
        return result

    except Exception as e:
        logger.error(f"Step 3: LLM 提取或解析失败: {e}")
        return {"item_names": [], "rewritten_query": query}


def step_4_vectorize_and_query(item_names: List[str]) -> List[Dict]:
    """
    对提取的 item_names 进行向量化并在 Milvus 中进行混合搜索
    """
    logger.info(f"Step 4: 开始向量化检索，目标商品: {item_names}")
    results = []
    
    client = get_milvus_client()
    if not client:
        logger.error("Step 4: 无法连接到 Milvus")
        return results

    collection_name = os.environ.get("ITEM_NAME_COLLECTION")
    if not collection_name:
        logger.error("Step 4: 环境变量中未找到 ITEM_NAME_COLLECTION")
        return results

    try:
        logger.info("Step 4: 正在生成 Embedding (Dense + Sparse)...")
        embeddings = generate_embeddings(item_names)
        logger.info(f"Step 4: 向量生成完成，开始 Milvus 搜索 (Collection: {collection_name})")

        for i, name in enumerate(item_names):
            try:
                dense_vector = embeddings.get("dense")[i]
                sparse_vector = embeddings.get("sparse")[i]

                # 构造混合搜索请求
                reqs = create_hybrid_search_requests(
                    dense_vector=dense_vector,
                    sparse_vector=sparse_vector,
                    limit=5
                )

                # 执行混合搜索
                # 权重调整为 0.8 (Dense) / 0.2 (Sparse) 以优化评分
                search_res = hybrid_search(
                    client=client,
                    collection_name=collection_name,
                    reqs=reqs,
                    ranker_weights=(0.8, 0.2), 
                    limit=5,
                    norm_score=True,
                    output_fields=["item_name"]
                )

                matches = []
                if search_res and len(search_res) > 0:
                    for hit in search_res[0]:
                        entity = hit.get("entity") or {}
                        item_name = entity.get("item_name")
                        score = hit.get("distance")
                        
                        if item_name:
                            matches.append({
                                "item_name": item_name,
                                "score": score
                            })
                            logger.debug(f"Step 4: '{name}' 匹配项: {item_name} (Score: {score:.4f})")

                results.append({
                    "extracted_name": name,
                    "matches": matches
                })
                logger.info(f"Step 4: 商品 '{name}' 检索完成，找到 {len(matches)} 个匹配项")

            except Exception as inner_e:
                logger.error(f"Step 4: 处理商品 '{name}' 时出错: {inner_e}")
                results.append({"extracted_name": name, "matches": []})

    except Exception as e:
        logger.error(f"Step 4: 向量化或搜索过程发生全局错误: {e}")

    return results


def step_5_align_item_names(query_results: List[Dict]) -> Dict:
    """
    根据 Milvus 搜索评分，对齐商品名，生成「确认商品名」和「候选商品名」
    """
    logger.info("Step 5: 开始对齐商品名 (Score Analysis)")
    
    confirmed_item_names = []
    options = []

    for res in query_results:
        extracted_name = res.get("extracted_name", "").strip()
        matches = res.get("matches", []) or []
        
        if not matches:
            logger.info(f"Step 5: '{extracted_name}' 无匹配结果")
            continue

        # 按分数降序
        matches.sort(key=lambda x: x.get("score", 0), reverse=True)
        
        # 打印详细评分日志辅助调试
        top_matches_log = ", ".join([f"{m['item_name']}({m['score']:.3f})" for m in matches[:3]])
        logger.info(f"Step 5: '{extracted_name}' Top匹配: {top_matches_log}")

        # 筛选
        high = [m for m in matches if m.get("score", 0) > 0.85]
        mid = [m for m in matches if m.get("score", 0) >= 0.6]

        # 规则 A: 单个高置信度
        if len(high) == 1:
            confirmed_name = high[0].get("item_name")
            confirmed_item_names.append(confirmed_name)
            logger.info(f"Step 5: 规则A命中 (Single High) -> 确认: {confirmed_name}")
            continue

        # 规则 B: 多个高置信度
        if len(high) > 1:
            picked = None
            # 优先匹配同名
            if extracted_name:
                for m in high:
                    if m.get("item_name") == extracted_name:
                        picked = m
                        logger.info(f"Step 5: 规则B命中 (Exact Match in High) -> 确认: {picked.get('item_name')}")
                        break
            
            # 否则取最高分
            if not picked:
                picked = high[0]
                logger.info(f"Step 5: 规则B命中 (Highest Score) -> 确认: {picked.get('item_name')}")

            confirmed_item_names.append(picked.get("item_name"))
            continue

        # 规则 C: 无高置信度，取中置信度候选
        if len(mid) > 0:
            current_options = [m.get("item_name") for m in mid[:5]]
            options.extend(current_options)
            logger.info(f"Step 5: 规则C命中 (Mid Confidence) -> 添加候选: {current_options}")
            continue
        
        logger.info(f"Step 5: 规则D命中 (Low Confidence) -> 无匹配")

    result = {
        "confirmed_item_names": list(set(confirmed_item_names)),
        "options": list(set(options))
    }
    logger.info(f"Step 5: 对齐结果: {result}")
    return result


def step_6_check_confirmation(state: Dict, align_result: Dict, session_id: str, history: List[Dict], rewritten_query: str) -> Dict:
    """
    检查对齐结果，更新 State
    """
    logger.info("Step 6: 检查确认状态并更新 State")
    
    # 健壮性处理
    if align_result is None:
        align_result = {}

    confirmed = align_result.get("confirmed_item_names", [])
    options = align_result.get("options", [])

    # 分支 A: 有确认商品名
    if confirmed:
        logger.info(f"Step 6: [分支A] 存在确认商品名: {confirmed}")
        
        # 更新历史消息中的 item_names
        ids_to_update = []
        for msg in history:
            if not msg.get("item_names"):
                mid = msg.get("_id")
                if mid:
                    ids_to_update.append(str(mid))
        
        if ids_to_update:
            logger.info(f"Step 6: 更新 {len(ids_to_update)} 条历史消息的关联商品名")
            update_message_item_names(ids_to_update, confirmed)

        state["item_names"] = confirmed
        state["rewritten_query"] = rewritten_query
        if "answer" in state:
            del state["answer"]
        return state

    # 分支 B: 有候选商品名
    if options:
        logger.info(f"Step 6: [分支B] 存在候选商品名: {options}")
        options_str = "、".join(options[:3])
        answer = f"您是想问以下哪个产品：{options_str}？请明确一下型号。"
        state["answer"] = answer
        state["item_names"] = []
        return state

    # 分支 C: 无结果
    logger.info("Step 6: [分支C] 无确认也无候选")
    state["answer"] = "抱歉，未找到相关产品，请提供准确型号以便我为您查询。"
    state["item_names"] = []
    return state


def step_7_write_history(state: Dict, session_id: str, history: List[Dict], rewritten_query: str, message_id: str) -> Dict:
    """
    写入最终历史记录
    """
    logger.info("Step 7: 写入会话历史")
    
    # 如果有助手回答（分支 B/C），写入助手消息
    if state.get("answer"):
        logger.info("Step 7: 保存助手回答")
        save_chat_message(
            session_id=session_id,
            role="assistant",
            text=state["answer"],
            rewritten_query="",
            item_names=[]
        )

    # 更新用户消息（关联 rewrite_query 和 item_names）
    logger.info(f"Step 7: 更新用户消息 (ID: {message_id})")
    save_chat_message(
        session_id=session_id,
        role="user",
        text=state["original_query"],
        rewritten_query=rewritten_query,
        item_names=state.get("item_names", []),
        message_id=message_id
    )

    return state


def node_item_name_confirm(state: QueryGraphState) -> QueryGraphState:
    """
    主节点函数：商品名称确认流程
    """
    logger.info(">>> node_item_name_confirm: 开始处理")
    
    session_id = state["session_id"]
    original_query = state.get("original_query", "")
    is_stream = state.get("is_stream", False)

    # 标记任务开始
    add_running_task(session_id, "node_item_name_confirm", is_stream)

    # 1. 获取历史记录：按「轮次」取最近 N 轮，再用 token 预算裁剪
    raw_history = get_recent_turns(session_id, max_turns=HISTORY_MAX_TURNS)
    # 1.1 刷新滚动摘要（把已经滑出窗口的旧消息压缩掉）
    history_summary = _refresh_history_summary(session_id, raw_history)
    # 1.2 按 token 预算裁剪，保证抽取提示词不会因为长回答而爆掉
    history = trim_history_to_tokens(raw_history, EXTRACT_HISTORY_MAX_TOKENS)
    logger.info(
        f"Node: 获取到 {len(raw_history)} 条历史消息，按预算保留 {len(history)} 条，"
        f"滚动摘要 {len(history_summary)} 字符"
    )

    # 2. 保存用户当前消息 (初始保存，后续 step 7 会更新)
    message_id = save_chat_message(session_id, "user", original_query, "", state.get("item_names", []))
    logger.debug(f"Node: 用户消息已初始保存, ID: {message_id}")

    # 3. 提取信息
    extract_res = step_3_extract_info(original_query, history, history_summary)
    item_names = extract_res.get("item_names", [])
    rewritten_query = extract_res.get("rewritten_query", original_query)
    topic = (extract_res.get("topic") or "").strip()
    topic_changed = bool(extract_res.get("topic_changed", False))
    item_names_source = "llm"

    # 3.1 兜底：仅在「像追问」且「没有换话题」时，才沿紧邻的上一轮取商品名
    if not item_names and _looks_like_followup(original_query) and not topic_changed:
        fallback_names = _fallback_item_names(history)
        if fallback_names:
            item_names = fallback_names
            item_names_source = "history_fallback"
            logger.info(f"Node: 未抽取到商品名，按上一轮上下文兜底 -> {item_names}（topic={topic}）")
    elif not item_names and topic_changed:
        logger.info(f"Node: 检测到话题切换（topic={topic}），不沿用上一轮商品名")
    state["item_names_source"] = item_names_source
    state["topic"] = topic
    
    # 更新 State 中的 rewrite_query
    state["rewritten_query"] = rewritten_query

    align_result = {}

    # 4. & 5. 如果有提取到商品名，进行搜索和对齐
    if len(item_names) > 0:
        query_results = step_4_vectorize_and_query(item_names)
        align_result = step_5_align_item_names(query_results)
    else:
        logger.info("Node: 未提取到商品名，跳过向量检索")

    # 6. 检查确认状态
    state = step_6_check_confirmation(state, align_result, session_id, history, rewritten_query)

    # 7. 写入最终历史
    final_state = step_7_write_history(state, session_id, history, rewritten_query, message_id)

    # 将 history / 摘要存入 state，供后续节点（如 node_answer_output）使用
    final_state["history"] = history
    final_state["history_summary"] = history_summary

    # 标记任务完成
    add_done_task(session_id, "node_item_name_confirm", is_stream)
    
    logger.info(f"Node: 处理结束, Final State Item Names: {final_state.get('item_names')}")
    return final_state


if __name__ == "__main__":
    # 测试代码块
    print("\n" + "="*50)
    print(">>> 启动 node_item_name_confirm 本地测试")
    print("="*50)
    
    # 模拟输入状态
    mock_state = {
        "session_id": "test_debug_session_001",
        "original_query": "HAK 180 烫金机多少钱？",  # 针对用户提到的具体 case
        "is_stream": False,
        "item_names": []
    }

    try:
        # 运行节点
        result = node_item_name_confirm(mock_state)
        
        print("\n" + "="*50)
        print(">>> 测试结果摘要:")
        print(f"Rewritten Query: {result.get('rewritten_query')}")
        print(f"Item Names: {result.get('item_names')}")
        print(f"Answer: {result.get('answer')}")
        print("="*50)

    except Exception as e:
        logger.exception(f"测试运行期间发生未捕获异常: {e}")
