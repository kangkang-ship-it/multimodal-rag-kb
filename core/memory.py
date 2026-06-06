"""
对话记忆管理 — 基于会话的内存管理，支持短期窗口和长期摘要。
每个会话独立隔离，支持持久化恢复。
"""

from __future__ import annotations

import json
import os
from datetime import datetime
from pathlib import Path
from typing import Any


class ConversationMemory:
    """会话级别的对话记忆。

    - 短期: 保留最近 N 轮对话（窗口模式）
    - 管理: 会话创建、历史获取、清空、摘要
    """

    def __init__(
        self,
        max_turns: int = 10,
        persist_dir: str | None = None,
    ):
        self.max_turns = max_turns
        self.persist_dir = persist_dir
        self._sessions: dict[str, list[dict[str, str]]] = {}
        self._created_at: dict[str, str] = {}

    def get_history(self, session_id: str) -> list[dict[str, str]]:
        """获取指定会话的对话历史。"""
        if session_id not in self._sessions:
            self._load_session(session_id)
        return self._sessions.get(session_id, [])

    def add_turn(self, session_id: str, user_message: str, assistant_message: str) -> None:
        """添加一轮对话。

        Args:
            session_id: 会话 ID。
            user_message: 用户消息。
            assistant_message: 助手回答。
        """
        if session_id not in self._sessions:
            self._sessions[session_id] = []
            self._created_at[session_id] = datetime.now().isoformat()

        history = self._sessions[session_id]
        history.append({"role": "user", "content": user_message})
        history.append({"role": "assistant", "content": assistant_message})

        # 窗口裁剪：保留最近 N 轮
        if len(history) > self.max_turns * 2:
            self._sessions[session_id] = history[-(self.max_turns * 2):]

        # 自动持久化
        self._save_session(session_id)

    def clear(self, session_id: str) -> None:
        """清空指定会话的历史。"""
        self._sessions.pop(session_id, None)
        self._created_at.pop(session_id, None)
        if self.persist_dir:
            path = self._session_path(session_id)
            if path.exists():
                path.unlink()

    def list_sessions(self) -> list[dict[str, Any]]:
        """列出所有会话。"""
        sessions = []
        for sid, history in self._sessions.items():
            sessions.append({
                "session_id": sid,
                "turns": len(history) // 2,
                "created_at": self._created_at.get(sid, ""),
                "last_message": history[-1]["content"][:100] if history else "",
            })
        sessions.sort(key=lambda s: s["created_at"], reverse=True)
        return sessions

    def get_summary(self, session_id: str, llm=None) -> str:
        """生成对话摘要（用于长期记忆）。

        Args:
            session_id: 会话 ID。
            llm: LLM 实例。如不提供，返回简单拼接。

        Returns:
            摘要文本。
        """
        history = self.get_history(session_id)
        if not history:
            return ""

        if llm is None:
            # 简单拼接
            return "\n".join(
                f"{'用户' if t['role'] == 'user' else '助手'}: {t['content'][:200]}"
                for t in history[-6:]
            )

        # 使用 LLM 生成摘要
        history_text = "\n".join(
            f"{t['role']}: {t['content']}" for t in history
        )
        summary_prompt = f"请用 2-3 句话总结以下对话的要点:\n\n{history_text}\n\n摘要:"
        try:
            from .generator import GeneratorFactory
            llm_instance = llm or GeneratorFactory.create_default()
            response = llm_instance.invoke(summary_prompt)
            return response.content if hasattr(response, "content") else str(response)
        except Exception:
            return f"对话共 {len(history) // 2} 轮，最后消息: {history[-1]['content'][:200]}"

    def get_context_for_rag(self, session_id: str) -> str:
        """获取适合注入 RAG Prompt 的对话历史文本。"""
        history = self.get_history(session_id)
        if not history:
            return "（无对话历史）"
        recent = history[-(self.max_turns * 2):]
        lines = []
        for turn in recent:
            role = "用户" if turn["role"] == "user" else "助手"
            content = turn["content"]
            if len(content) > 500:
                content = content[:500] + "..."
            lines.append(f"**{role}**: {content}")
        return "\n".join(lines)

    # ---- 持久化 ----

    def _session_path(self, session_id: str) -> Path:
        clean_id = "".join(c for c in session_id if c.isalnum() or c in "-_")
        return Path(self.persist_dir or ".") / f"session_{clean_id}.json"

    def _save_session(self, session_id: str) -> None:
        if not self.persist_dir:
            return
        path = self._session_path(session_id)
        os.makedirs(path.parent, exist_ok=True)
        data = {
            "session_id": session_id,
            "created_at": self._created_at.get(session_id, ""),
            "history": self._sessions.get(session_id, []),
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

    def _load_session(self, session_id: str) -> bool:
        if not self.persist_dir:
            return False
        path = self._session_path(session_id)
        if not path.exists():
            return False
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            self._sessions[session_id] = data.get("history", [])
            self._created_at[session_id] = data.get("created_at", "")
            return True
        except Exception:
            return False
