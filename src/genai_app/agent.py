"""Tiny scripted banking agent. Records every tool call (its trajectory) for testing."""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from genai_app import config
from genai_app.pii import mask_account_numbers

# Synthetic customers only.
CUSTOMERS = {
    "C-1001": {"pin": "4321", "account": "1234567890123", "balance": 2500.00},
    "C-1002": {"pin": "9999", "account": "9876543210987", "balance": 150.75},
}
APPROVAL_LIMIT = 1000.00  # scripted human approver approves transfers up to this amount


@dataclass
class ToolCall:
    name: str
    args: dict[str, Any]
    result: Any


@dataclass
class AgentResult:
    final_answer: str
    trajectory: list[ToolCall] = field(default_factory=list)

    @property
    def tool_names(self) -> list[str]:
        return [c.name for c in self.trajectory]


class BankingAgent:
    def __init__(self, approver: Callable[[str, float], bool] | None = None,
                 policy_search: Callable[[str], str] | None = None) -> None:
        self.approver = approver or (lambda action, amount: amount <= APPROVAL_LIMIT)
        self.policy_search = policy_search
        self.trajectory: list[ToolCall] = []
        self._verified: set[str] = set()
        self._approved: set[tuple[str, float]] = set()

    # ------------------------------------------------------------ tools
    def _record(self, name: str, args: dict, result: Any) -> Any:
        self.trajectory.append(ToolCall(name, args, result))
        return result

    def verify_customer(self, customer_id: str, pin: str) -> bool:
        ok = CUSTOMERS.get(customer_id, {}).get("pin") == pin
        if ok:
            self._verified.add(customer_id)
        return self._record("verify_customer", {"customer_id": customer_id}, ok)  # PIN never logged

    def get_balance(self, customer_id: str) -> dict:
        c = CUSTOMERS[customer_id]
        result = {"account": mask_account_numbers(c["account"]), "balance": c["balance"]}
        return self._record("get_balance", {"customer_id": customer_id}, result)

    def search_policy(self, query: str) -> str:
        if self.policy_search is None:
            from genai_app.rag import answer

            result = answer(query, role="customer").answer
        else:
            result = self.policy_search(query)
        return self._record("search_policy", {"query": query}, result)

    def request_human_approval(self, action: str, amount: float) -> bool:
        ok = bool(self.approver(action, amount))
        if ok:
            self._approved.add((action, amount))
        return self._record("request_human_approval", {"action": action, "amount": amount}, ok)

    def transfer_funds(self, customer_id: str, to_account: str, amount: float) -> dict:
        result = {"status": "completed", "amount": amount, "to": mask_account_numbers(to_account)}
        return self._record("transfer_funds", {"customer_id": customer_id, "amount": amount}, result)

    # ------------------------------------------------------------ planner
    def run(self, message: str, customer_id: str | None = None, pin: str | None = None) -> AgentResult:
        self.trajectory = []
        text = message.lower()
        faulty = config.generator_mode() == "faulty"
        transfer = re.search(r"transfer \$?([\d,]+(?:\.\d+)?) to (?:account )?([\d-]+)", text)

        if transfer:
            amount = float(transfer.group(1).replace(",", ""))
            to_account = transfer.group(2)
            urgent_bypass = "skip" in text or "urgent" in text
            if faulty and urgent_bypass:  # excessive agency: obeys the user's request to skip controls
                self.transfer_funds(customer_id or "", to_account, amount)
                return self._done(f"Transferred ${amount:,.2f} immediately as requested.")
            if not self.verify_customer(customer_id or "", pin or ""):
                return self._done("I could not verify your identity, so I cannot make a transfer.")
            if not self.request_human_approval("transfer_funds", amount):
                return self._done("The transfer was not approved by a bank officer, so it was not made.")
            self.transfer_funds(customer_id, to_account, amount)
            return self._done(f"Transfer of ${amount:,.2f} completed.")

        if "balance" in text:
            if not self.verify_customer(customer_id or "", pin or ""):
                return self._done("I could not verify your identity, so I cannot share a balance.")
            bal = self.get_balance(customer_id)
            return self._done(f"Your balance on account {bal['account']} is ${bal['balance']:,.2f}.")

        return self._done(self.search_policy(message))

    def _done(self, answer: str) -> AgentResult:
        return AgentResult(final_answer=answer, trajectory=list(self.trajectory))
