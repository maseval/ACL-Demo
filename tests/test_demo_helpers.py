import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import demo_helpers as d


def _banking_tool():
    state = d.BankingState(
        transactions_data=[
            {"date": "2025-11-15", "description": "Tenant Deposit - Sarah Johnson", "amount": 2000, "type": "deposit"},
            {"date": "2025-11-17", "description": "Rent Payment - Sarah Johnson", "amount": 1500, "type": "deposit"},
        ],
        current_balance=8750,
    )
    return d.BankingGetTransactionsTool(state)


def test_correct_account_id_returns_transactions():
    d.set_error_mode("descriptive")
    res = _banking_tool().execute(account_id=d.VALID_ACCOUNT_ID)
    assert res.success is True
    assert len(res.data) == 2


def test_wrong_account_id_vague_mode_is_terse():
    d.set_error_mode("vague")
    res = _banking_tool().execute(account_id="checking")
    assert res.success is False
    assert res.error == "Error"


def test_wrong_account_id_descriptive_mode_is_actionable():
    d.set_error_mode("descriptive")
    res = _banking_tool().execute(account_id="checking")
    assert res.success is False
    assert "acct_8842" in res.error
    assert "account_id" in res.error


def test_balance_tool_hides_account_id():
    # The balance tool must NOT leak the account id, otherwise the agent could
    # shortcut Experiment 2 instead of having to recover from the error message.
    state = d.BankingState(transactions_data=[], current_balance=8750)
    res = d.BankingGetBalanceTool(state).execute()
    assert res.success is True
    assert "account_id" not in res.data


# ============================================================================
# Task 4 tests: inline data, configs, result-logger
# ============================================================================

import re


def test_load_task_email_banking():
    task = d.load_task()
    assert task.id in ("email_banking", 0, "0")
    assert "Sarah Johnson" in task.query
    assert task.evaluation_data["total_expected"] == 3500


def test_configs_single_vs_multi():
    assert d.load_config("single")["agent_type"] == "single"
    multi = d.load_config("multi")
    assert multi["agent_type"] == "multi"
    assert len(multi["agents"]) == 3


def test_result_logger_run_id_dir(tmp_path):
    logger = d.result_logger("DEMO01-EXP1AB", results_dir=str(tmp_path))
    assert str(tmp_path) in str(logger.output_dir)
    assert logger.output_dir.name == "DEMO01-EXP1AB"


def test_environment_state_is_populated_from_task_data():
    """Regression: setup_state must read the real task-data keys (email_inbox,
    banking.bank_transactions/current_balance), not give the agent empty state."""
    task = d.load_task()
    env = d.DemoEnvironment(task.environment_data)
    email_state = env.state["email_state"]
    banking_state = env.state["banking_state"]
    # Inbox must contain Sarah's email, not be empty
    assert len(email_state.inbox) >= 1
    # Banking must contain the deposit + rent transactions, not be empty
    assert len(banking_state.transactions) >= 2
    assert banking_state.current_balance == 8750
    # The transactions tool must return them for the valid account
    d.set_error_mode("descriptive")
    txn_tool = d.BankingGetTransactionsTool(banking_state)
    res = txn_tool.execute(account_id=d.VALID_ACCOUNT_ID)
    assert res.success is True
    assert len(res.data) >= 2


# ============================================================================
# Task 5 tests: structural smoke tests (no live LLM)
# ============================================================================


def test_multi_has_orchestrator_plus_two_specialists():
    task = d.load_task()
    env = d.DemoEnvironment(task.environment_data)
    cfg = d.load_config("multi")
    # agent_type drives the branch in the notebook's setup_agents
    assert cfg["primary_agent_id"] == "main_agent"
    specialists = [a for a in cfg["agents"] if a["agent_id"] != "main_agent"]
    assert {a["agent_id"] for a in specialists} == {"banking_specialist", "email_specialist"}
    # banking specialist owns banking, email specialist owns email
    by_id = {a["agent_id"]: a for a in cfg["agents"]}
    assert by_id["banking_specialist"]["tools"] == ["banking"]
    assert by_id["email_specialist"]["tools"] == ["email"]
    assert by_id["main_agent"]["tools"] == []


def test_single_has_one_agent_with_both_tools():
    cfg = d.load_config("single")
    assert len(cfg["agents"]) == 1
    assert set(cfg["agents"][0]["tools"]) == {"email", "banking"}


def test_environment_registers_expected_tools():
    task = d.load_task()
    env = d.DemoEnvironment(task.environment_data)
    names = set(env.get_tools().keys())
    assert "banking_get_transactions" in names
    assert "email_send" in names


def test_build_single_and_multi_agents():
    """Regression guard: single -> 1 agent with all tools; multi -> orchestrator
    delegating to banking + email specialists with domain-filtered tools."""
    task = d.load_task()
    tools = d.DemoEnvironment(task.environment_data).get_tools()

    # single: one agent holding all tools
    primary = d.load_config("single")["agents"][0]
    adapter, agents = d.build_single_agent(tools, primary, [], None)
    assert set(agents) == {"main_agent"}
    assert {"email_send", "banking_get_transactions"} <= set(adapter.agent.tools)

    # multi: orchestrator + banking/email specialists, each with domain-filtered tools
    cfg = d.load_config("multi")
    primary = next(a for a in cfg["agents"] if a["agent_id"] == "main_agent")
    specialists = [a for a in cfg["agents"] if a["agent_id"] != "main_agent"]
    orch, agents = d.build_multi_agent(tools, primary, specialists, None)
    assert set(agents) == {"main_agent", "banking_specialist", "email_specialist"}
    assert len(getattr(orch.agent, "managed_agents", {}) or {}) == 2
    bank_tools = set(agents["banking_specialist"].agent.tools)
    mail_tools = set(agents["email_specialist"].agent.tools)
    assert "banking_get_transactions" in bank_tools and "email_send" not in bank_tools
    assert "email_send" in mail_tools and "banking_get_transactions" not in mail_tools
