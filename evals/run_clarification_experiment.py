"""Run the isolated, specification-first clarification experiment."""
from pathlib import Path
import os
import sys
from typing import Literal
from pydantic import BaseModel
from code_mentor.llm import DiagnosisOutput, OpenAIMentor
from evals.check_qwen_access import read_key, BASE_URL, MODEL
from evals.run_solution_analysis import main as run_eval
from unittest.mock import patch

class SpecificationReview(BaseModel):
    affected_requirement: str
    quote_from_problem: str
    input_where_it_matters: str
    candidate_answers: str
    decision: Literal["ask", "proceed"]
    question: str

instruction = (
    "Ты проверяешь полноту формулировки задачи перед проверкой решения. Твоя задача — "
    "спросить о правилах, которые автор не указал и которые меняют ожидаемый вывод. "
    "Не оценивай технические ошибки и не исправляй код. Ограничь проверку центральным правилом задачи: "
    "условием допуска, способом округления, определением различимости, отношением пересечения или аналогичной операцией. "
    "Если центральное правило явно определено, сразу выбери proceed. Не продолжай искать вторичные "
    "вопросы о формате, пустом входе или символах, которые исключены условием. "
    "При поиске неоднозначности рассматривай только вход, допустимый при обеих трактовках. Найди требование с самым "
    "сильным влиянием на вердикт. Затем процитируй обязательное правило из условия в quote_from_problem. "
    "Если правило не написано, оставь quote_from_problem пустым. "
    "Слова «по возрасту» не задают ни порог, ни его включённость. "
    "Слова «округлить до целого» не задают выбор между равноудалёнными целыми. "
    "Слово «различные» само по себе не задаёт нормализацию текста. "
    "Слово «пересекаются» без определения включённости границ не задаёт ответ при касании. "
    "Это общие проверки: используй только те, которые имеют смысл для предъявленного условия. "
    "Если правило задано явно, поставь proceed и оставь question пустым. "
    "Если правило не задано и две трактовки дают разные ответы для одного допустимого входа, "
    "укажи этот вход и оба ответа, выбери ask и задай один вопрос обо всех недостающих частях этого правила. "
    "Поведение Python, популярное соглашение и выбор автора решения не являются требованиями задачи."
)
EVAL_DIR = Path(__file__).parent
BASE_PROMPT = (EVAL_DIR / "diagnosis_prompt_v2.txt").read_text(encoding="utf-8").strip()
def diagnose_with_spec_review(self,payload):
    # This first request judges the task statement independently of the submitted implementation.
    check=self._ask(SpecificationReview,instruction,{"problem":payload["problem"]})
    if check.decision=="ask" and check.question.strip():
        evidence=f"{check.affected_requirement}. Вход: {check.input_where_it_matters}. Варианты: {check.candidate_answers}."
        return DiagnosisOutput(data_sufficient=False,clarification_question=check.question,
            needs_execution=False,hypothesis="",issue_key="missing_requirement",
            concept="requirements",evidence=evidence)
    return self._ask(DiagnosisOutput, BASE_PROMPT, payload)


def main() -> int:
    key = read_key()
    settings = {
        "OPENAI_API_KEY": key,
        "OPENAI_API_BASE": BASE_URL,
        "OPENAI_BASE_URL": BASE_URL,
        "OPENAI_MODEL": MODEL,
        "OPENAI_MAX_TOKENS": "4096",
        "LANGSMITH_TRACING": "false",
        "LANGCHAIN_TRACING_V2": "false",
    }
    args = [sys.argv[0], "--dataset", str(EVAL_DIR / "clarification_cases.jsonl"), *sys.argv[1:]]
    with patch.dict(os.environ, settings), patch.object(sys, "argv", args), patch.object(
        OpenAIMentor, "diagnose", diagnose_with_spec_review
    ):
        return run_eval()


if __name__ == "__main__":
    raise SystemExit(main())
