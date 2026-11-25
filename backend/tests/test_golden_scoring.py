"""골든셋 채점 로직 회귀 테스트.

구 골든셋의 `must_include` 문자열 완전일치는 **정답을 오답으로 만들었다.**
실측(2026-11-13): 답변이 `O(n²)` 로 맞게 썼는데 `"n^2"` 일치를 요구해 실패로 셌고,
그래서 3/6 이라는 수치가 생성 품질을 전혀 나타내지 못했다. 여기서 고정한다.
"""
import importlib.util
import pathlib

import pytest

_spec = importlib.util.spec_from_file_location(
    "golden_eval", pathlib.Path(__file__).resolve().parents[1] / "eval" / "run_eval.py")
golden = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(golden)

norm, covered = golden.norm, golden.covered


@pytest.mark.parametrize("a,b", [
    ("O(n²)", "O(n^2)"),        # 유니코드 상첨자 ↔ 캐럿 표기 — 구 채점기가 놓친 바로 그 케이스
    ("O(n²)", "o(n2)"),
    ("상호 배제", "상호배제"),      # 한국어 띄어쓰기
    ("Hash Table", "hash table"),
    ("순환 대기", "순환대기"),
])
def test_정규화가_같은_뜻의_다른_표기를_같게_만든다(a, b):
    assert norm(a) == norm(b)


def test_상첨자_답변이_캐럿_표기_기대값에_매칭된다():
    """회귀: 이 한 줄이 구 골든셋에서 퀵정렬 항목을 오답으로 만들었다."""
    answer = "퀵정렬의 최악 시간복잡도는 O(n²)이며, 피벗이 편향될 때 발생합니다."
    n, missing = covered(answer, [["O(n^2)", "n^2", "n²"], ["피벗", "pivot"]])
    assert missing == [] and n == 2


def test_그룹_안에서는_하나만_맞으면_충족이다():
    """허용 표기를 열거하는 이유 — 모델이 어느 표기를 쓸지 고정할 수 없다."""
    n, missing = covered("메모이제이션으로 중복 계산을 피합니다.",
                         [["동적 계획법", "dynamic programming", "메모이제이션"]])
    assert n == 1 and missing == []


def test_그룹이_하나도_안_맞으면_누락으로_보고된다():
    """누락을 수치로만 남기면 무엇이 빠졌는지 알 수 없다 — 그룹을 그대로 돌려준다."""
    n, missing = covered("정렬 알고리즘입니다.",
                         [["피벗", "pivot"], ["O(n^2)", "n²"]])
    assert n == 0
    assert missing == [["피벗", "pivot"], ["O(n^2)", "n²"]]


def test_부분_충족이_그룹_수로_드러난다():
    """전부/전무가 아니라 부분점수가 있어야 비결정성에 수치가 덜 흔들린다."""
    n, missing = covered("상호 배제와 순환 대기가 필요합니다.",
                         [["상호배제"], ["순환대기"], ["비선점"], ["점유"]])
    assert n == 2
    assert missing == [["비선점"], ["점유"]]


def test_음차_금지어는_정규화_후에도_검출된다():
    """`forbid` 는 음차 생성 회귀를 잡는다 — 띄어쓰기로 빠져나가지 못해야 한다."""
    answer = "커맨피디티 미스(준비 미스)는 용량이 부족할 때 발생합니다."
    assert norm("커맨피디티") in norm(answer)
    assert norm("커맨 피디티") in norm(answer)      # 공백 변형도 잡힌다
