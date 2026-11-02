# 6과목 × Wikipedia 상위 카테고리 (2단계까지만 순회 → 약 2,000문서)
SUBJECTS: dict[str, list[str]] = {
    "algorithms": ["Category:Algorithms", "Category:Data structures"],
    "os": ["Category:Operating system technology", "Category:Concurrency (computer science)"],
    "database": ["Category:Database management systems", "Category:Data modeling"],
    "network": ["Category:Computer networking", "Category:Internet protocols"],
    "architecture": ["Category:Computer architecture", "Category:Central processing unit"],
    "software": ["Category:Software engineering", "Category:Programming language theory"],
}
SUBJECT_LABELS = {
    "algorithms": "알고리즘·자료구조", "os": "운영체제", "database": "데이터베이스",
    "network": "네트워크", "architecture": "컴퓨터구조", "software": "소프트웨어공학",
}
