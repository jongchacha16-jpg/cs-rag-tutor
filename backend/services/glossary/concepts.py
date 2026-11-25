"""CS 개념 시드 목록 — 영문 위키피디아 정규 제목.

왜 카테고리 순회를 쓰지 않고 손으로 고른 목록을 쓰는가 (2026-11-13 실측):

1. `Category:Algorithms` depth 2 는 2,542건이지만 `Stack (abstract data type)`,
   `Queue (abstract data type)`, `Binary search tree`, `Heapsort` 가 **도달 불가**다.
   이들은 더 깊은 하위 카테고리에 있어서 depth 를 올려야 하는데, depth 3 은 후보가
   폭발하고 아래 2번을 더 악화시킨다.
2. 카테고리 순회는 주제적으로 오염된다. 실제로 들어온 것들:
   `2010 flash crash`, `Andy Lomas`(예술가), `Aromaticity (cheminformatics)`,
   `2020 United Kingdom school exam grading controversy`. CS 학습자가 묻지 않는 문서다.
3. 이 목록은 세 곳에 동시에 쓰인다 — 크롤 시드, 용어사전 키 집합, 평가셋 범위.
   "코퍼스에 있는 개념"과 "평가 대상 개념"이 같아야 평가 수치가 해석 가능하다.

제목은 **정규 제목**이어야 한다. `Deadlock` 은 영문 위키에서 동음이의 페이지이고
CS 문서는 `Deadlock (computer science)` 다. 이 오류는 builder 의 왕복 검사와
본문 길이 검사가 잡는다 (services/glossary/builder.py).
"""

CONCEPTS: dict[str, list[str]] = {
    "algorithms": [
        # 정렬
        "Quicksort", "Merge sort", "Heapsort", "Insertion sort", "Bubble sort",
        "Selection sort", "Radix sort", "Counting sort", "Sorting algorithm",
        # 탐색·자료구조
        "Binary search", "Linear search", "Hash table", "Hash function",
        "Linked list", "Array (data structure)", "Dynamic array",
        "Stack (abstract data type)", "Queue (abstract data type)", "Deque",
        "Priority queue", "Heap (data structure)", "Binary heap",
        "Binary search tree", "AVL tree", "Red–black tree", "B-tree", "Trie",
        "Tree (abstract data type)", "Binary tree", "Graph (abstract data type)",
        "Set (abstract data type)", "Associative array",
        # 그래프·알고리즘 기법
        "Depth-first search", "Breadth-first search", "Dijkstra's algorithm",
        "Bellman–Ford algorithm", "Floyd–Warshall algorithm", "A* search algorithm",
        "Kruskal's algorithm", "Prim's algorithm", "Minimum spanning tree",
        "Topological sorting", "Shortest path problem", "Union-find",
        "Dynamic programming", "Greedy algorithm", "Divide-and-conquer algorithm",
        "Backtracking", "Recursion (computer science)", "Memoization",
        # 복잡도
        "Big O notation", "Time complexity", "Space complexity",
        "NP-completeness", "P versus NP problem", "Amortized analysis",
    ],
    "os": [
        "Operating system", "Process (computing)", "Thread (computing)",
        "Context switch", "Scheduling (computing)", "Round-robin scheduling",
        "Deadlock (computer science)", "Mutual exclusion", "Race condition",
        "Critical section", "Semaphore (programming)", "Lock (computer science)",
        "Monitor (synchronization)", "Inter-process communication",
        "Virtual memory", "Memory paging", "Page replacement algorithm",
        "Translation lookaside buffer", "Memory segmentation", "Thrashing (computer science)",
        "File system", "Inode", "System call", "Kernel (operating system)",
        "Interrupt", "Fragmentation (computing)", "Memory management",
        "Copy-on-write", "Zombie process", "Fork (system call)",
    ],
    "database": [
        "Database", "Relational database", "Relational model", "SQL",
        "Database normalization", "First normal form", "Second normal form",
        "Third normal form", "Boyce–Codd normal form", "Functional dependency",
        "Database transaction", "ACID", "Isolation (database systems)",
        "Two-phase locking", "Multiversion concurrency control",
        "Serializability", "Database index", "Query optimization",
        "Join (SQL)", "Primary key", "Foreign key", "View (SQL)",
        "Stored procedure", "Database trigger", "NoSQL", "Sharding",
        "Database replication", "CAP theorem", "Data warehouse", "OLAP",
    ],
    "network": [
        "Computer network", "OSI model", "Internet protocol suite",
        "Transmission Control Protocol", "User Datagram Protocol",
        "Internet Protocol", "IPv4", "IPv6", "Subnetwork", "Routing",
        "Router (computing)", "Network switch", "Address Resolution Protocol",
        "Domain Name System", "Dynamic Host Configuration Protocol",
        "Hypertext Transfer Protocol", "HTTP/2", "Transport Layer Security",
        "Public-key cryptography", "Network address translation",
        "Ethernet", "MAC address", "Network socket", "Port (computer networking)",
        "Load balancing (computing)", "Content delivery network",
        "Firewall (computing)", "Proxy server", "WebSocket", "Three-way handshake",
    ],
    "architecture": [
        "Computer architecture", "Central processing unit", "Instruction set architecture",
        "Reduced instruction set computer", "Complex instruction set computer",
        "Instruction pipelining", "Hazard (computer architecture)",
        "Branch predictor", "Out-of-order execution", "Superscalar processor",
        "CPU cache", "Cache coherence", "Cache replacement policies",
        "Memory hierarchy", "Random-access memory", "Dynamic random-access memory",
        "Static random-access memory", "Von Neumann architecture",
        "Harvard architecture", "Arithmetic logic unit", "Control unit",
        "Register (computer)", "Direct memory access", "Bus (computing)",
        "Endianness", "Floating-point arithmetic", "Two's complement",
        "Parallel computing", "Amdahl's law", "Multi-core processor",
    ],
    "software": [
        "Software engineering", "Software development process", "Agile software development",
        "Scrum (software development)", "Waterfall model", "Unified Modeling Language",
        "Design Patterns", "Singleton pattern", "Factory method pattern",
        "Observer pattern", "Strategy pattern", "SOLID",
        "Dependency injection", "Object-oriented programming", "Inheritance (object-oriented programming)",
        "Polymorphism (computer science)", "Encapsulation (computer programming)",
        "Abstraction (computer science)", "Functional programming", "Immutable object",
        "Unit testing", "Test-driven development", "Integration testing",
        "Code refactoring", "Technical debt", "Version control",
        "Continuous integration", "Continuous delivery", "Microservices",
        "Representational state transfer",
    ],
}

ALL: list[str] = [t for v in CONCEPTS.values() for t in v]


def subject_of(title: str) -> str | None:
    for s, ts in CONCEPTS.items():
        if title in ts:
            return s
    return None
