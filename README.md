# Mini-Rust 컴파일러 최적화 (Term Project 2)

Mini-Rust 소스를 JVM class로 컴파일하는 컴파일러와 최적화 발표 자료입니다.

## 구성

| 폴더 | 내용 |
|---|---|
| `compiler/` | 최종 제출본 (#186) 소스 |
| `presentation/` | 발표 슬라이드 원본 (`deck.json`, `deck.css`, `slides/*.html`, 발표자 노트는 각 슬라이드의 `<aside>`) |

## 실행

```sh
./compiler/run.sh <source.mrs> <출력 폴더>
```

출력 폴더에 `tokens.txt`, `ast.json`, `STEM.tac`, `Main.j`, `Main.class`, `STEM.log`가 생성됩니다.

## 컴파일러 구조

- 프런트엔드: `lexer.py` → `mrs_parser.py` → `semantic.py` → `tacgen.py`
- 방식 A (컴파일 시점 평가): `evaluator.py`가 3AC를 제한 안에서 시험 실행해 출력값만 담은 Main.j 생성
- 방식 B (3AC 최적화): `optimizer.py`로 3AC를 최적화한 뒤 `jgen.py`로 Main.j 생성
- `compiler.py`: 경로 선택과 비용이 작은 쪽 저장, `krakatau_v1/`로 class 조립

## 최적화 점수

| 제출 | 총점 | 실행 시간 | 코드 크기 | 컴파일 시간 |
|---|---|---|---|---|
| #32 최초 제출 | 72.7 | 66.9 | 64.9 | 99.2 |
| #136 방식 B만 | 85.3 | 74.4 | 93.9 | 99.5 |
| #186 최종 제출 (A + B) | 91.9 | 84.6 | 98.8 | 99.7 |

## 발표 슬라이드 순서

1 cover · 2 intro · 3 pipeline · 4 insight · 5 apath · 6 bflow · 7 bfix · 8 bfunc · 9 bprog · 10 why · 11 choice · 12 cases · 13 result · 14 qa
