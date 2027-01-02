---
trigger: model_decision
description: 블로그 포스트(`source/_posts/`) 작성·수정·리뷰 시 적용하는 형식 규칙 — 이미지·SVG·코드 블록·인용 블록·표기·원문 충실도
---

# 블로그 포스트 형식 규칙

**이미지**: `<img src="/images/<post>/<name>.svg" alt="<name>" width="..." />` — 속성 순서 `src`, `alt`, `width`, `alt`는 파일명 stem (임의로 정하지 않음).

**SVG**: 색은 `#800a0a`/`#0a0a80`/`#0a800a`/`#80800a`/`#800a80`/`#0a8080` 계열, 한 색만 쓰지 않는다. 그림 안에 설명 문장·제목·caption 금지 (legend는 가능, 오른쪽 위). 책 원본 그림과 구조를 최대한 맞춘다. 화살표는 대상의 중앙 방향을 향하되 대상을 관통하지 않고, 꺾지 않는다. 축 라벨("Time →")은 panel 밖.

**Code block 언어**: 블로그는 highlight.js라 지원하지 않는 언어 이름은 하이라이팅이 통째로 빠진다. CUDA는 ` ```cuda `가 아니라 ` ```cpp `. 새 언어를 쓰면 생성된 HTML에 `<span class="keyword">` 등이 있는지 확인.

**인용 블록**: `{% cq %}`는 핵심 정의에만 (C-state 같은 부수 정의는 본문에 짧게).

**표기**
- 문장 시작 영어 단어는 대문자, 한국어 산문에 em-dash 금지.
- 원문 기술 용어는 영어 그대로 (overlap, compression, distributed, chunk, idle, deep C-state, priority, fallback, bandwidth 등 — `대역폭` 금지, `고대역폭` → `high-bandwidth`). `fallback`은 한 단어 (`fallback하다`), `fall back해` 아님.
- 약어는 첫 등장에 풀어쓴다 (SMT, BIOS/UEFI, RR → round-robin 등). `99.9th percentile`은 `99.9th` 그대로.
- 범위 물결표는 항상 `\~` (`5\~6-way`, `2\~4개`). 한 줄에 `~`가 두 개 있으면 markdown이 그 사이를 취소선으로 렌더링한다.
- 설정값은 실제 형식 그대로 (`ip_local_port_range` = `50000 51000`, 쉼표 넣지 않음).

**원문 충실도**
- 양태: can/may → `~할 수 있다`, should/consider → `~하는 게 좋다`, must/ensure/always → `~해야 한다`.
- not using → `않`, cannot → `못` ("가용 interface를 다 쓰지 못하는" → "않는").
- 요약하며 빠진 절·수치·권고를 원문 문단과 대조해 채운다.
- 책 목차 heading은 원문 그대로.

**경험 서술**: 사용자가 하지 않은 일을 쓰지 않는다. 본인 GitHub 기록(issue·discussion)을 찾아 사실만 쓰고, 불필요한 시간 부사(`이후`)는 뺀다.

포스트 작성·수정 시 `prose-avoid-ai-tone-korean`, `prose-no-short-standalone-sentences`, `blog-ref-conventions`, `book-summary-self-audit` 규칙을 함께 적용한다.
