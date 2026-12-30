---
trigger: always_on
description: 블로그 포스트 refctl 인용(ref) 규칙 — 번호·위치·출처 선택·URL
---

# 블로그 refctl 인용(ref) 규칙

refctl markup `$\_[$[$\_{N}$](url)$\_]$`, 복수는 `$\_[$[$\_{a}$](u1)$\_,$[$\_{b}$](u2)$\_]$`. 목록은 `N. [Source: Title](url) <!-- 10hex -->`, 검증은 `python3 source/python/refctl.py val <slug>`.

**번호·재인용**
- 본문 첫 등장 순서로 번호. 첫 등장 문장에 붙이고, 이후 다른 절에서 다시 언급하면 같은 번호로 재인용 (절 도입부에서도 재인용).
- 한 괄호 안에서는 GitHub ref가 먼저, 그다음 오름차순.

**위치**
- 명사 바로 뒤·조사 앞 (`perftest [R]를`), 또는 문장 끝 마침표 앞 (`…일으킨다 [R].`).
- 어근+하다 동사는 어근과 `하다` 사이: `TCP socket으로 fallback [R]해`.
- 연결어미 뒤 금지: `드러나는데 [R],`, `권장하듯 [R]`, `원인을 보면 [R],` → 명사 뒤로.
- forum 글·issue처럼 문장 전체의 근거인 사례는 단어가 아니라 **문장 끝**에 (`…성능 저하를 일으킨다 [R].` — allocation lifetime forum 글).
- 책이 링크를 건 anchor 단어를 우선 기준으로 삼는다 (`fall back` → nccl-tests#281, `guidance` → NCCL env 문서를 "NVIDIA 지침 [R]상"에).

**출처 선택**
- `pdftotext`는 PDF 링크를 버린다 → pypdf `/Annots`로 oreil.ly 링크와 anchor를 뽑아 최종 URL로 풀고 전부 대조. 책의 Wikipedia·forum·GitHub issue 링크도 "가벼운 것"으로 빼지 말고 모두 넣는다.
- 책이 링크를 안 걸었어도 같은 문장의 다른 도구에 ref가 있으면 나머지(InfiniBand counter, `monitored_barrier`, `nvidia_peermem`, Quantum-2)도 붙인다.
- ref 문서의 절 제목·내용이 본문 용어와 정확히 맞아야 한다 — "RDMA Counters" 절은 InfiniBand counter의 ref가 아니다 (→ NCCL Networking Troubleshooting의 InfiniBand "Port error counters"). 붙이기 전에 페이지를 받아 해당 용어가 실제로 있는지 확인.
- 사용자 본인 경험 링크(vLLM Discussion #11353, Issue #27249)는 Introduction에 refctl이 아닌 inline 링크로.

**URL**: 항상 redirect 끝의 최종 URL (`curl -sL -w '%{url_effective}'`). 404면 현재 위치를 찾아 교체. 예외: 버전별 archive로 redirect되는 문서(DOCA SNAP 등)는 항상 최신판을 가리키는 진입 URL(`docs.nvidia.com/doca/sdk/doca-snap-services/index.html`)을 쓴다.

ref를 추가·이동할 때마다 위 규칙 확인, 작업 후 순서·GitHub 우선·연결어미 뒤 배치를 스크립트로 검사.
