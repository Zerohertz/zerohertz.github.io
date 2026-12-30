---
trigger: model_decision
description: 2026-09-28 SEO 정비 이후 사이트맵 재수집·색인 결과 재점검 기준 수치와 절차
---

# SEO 재점검 대기 (2026-09-28)

2026-09-28에 사이트맵(lastmod를 git 커밋일로, changefreq/priority 제거, 404 제외), 글별 meta description 자동 생성(`scripts/seo-description.js`의 open_graph 헬퍼 래퍼), `trailing_index: false`를 배포하고 GSC에 `sitemap.xml`·`atom.xml`을 재제출했다. 당시 GSC는 `sitemap.xml`을 2024-10-18 이후 읽지 않았다(isPending, 유형 "Sitemap 색인").

기준 수치(2026-09-28 URL Inspection 전수 검사, 글 237개): 색인 167 / Google이 모르는 URL 53 / 크롤링했지만 미색인 17. 2024-10 이후 발행 글 22개 중 14개가 미발견(`ai-sys-perf-eng-1·2`, `ckad`, `distributed-computing-rdma-roce`, `system-design-interview-volume-2-1~6·8·9`, `js-ts-1·2`). 월 클릭은 2025-07 959 → 2026-09 약 300, MAU 약 900.

사용자가 SEO 경과를 물으면 `Google Search Console` / `Google Analytics` MCP로 `list_sitemaps`(3~7일 뒤), 전수 URL 검사(1~2주 뒤, 서비스 계정 키 `~/.config/gcp/zerohertz-ga4-631.json`로 searchconsole v1 urlInspection 호출), 글별 클릭(3~4주 뒤)을 위 기준과 비교한다.
