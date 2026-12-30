---
trigger: always_on
description: 블로그 레포 커밋 시 Co-Authored-By 트레일러 금지
---

# 커밋 Co-Author 금지

커밋 메시지에 `Co-Authored-By: ...` 줄을 넣지 않는다. 형식은 `:hammer: update(scope): 요약` + `git commit -s`의 `Signed-off-by`만 쓴다. 이 레포에서 커밋할 때 `git log`의 기존 형식을 따르고 `-s`로 서명만 추가한다.
