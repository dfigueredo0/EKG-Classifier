---
name: review-all
description: Full review in one go — code-review (standards + spec), ponytail-review (over-engineering), blast-radius (what else breaks). Takes a fixed point (branch, commit, tag).
argument-hint: "<fixed-point: branch, commit, tag, HEAD~N>"
---

Review the diff `git diff $ARGUMENTS...HEAD` along three axes that do not overlap.

Read each skill file below by its path and follow it. Don't start them with the Skill tool: Claude Code has its own `code-review`, and `blast-radius` can't be started that way.

1. `.claude/skills/code-review/SKILL.md`, with $ARGUMENTS as the fixed point (Standards + Spec). The spec is the issue text in your prompt.
2. `.claude/skills/ponytail-review/SKILL.md` on the same diff (over-engineering only).
3. `.claude/skills/blast-radius/SKILL.md` on the same diff (breakage outside the diff; prove the one safety fact by running code). Being told to run review-all is the user's explicit request for it. Skip its `arena` and `unslop` steps; those skills are not here.

Then write one report, sections in this order: **Blast radius** (safety fact proven or unproven, confirmed risks), **Spec**, **Standards**, **Over-engineering**. Drop a finding from a later section if an earlier one already covers it. End with one **Before you merge** list, most severe first.
