"""One model call that decides what happens to several new notes at once: link, merge, replace or skip."""
from __future__ import annotations

import re
from typing import Literal

from pydantic import BaseModel

from .llm import Evolution, LinkChoice, LinkDecision, Usage, _fmt_note
from .notes import Note

BATCH_LINK_PROMPT = """New notes, all from one conversation, are being added to a Zettelkasten-style \
memory. Each new note lists its candidates: the existing notes most similar to it, shown in full \
under <existing_notes>. New notes can also link to each other: refer to one as new-<number>.

<new_notes>
{new}
</new_notes>

<existing_notes>
{existing}
</existing_notes>

Return one decision per new note, with its number in "draft":
- action: "add" if it is new information; "merge" if a candidate already says the same thing \
(give target_id and merged_content that combines both); "supersede" if it replaces an outdated \
fact in a candidate, such as a changed plan or a newer version of a decision (give target_id); \
"skip" if it adds nothing. Use "" for target_id and merged_content when they don't apply.
- links: candidates, and other new notes (new-<number>), that are meaningfully related to it \
(same person, project, place, cause or topic), each with a short reason. Unrelated notes get no link.
- evolve: for linked candidates whose meaning changes in light of the new note, an updated context \
sentence and tag list. Leave out candidates that don't need changing.
Only use ids from that note's own candidates, or new-<number> of another new note. Merge, \
supersede and evolve apply to candidates only."""


class DraftDecision(BaseModel):
    draft: int
    action: Literal["add", "merge", "supersede", "skip"]
    target_id: str
    merged_content: str
    links: list[LinkChoice]
    evolve: list[Evolution]


class BatchLinks(BaseModel):
    decisions: list[DraftDecision]


async def batch_links(llm, model, drafts, cands) -> tuple[dict[int, LinkDecision], list[tuple[int, int, str]], Usage]:
    """Decisions by draft number, links between the drafts themselves, and the tokens used."""
    pool: dict[str, Note] = {}
    new = []
    for i, (d, cs) in enumerate(zip(drafts, cands)):
        for n, _ in cs:
            pool[n.id] = n
        new.append(f"[new-{i}] title: {d.title}\nkind: {d.kind}\ncontent: {d.content}\ncontext: {d.context}\n"
                   f"keywords: {', '.join(d.keywords)}\ncandidates: {', '.join(n.id for n, _ in cs) or '(none)'}")
    prompt = BATCH_LINK_PROMPT.format(new="\n\n".join(new),
                                      existing="\n\n".join(_fmt_note(n) for n in pool.values()) or "(none)")
    out, u = await llm._structured(prompt, BatchLinks, model)
    if out is None:
        return {}, [], u
    res: dict[int, LinkDecision] = {}
    sib: list[tuple[int, int, str]] = []
    for dd in out.decisions:
        if not 0 <= dd.draft < len(drafts):
            continue
        ok = {n.id for n, _ in cands[dd.draft]}
        for l in dd.links:
            m = re.fullmatch(r"\[?new-(\d+)\]?", l.id.strip())
            if m and int(m.group(1)) < len(drafts):
                sib.append((dd.draft, int(m.group(1)), l.why))
        action = dd.action if ok or dd.action in ("add", "skip") else "add"
        res[dd.draft] = LinkDecision(
            action=action, target_id=dd.target_id if dd.target_id in ok else "",
            merged_content=dd.merged_content, links=[l for l in dd.links if l.id in ok],
            evolve=[e for e in dd.evolve if e.id in ok])
    return res, sib, u
