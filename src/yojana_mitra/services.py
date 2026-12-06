"""Session state and the deterministic services the agent calls: retrieval and planning.

Nothing here uses the language model, touches the filesystem or runs anything.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from .corpus import SchemeDoc
from .planner import HouseholdPlanner, Plan
from .profile import Household
from .rules import RuleBook
from .store import Hit, SchemeStore

MAX_QUERY_CHARS = 300

# Everyday names people use for schemes, on top of each scheme's official name and acronym.
_EXTRA_ALIASES = {
    "pmjay": ("ayushman", "pm-jay", "pmjay", "ayushman bharat", "health card"),
    "pmjdy": ("jan dhan", "zero balance account"),
    "pmuy": ("ujjwala", "free gas", "lpg connection"),
    "pmmy": ("mudra",),
    "ssy": ("sukanya", "selvamagal"),
    "pm_kisan": ("kisan", "pm kisan", "pm-kisan", "farmer 6000"),
    "pm_vishwakarma": ("vishwakarma",),
    "ignoaps": ("old age pension", "oap", "elderly pension"),
    "tn_magalir_urimai": ("magalir", "urimai", "kalaignar magalir", "1000 for women", "women's monthly"),
    "tn_pudhumai_penn": ("pudhumai", "pudumai"),
    "tn_tamizh_pudhalvan": ("pudhalvan", "tamil pudhalvan", "thamizh pudhalvan"),
    "tn_cmchis": ("cmchis", "chief minister's insurance", "cm insurance", "kalaignar insurance"),
    "tn_elderly_health": ("elderly health", "muthiyor", "senior citizen insurance"),
    "pmjay_vay_vandana": ("vay vandana", "70 plus", "70+"),
    "pmmvy": ("matru vandana", "maternity", "pregnancy benefit"),
    "stand_up_india": ("stand-up", "standup", "stand up india"),
    "pms_sc": ("post matric", "post-matric"),
    "csss": ("central sector", "pm-usp", "pm usp"),
    "pmjjby": ("jeevan jyoti",),
    "pmsby": ("suraksha bima", "accident insurance"),
    "apy": ("atal pension",),
    "pmay_gramin": ("pmay-g", "pmay gramin", "gramin awas"),
    "pmay_urban": ("pmay-u", "pmay urban", "urban awas"),
}


@dataclass
class Session:
    household: Household = field(default_factory=Household)
    citations: dict[str, Hit] = field(default_factory=dict)  # "S1" -> Hit
    _cite_by_chunk: dict[str, str] = field(default_factory=dict)
    plan: Plan | None = None
    turns: int = 0
    last_questions: list[str] = field(default_factory=list)  # what we asked the user last turn
    pending_fields: set[str] = field(default_factory=set)  # the fields those questions were about

    def cite(self, hit: Hit) -> str:
        if hit.chunk_id not in self._cite_by_chunk:
            cid = f"S{len(self.citations) + 1}"
            self._cite_by_chunk[hit.chunk_id] = cid
            self.citations[cid] = hit
        return self._cite_by_chunk[hit.chunk_id]


class SchemeServices:
    def __init__(self, store: SchemeStore, rulebook: RuleBook, docs: list[SchemeDoc], top_k: int = 3,
                 max_distance: float = 0.65):
        self.store = store
        self.docs = {d.meta.id: d for d in docs}
        self.planner = HouseholdPlanner(rulebook, docs)
        self.top_k = top_k
        self.max_distance = max_distance
        self._aliases = self._build_aliases()

    def _build_aliases(self) -> list[tuple[str, str]]:
        pairs: list[tuple[str, str]] = []
        for sid, d in self.docs.items():
            name = d.meta.name.lower()
            names = {name, name.split("(")[0].strip(), *re.findall(r"\(([^)]+)\)", name), *_EXTRA_ALIASES.get(sid, ())}
            pairs += [(n.strip(), sid) for n in names if len(n.strip()) >= 3]
        return sorted(pairs, key=lambda p: -len(p[0]))  # longest first

    def schemes_mentioned(self, text: str) -> list[str]:
        t = " " + text.lower() + " "
        found: list[str] = []
        for alias, sid in self._aliases:
            if re.search(r"(?<![a-z])" + re.escape(alias) + r"(?![a-z])", t) and sid not in found:
                found.append(sid)
        return found

    def search(self, session: Session, query: str) -> list[tuple[str, Hit]]:
        query = query.strip()[:MAX_QUERY_CHARS]
        if not query:
            return []
        mentioned = self.schemes_mentioned(query)
        scheme_id = mentioned[0] if len(mentioned) == 1 else None
        state = session.household.shared.get("state")
        if scheme_id is not None and self.docs[scheme_id].meta.state != "ALL":
            # The user named a state scheme: describe it even before we know (or if it isn't) their state.
            # Whether they can get it is still decided by the planner.
            state = self.docs[scheme_id].meta.state
        hits = self.store.search(query, state=state, scheme_id=scheme_id, k=self.top_k, max_distance=self.max_distance)
        return [(session.cite(h), h) for h in hits]

    def plan(self, session: Session) -> Plan | None:
        session.plan = self.planner.plan(session.household) if session.household.members else None
        return session.plan
