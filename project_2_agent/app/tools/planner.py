import math
from datetime import date, timedelta

from project_2_agent.app.core.schemas import (
    DayPlan,
    PlanSession,
    StudyPlan,
    StudyPlanInput,
    TopicAllocation,
)
from project_2_agent.app.tools.base import InfeasibleRequest

MAX_BLOCK_MINUTES = 90
MIN_MINUTES_PER_TOPIC = 20
HARD_TOPIC_WEIGHT = 1.6
DIFFICULTY_REVISION_SHARE = {"beginner": 0.15, "intermediate": 0.2, "advanced": 0.25}

TIPS = {
    "en": [
        "Start each day with the highest-priority topic while your focus is strongest.",
        "Take a 10-minute break after every 50 minutes of study.",
        "During revision sessions, test yourself from memory before re-reading notes.",
        "Write down mistakes each day and review them in the next revision session.",
    ],
    "ar": [
        "ابدأ كل يوم بالموضوع الأعلى أولوية وأنت في أقصى تركيزك.",
        "خذ استراحة 10 دقائق بعد كل 50 دقيقة مذاكرة.",
        "في جلسات المراجعة اختبر نفسك من الذاكرة قبل إعادة قراءة الملاحظات.",
        "سجّل أخطاءك كل يوم وراجعها في جلسة المراجعة التالية.",
    ],
}


def apportion(total: int, weights: list[float], unit: int = 5) -> list[int]:
    weight_sum = sum(weights)
    shares = [int(math.floor(total * w / weight_sum / unit)) * unit for w in weights]
    leftover = total - sum(shares)
    order = sorted(range(len(weights)), key=lambda i: (-weights[i], i))
    index = 0
    while leftover >= unit:
        shares[order[index % len(order)]] += unit
        leftover -= unit
        index += 1
    if leftover:
        shares[order[0]] += leftover
    return shares


def split_blocks(minutes: int) -> list[int]:
    if minutes <= 0:
        return []
    count = math.ceil(minutes / MAX_BLOCK_MINUTES)
    base, extra = divmod(minutes, count)
    return [base + (1 if i < extra else 0) for i in range(count)]


class StudyPlannerTool:
    name = "study_planner"

    def run(self, data: StudyPlanInput) -> StudyPlan:
        days = int(data.days_until_deadline or 0)
        daily = round(data.hours_per_day * 60)
        total = daily * days
        topics = data.topics
        if total < MIN_MINUTES_PER_TOPIC * len(topics):
            needed = math.ceil(MIN_MINUTES_PER_TOPIC * len(topics) / 60 * 10) / 10
            raise InfeasibleRequest(
                f"{len(topics)} topics need at least {needed} hours in total, but only "
                f"{total / 60:.1f} hours are available. Add study time or reduce the topics."
            )

        hard = {t.casefold() for t in data.hard_topics}
        weights = [HARD_TOPIC_WEIGHT if t.casefold() in hard else 1.0 for t in topics]
        revision_share = DIFFICULTY_REVISION_SHARE[data.difficulty] if days >= 3 else 0.15
        revision_total = int(round(total * revision_share / 5)) * 5
        revision_total = min(revision_total, total - MIN_MINUTES_PER_TOPIC * len(topics) // 2)
        revision_total = max(revision_total, 0)
        study_total = total - revision_total
        study = apportion(study_total, weights)
        revision = apportion(revision_total, weights) if revision_total else [0] * len(topics)

        ranking = sorted(range(len(topics)), key=lambda i: (-weights[i], i))
        priorities = {}
        for rank, index in enumerate(ranking):
            if hard:
                priorities[index] = "high" if topics[index].casefold() in hard else "medium"
            else:
                third = len(topics) / 3
                priorities[index] = "high" if rank < third else ("medium" if rank < 2 * third else "low")
        if hard and len(hard) == len(topics):
            priorities = {i: "high" for i in range(len(topics))}

        allocations = [
            TopicAllocation(
                topic=topics[i],
                priority=priorities[i],
                study_minutes=study[i],
                revision_minutes=revision[i],
            )
            for i in ranking
        ]

        sequence: list[tuple[str, int, str]] = []
        for position, index in enumerate(ranking):
            for block in split_blocks(study[index]):
                sequence.append((topics[index], block, "study"))
            if position >= 1:
                previous = ranking[position - 1]
                for block in split_blocks(revision[previous]):
                    sequence.append((topics[previous], block, "revision"))
        for block in split_blocks(revision[ranking[-1]]):
            sequence.append((topics[ranking[-1]], block, "revision"))

        start = data.start_date or date.today()
        schedule: list[DayPlan] = []
        queue = list(sequence)
        for day in range(1, days + 1):
            capacity = daily
            sessions: list[PlanSession] = []
            while capacity > 0 and queue:
                topic, minutes, kind = queue[0]
                used = min(minutes, capacity)
                sessions.append(PlanSession(topic=topic, minutes=used, kind=kind))
                capacity -= used
                if used == minutes:
                    queue.pop(0)
                else:
                    queue[0] = (topic, minutes - used, kind)
            schedule.append(
                DayPlan(
                    day=day,
                    date=start + timedelta(days=day - 1),
                    total_minutes=sum(s.minutes for s in sessions),
                    sessions=sessions,
                )
            )
        if queue:
            raise InfeasibleRequest("could not fit the sessions into the available days")

        return StudyPlan(
            subject=data.subject,
            language=data.language,
            difficulty=data.difficulty,
            days=days,
            hours_per_day=data.hours_per_day,
            total_minutes=total,
            allocations=allocations,
            schedule=schedule,
            revision_sessions=sum(1 for d in schedule for s in d.sessions if s.kind == "revision"),
            tips=TIPS[data.language],
        )
