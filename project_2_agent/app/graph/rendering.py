from project_2_agent.app.core.schemas import (
    Evaluation,
    Explanation,
    PublicQuestion,
    Quiz,
    QuizResult,
    StudyPlan,
)

L = {
    "en": {
        "plan_title": "Study plan for {subject}",
        "plan_meta": "{days} days, {hours} h/day ({minutes} minutes in total), difficulty: {difficulty}",
        "priorities": "Priorities and time allocation",
        "topic_row": "{topic}: {priority} priority, {study} min study + {rev} min revision",
        "schedule": "Daily schedule",
        "day": "Day {n} ({date}, {minutes} min)",
        "study": "study",
        "revision": "revision",
        "tips": "Tips",
        "summary": "Summary",
        "steps": "Step by step",
        "examples": "Examples",
        "key_points": "Key points",
        "mistakes": "Common mistakes",
        "quiz_title": "Quiz: {topics}",
        "quiz_meta": "{n} questions, difficulty: {difficulty}",
        "quiz_how": "Reply with your answers, for example: 1: B, 2: True, 3: your short answer",
        "correct_answer": "Correct answer",
        "explanation": "Explanation",
        "score": "Score",
        "verdict": {"correct": "correct", "partial": "partially correct", "incorrect": "incorrect"},
        "gaps": "Knowledge gaps",
        "confidence": "Grading confidence",
        "your_answer": "Your answer",
        "feedback": "Feedback",
        "q_result": "Question {n}",
        "mistakes_label": "Mistakes",
        "failed_topics": "Could not explain: {topics}",
    },
    "ar": {
        "plan_title": "خطة مذاكرة لمادة {subject}",
        "plan_meta": "{days} يوم، {hours} ساعة يوميًا (إجمالي {minutes} دقيقة)، المستوى: {difficulty}",
        "priorities": "الأولويات وتوزيع الوقت",
        "topic_row": "{topic}: أولوية {priority}، {study} دقيقة مذاكرة + {rev} دقيقة مراجعة",
        "schedule": "الجدول اليومي",
        "day": "اليوم {n} ({date}، {minutes} دقيقة)",
        "study": "مذاكرة",
        "revision": "مراجعة",
        "tips": "نصائح",
        "summary": "الخلاصة",
        "steps": "خطوة بخطوة",
        "examples": "أمثلة",
        "key_points": "النقاط الأساسية",
        "mistakes": "أخطاء شائعة",
        "quiz_title": "اختبار: {topics}",
        "quiz_meta": "{n} أسئلة، المستوى: {difficulty}",
        "quiz_how": "أرسل إجاباتك مثل: 1: B, 2: True, 3: إجابتك القصيرة",
        "correct_answer": "الإجابة الصحيحة",
        "explanation": "الشرح",
        "score": "الدرجة",
        "verdict": {"correct": "صحيحة", "partial": "صحيحة جزئيًا", "incorrect": "خاطئة"},
        "gaps": "فجوات المعرفة",
        "confidence": "ثقة التصحيح",
        "your_answer": "إجابتك",
        "feedback": "الملاحظات",
        "q_result": "السؤال {n}",
        "mistakes_label": "الأخطاء",
        "failed_topics": "تعذّر شرح: {topics}",
    },
}

PRIORITY = {"en": {"high": "high", "medium": "medium", "low": "low"}, "ar": {"high": "عالية", "medium": "متوسطة", "low": "منخفضة"}}
DIFFICULTY = {
    "en": {"beginner": "beginner", "intermediate": "intermediate", "advanced": "advanced"},
    "ar": {"beginner": "مبتدئ", "intermediate": "متوسط", "advanced": "متقدم"},
}


def render_plan(plan: StudyPlan) -> str:
    t = L[plan.language]
    lines = [
        f"## {t['plan_title'].format(subject=plan.subject)}",
        t["plan_meta"].format(
            days=plan.days,
            hours=plan.hours_per_day,
            minutes=plan.total_minutes,
            difficulty=DIFFICULTY[plan.language][plan.difficulty],
        ),
        "",
        f"### {t['priorities']}",
    ]
    for a in plan.allocations:
        lines.append(
            "- "
            + t["topic_row"].format(
                topic=a.topic,
                priority=PRIORITY[plan.language][a.priority],
                study=a.study_minutes,
                rev=a.revision_minutes,
            )
        )
    lines += ["", f"### {t['schedule']}"]
    for d in plan.schedule:
        lines.append(f"**{t['day'].format(n=d.day, date=d.date.isoformat(), minutes=d.total_minutes)}**")
        for s in d.sessions:
            lines.append(f"- {s.topic}: {s.minutes} min ({t[s.kind]})")
    lines += ["", f"### {t['tips']}"] + [f"- {tip}" for tip in plan.tips]
    return "\n".join(lines)


def render_explanation(e: Explanation) -> str:
    t = L[e.language]
    lines = [f"## {e.topic}", e.summary]
    if e.steps:
        lines += ["", f"### {t['steps']}"]
        lines += [f"{i}. **{s.title}**: {s.explanation}" for i, s in enumerate(e.steps, start=1)]
    if e.examples:
        lines += ["", f"### {t['examples']}"] + [f"- {x}" for x in e.examples]
    lines += ["", f"### {t['key_points']}"] + [f"- {k}" for k in e.key_points]
    if e.common_mistakes:
        lines += ["", f"### {t['mistakes']}"] + [f"- {m}" for m in e.common_mistakes]
    return "\n".join(lines)


def render_questions(questions: list[PublicQuestion]) -> list[str]:
    lines: list[str] = []
    for q in questions:
        lines.append(f"**{q.id}. {q.question}**")
        if q.type == "mcq":
            lines += [f"   {'ABCD'[i]}) {o}" for i, o in enumerate(q.options)]
        elif q.type == "true_false":
            lines.append("   True / False")
    return lines


def render_quiz(quiz: Quiz, reveal: bool) -> str:
    t = L[quiz.language]
    lines = [
        f"## {t['quiz_title'].format(topics=', '.join(quiz.topics))}",
        t["quiz_meta"].format(n=len(quiz.questions), difficulty=DIFFICULTY[quiz.language][quiz.difficulty]),
        "",
    ]
    lines += render_questions(quiz.public())
    if reveal:
        lines += ["", f"### {t['correct_answer']}"]
        for q in quiz.questions:
            lines.append(f"- {q.id}: {q.correct_answer}. {q.explanation}")
    else:
        lines += ["", t["quiz_how"]]
    return "\n".join(lines)


def render_evaluation(ev: Evaluation, language: str) -> str:
    t = L[language]
    lines = [
        f"## {t['score']}: {ev.score:g}/{ev.max_score:g} ({t['verdict'][ev.verdict]})",
        f"**{t['feedback']}:** {ev.feedback}",
    ]
    if ev.mistakes:
        lines += ["", f"### {t['mistakes_label']}"] + [f"- {m}" for m in ev.mistakes]
    if ev.knowledge_gaps:
        lines += ["", f"### {t['gaps']}"] + [f"- {g}" for g in ev.knowledge_gaps]
    lines.append(f"\n{t['confidence']}: {ev.confidence}")
    return "\n".join(lines)


def render_quiz_result(result: QuizResult, language: str) -> str:
    t = L[language]
    lines = [f"## {t['score']}: {result.total_score:g}/{result.max_total:g} ({result.percent:g}%)", result.summary, ""]
    for item in result.items:
        lines.append(f"**{t['q_result'].format(n=item.question_id)}** ({t['verdict'][item.verdict]}, {item.score:g}/10)")
        lines.append(f"- {t['your_answer']}: {item.student_answer if item.student_answer is not None else '-'}")
        if item.verdict != "correct":
            lines.append(f"- {t['correct_answer']}: {item.correct_answer}")
        lines.append(f"- {t['feedback']}: {item.feedback}")
    if result.knowledge_gaps:
        lines += ["", f"### {t['gaps']}"] + [f"- {g}" for g in result.knowledge_gaps]
    return "\n".join(lines)
