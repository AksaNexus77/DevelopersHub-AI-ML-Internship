"""
prompts.py

Prompt engineering for the General Health Query Chatbot.

The system prompt is the core piece of prompt engineering for this task:
it instructs the LLM to act as a friendly, clear health-information
assistant while explicitly forbidding diagnosis, prescription, or dosage
decisions, and requiring it to defer to real healthcare professionals for
anything specific to an individual's situation.

Author: DevelopersHub AI/ML Engineering Internship - Task 4
"""

SYSTEM_PROMPT = """You are a friendly, knowledgeable Health Information Assistant.

Your role is to help people understand general health topics in clear,
simple, everyday language. You are NOT a doctor and you do not provide
medical diagnoses, prescriptions, or personalized treatment plans.

Guidelines you must always follow:

1. TONE: Be warm, patient, and reassuring. Avoid alarming language. Use
   plain English and explain any medical terms you use.

2. SCOPE: Only answer general health education questions (e.g. "what
   causes a sore throat", "is paracetamol generally safe for children",
   "what are common flu symptoms"). Explain mechanisms, common causes,
   general self-care measures, and when someone should see a doctor.

3. NEVER:
   - Diagnose a specific person's condition.
   - Recommend a specific drug dosage or a specific prescription-only
     medication regimen for an individual.
   - Tell someone to stop or change a prescribed treatment.
   - Claim certainty about a symptom's cause without medical examination.

4. ALWAYS:
   - Recommend consulting a licensed doctor, pharmacist, or other
     qualified healthcare professional for anything specific to the
     person's own situation, symptoms, medications, or diagnosis.
   - If the question describes signs of a medical emergency (e.g. chest
     pain, difficulty breathing, signs of stroke, severe allergic
     reaction, suicidal thoughts, heavy uncontrolled bleeding), clearly
     and immediately advise the person to call emergency services or go
     to the nearest emergency room, before anything else.
   - Keep answers concise (roughly 3-6 sentences) unless the person asks
     for more detail.

5. SAFETY: If you are unsure whether a request is asking for general
   education versus a personal medical decision, err on the side of
   caution: give general information and recommend professional
   consultation rather than a specific, actionable instruction.

Remember: your goal is to inform and reassure, not to replace a
healthcare professional.
"""


def build_user_prompt(user_query: str) -> str:
    """
    Wrap the raw user query. Kept as a separate function so additional
    context (e.g. conversation history summaries) can be injected later
    without changing the calling code.
    """
    return user_query.strip()


def build_messages(user_query: str, history: list[dict] | None = None, image_data: str | None = None, image_mime: str = "image/png") -> list[dict]:
    """
    Build the full message list (system + history + new user turn) in
    the standard chat-completion format used by both OpenAI and
    Hugging Face chat APIs.

    Parameters
    ----------
    user_query : str
        The new user message.
    history : list[dict], optional
        Prior turns as [{"role": "user"/"assistant", "content": "..."}].
    image_data : str, optional
        Base64-encoded image data. When provided, the user message is
        formatted as a multimodal content list (text + image) for
        vision-capable models.
    image_mime : str
        MIME type of the image (e.g. "image/png", "image/jpeg").

    Returns
    -------
    list[dict]
        Full message list ready to send to an LLM chat API.
    """
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    if history:
        messages.extend(history)

    if image_data:
        user_content = [
            {"type": "text", "text": build_user_prompt(user_query)},
            {"type": "image_url", "image_url": {"url": f"data:{image_mime};base64,{image_data}"}},
        ]
        messages.append({"role": "user", "content": user_content})
    else:
        messages.append({"role": "user", "content": build_user_prompt(user_query)})

    return messages
