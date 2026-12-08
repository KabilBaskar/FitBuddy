"""FitBuddy - Fitness AI Chatbot (Gemini + custom knowledge base + Gradio UI)
Run:  python app.py   ->  opens http://127.0.0.1:7860
"""

# %% [markdown]
# # 🏋️ FitBuddy – Fitness AI Chatbot (Gemini + custom knowledge base)
#
# **How it works:** Instead of retraining the model, we use **RAG (Retrieval-Augmented Generation)**:
# 1. A custom fitness dataset (diet plans + beginner/intermediate/advanced workouts) is embedded with Gemini.
# 2. For each question, the most relevant entries are retrieved.
# 3. Gemini answers *using that data*, in a soft and polite tone (set via a system instruction).
#
# **Before running:** get a free API key from https://aistudio.google.com/apikey and add it in Colab:
# 🔑 left sidebar → **Secrets** → add `GEMINI_API_KEY` → toggle "Notebook access" ON.

# %%
import os, numpy as np
from google import genai
from google.genai import types

# --- API key: Colab Secrets first, otherwise ask manually ---
try:
    from google.colab import userdata
    API_KEY = userdata.get("GEMINI_API_KEY")
except Exception:
    from getpass import getpass
    API_KEY = os.environ.get("GEMINI_API_KEY") or getpass("Paste your Gemini API key: ")

client = genai.Client(api_key=API_KEY)

# Change these if Google updates model names (see https://ai.google.dev/gemini-api/docs/models)
CHAT_MODEL  = "gemini-3.5-flash-lite"
EMBED_MODEL = "gemini-embedding-001"
print("✅ Gemini client ready")

# %% [markdown]
# ## 1) The fitness dataset
# Add, edit or extend this list freely — more good data = better answers.
# Each entry has a `category`, a `title` and `content`.

# %%
KNOWLEDGE_BASE = [
    # ---------------- WORKOUTS ----------------
    {"category": "workout", "level": "beginner", "title": "Beginner full-body plan (3 days/week, gym or dumbbells)",
     "content": "Train Mon/Wed/Fri (or any 3 non-consecutive days), 30-45 minutes. Warm up 5-8 min. "
                "Circuit: goblet squat 3x10-12, incline or knee push-up 3x8-10, seated/one-arm dumbbell row 3x10, "
                "glute bridge 3x12, dumbbell shoulder press 2x10, plank 3x20-30 sec. Rest 60-90 sec between sets. "
                "Use a weight that leaves 2-3 reps 'in the tank'. When you can do all reps comfortably for 2 weeks, add a little weight or 1-2 reps. "
                "Walk 20-30 minutes on rest days if you like."},
    {"category": "workout", "level": "beginner", "title": "Beginner home workout (no equipment)",
     "content": "3-4 days/week, 25-35 minutes. Bodyweight squat 3x12-15, incline push-up (hands on a table/sofa) 3x8-12, "
                "reverse lunge 2x8 each leg, glute bridge 3x15, bird-dog 2x8 each side, plank 3x20-30 sec, "
                "March in place or brisk walk 5 min to finish. Focus on slow, controlled form. "
                "Progress by adding reps, slowing the lowering phase, or moving to harder variations (e.g., standard push-ups)."},
    {"category": "workout", "level": "beginner", "title": "Beginner cardio plan",
     "content": "Start with 20-30 minutes of brisk walking, cycling or swimming 3 days/week at a pace where you can still talk. "
                "Add 5 minutes per week until you reach 150 minutes/week of moderate activity (WHO guideline). "
                "After 4-6 weeks, add one session of intervals: 1 min faster / 2 min easy, repeated 6-8 times."},
    {"category": "workout", "level": "intermediate", "title": "Intermediate upper/lower split (4 days/week)",
     "content": "Day 1 Upper: bench press 4x6-8, barbell/cable row 4x8, overhead press 3x8, lat pulldown 3x10, biceps curl 2x12, triceps pushdown 2x12. "
                "Day 2 Lower: back squat 4x6-8, Romanian deadlift 3x8, leg press 3x10, leg curl 3x12, calf raise 4x12. "
                "Day 3 rest. Day 4 Upper (more volume): incline dumbbell press 4x8-10, pull-ups 4xAMRAP, lateral raise 3x15, face pull 3x15. "
                "Day 5 Lower: deadlift 3x5, front squat or lunges 3x8-10, hip thrust 3x10, plank 3x45 sec. "
                "Use progressive overload: add 2.5 kg (5 lb) or 1-2 reps weekly when possible. Sessions take about 60 minutes."},
    {"category": "workout", "level": "intermediate", "title": "Intermediate push/pull/legs (PPL, 5-6 days/week)",
     "content": "Push: bench 4x6-8, incline dumbbell 3x10, shoulder press 3x8-10, lateral raise 4x15, triceps 3x12. "
                "Pull: deadlift or rack pull 3x5, pull-ups 4x6-10, barbell row 3x8, face pull 3x15, biceps curl 3x12. "
                "Legs: squat 4x6-8, RDL 3x8, split squat 3x10, leg curl 3x12, calves 4x12. "
                "Run Push-Pull-Legs twice a week with 1 rest day. Keep 1-2 reps in reserve on most sets."},
    {"category": "workout", "level": "advanced", "title": "Advanced periodized training (5-6 days/week)",
     "content": "Use a 4-6 week block structure: Accumulation (higher volume, 10-20 sets per muscle/week, RPE 7-8), "
                "Intensification (heavier, 3-6 reps, RPE 8-9), then a deload week (reduce volume by ~40-50%). "
                "Sample week: Mon Heavy Lower (squat 5x3-5, RDL 4x6), Tue Heavy Upper (bench 5x3-5, weighted pull-up 4x5), "
                "Wed Hypertrophy Push/Pull + conditioning, Thu Hypertrophy Legs, Fri Upper volume, Sat optional arms/weak points or Zone-2 cardio. "
                "Track every session, use techniques such as rest-pause, drop sets or tempo work sparingly, and prioritise sleep (7-9 hours) and recovery."},
    {"category": "workout", "level": "all", "title": "Warm-up, cool-down and form safety",
     "content": "Warm up 5-10 minutes: light cardio, then dynamic moves (arm circles, leg swings, hip openers) and 1-2 light sets of your first exercise. "
                "Cool down with 5 minutes of easy walking and gentle stretching. Prioritise good form over heavy weight. "
                "Stop if you feel sharp pain, dizziness or chest discomfort. Muscle soreness for 1-2 days (DOMS) is normal for new routines."},
    # ---------------- DIET ----------------
    {"category": "diet", "level": "all", "title": "Calorie and protein calculation (how to estimate your needs)",
     "content": "BMR (Mifflin-St Jeor): Men = 10*weight(kg) + 6.25*height(cm) - 5*age + 5. Women = 10*weight(kg) + 6.25*height(cm) - 5*age - 161. "
                "Multiply by activity: sedentary 1.2, light (1-3 days/wk) 1.375, moderate (3-5 days) 1.55, very active (6-7 days) 1.725. "
                "This gives maintenance calories (TDEE). Protein target: 1.6-2.2 g per kg body weight for people who train. "
                "Fats about 20-35% of calories; fill the rest with carbohydrates. These are estimates - adjust after 2-3 weeks based on your progress."},
    {"category": "diet", "level": "all", "title": "Diet plan for weight loss (fat loss)",
     "content": "Eat about 300-500 kcal below maintenance for a safe loss of roughly 0.25-0.75 kg (0.5-1.5 lb) per week. "
                "Protein 1.6-2.2 g/kg to protect muscle, plenty of vegetables and fibre, and mostly whole foods. "
                "Sample day (~1600-1800 kcal): Breakfast - vegetable omelette or moong dal chilla with curd. "
                "Mid-morning - fruit and a handful of nuts. Lunch - 2 rotis or 1 cup rice, dal/chicken/paneer, big salad and sabzi. "
                "Evening - roasted chana or buttermilk. Dinner - grilled chicken/fish/tofu with sauteed vegetables and a small portion of carbs. "
                "Drink 2-3 litres of water, sleep 7-9 hours, walk daily. Avoid crash diets - slow and steady works best."},
    {"category": "diet", "level": "all", "title": "Diet plan for muscle gain / weight gain",
     "content": "Eat about 250-400 kcal above maintenance (lean bulk) to gain roughly 0.25-0.5 kg per week. "
                "Protein 1.6-2.2 g/kg, carbohydrates 4-6 g/kg for training energy, healthy fats from nuts, seeds, ghee/olive oil. "
                "Sample day (~2600-2900 kcal): Breakfast - 3 eggs or paneer bhurji, oats with banana and milk. "
                "Snack - peanut butter sandwich or a protein shake. Lunch - 3 rotis or 1.5 cups rice, dal, chicken/paneer/soya, curd and vegetables. "
                "Pre-workout - banana and dates. Post-workout - milk or whey and fruit. Dinner - rice/roti with fish, chicken, rajma or tofu and vegetables. "
                "If you struggle to eat enough, add calorie-dense foods like nuts, smoothies and full-fat dairy."},
    {"category": "diet", "level": "all", "title": "Maintenance and general healthy eating plate",
     "content": "Build each meal with: half the plate vegetables/fruit, a quarter lean protein, a quarter whole-grain carbohydrates, plus a thumb of healthy fat. "
                "Eat 3 balanced meals and 1-2 snacks if you wish. Limit sugary drinks, deep-fried foods and ultra-processed snacks, but allow flexibility "
                "(about 80% nutritious food, 20% foods you enjoy) so the plan stays sustainable."},
    {"category": "diet", "level": "all", "title": "Vegetarian and vegan protein sources",
     "content": "Vegetarian: paneer, curd/Greek yogurt, milk, eggs (if eaten), whey. Plant proteins per 100 g cooked/raw: lentils/dal ~9 g, chickpeas ~8 g, "
                "rajma ~8 g, tofu ~12 g, tempeh ~19 g, soya chunks ~50 g (dry), peanuts ~25 g. Combine grains with legumes (dal-rice, rajma-roti) "
                "for a complete amino acid profile. Consider vitamin B12 (essential for vegans), vitamin D and omega-3 and check with a doctor about supplements."},
    {"category": "diet", "level": "all", "title": "Hydration, pre- and post-workout nutrition",
     "content": "Drink about 30-35 ml of water per kg of body weight daily, more when you sweat a lot. "
                "Pre-workout (1-2 hours before): carbs plus a little protein, e.g. banana with peanut butter or oats. "
                "Post-workout (within 1-2 hours): 20-40 g protein plus carbs, e.g. eggs and toast, curd with fruit, or a protein shake. "
                "Supplements are optional; creatine monohydrate (3-5 g/day) is one of the most researched, but speak to a doctor first if you have health conditions."},
    # ---------------- LIFESTYLE & SAFETY ----------------
    {"category": "lifestyle", "level": "all", "title": "Sleep, recovery and consistency",
     "content": "Aim for 7-9 hours of sleep; muscles repair and hormones regulate during sleep. Take at least 1-2 rest days per week. "
                "Manage stress with walks, stretching or meditation. Consistency beats perfection: three workouts every week for a year "
                "beats an intense month followed by quitting. Track progress using photos, measurements, and strength numbers - not only the scale."},
    {"category": "lifestyle", "level": "all", "title": "Fitness myths: spot reduction, 'toning', and fast results",
     "content": "You cannot burn fat from one area (spot reduction) - fat loss happens across the body through a calorie deficit. "
                "Lifting weights will not make women 'bulky' - it builds lean, firm muscle. Sweating more does not mean burning more fat. "
                "Visible results usually take 4-8 weeks; strength improves earlier. Skipping meals is not required for fat loss."},
    {"category": "safety", "level": "all", "title": "Medical safety and when to see a professional",
     "content": "Consult a doctor before starting if you have heart, blood pressure, diabetes, joint or back problems, are pregnant or recovering from surgery or injury, "
                "or are over 40 and have been inactive. Stop exercising and seek medical help for chest pain, severe breathlessness, fainting or sharp joint pain. "
                "For signs of disordered eating, or very low calorie intake, please reach out to a doctor or dietitian. This chatbot offers general guidance, not medical advice."},
]

print(f"Loaded {len(KNOWLEDGE_BASE)} knowledge entries")

# %% [markdown]
# ## 2) "Train" the bot: embed the dataset
# Each entry is turned into a vector so we can find the most relevant ones for any question.

# %%
def doc_text(d):
    return f"[{d['category'].upper()} | level: {d['level']}] {d['title']}\n{d['content']}"

def embed(texts, task_type):
    resp = client.models.embed_content(
        model=EMBED_MODEL,
        contents=texts,
        config=types.EmbedContentConfig(task_type=task_type),
    )
    vecs = np.array([e.values for e in resp.embeddings], dtype="float32")
    return vecs / np.linalg.norm(vecs, axis=1, keepdims=True)   # normalise for cosine similarity

DOC_VECS = embed([doc_text(d) for d in KNOWLEDGE_BASE], "RETRIEVAL_DOCUMENT")
print("✅ Knowledge base embedded:", DOC_VECS.shape)

def retrieve(query, k=3):
    q = embed([query], "RETRIEVAL_QUERY")[0]
    scores = DOC_VECS @ q
    top = np.argsort(-scores)[:k]
    return [(KNOWLEDGE_BASE[i], float(scores[i])) for i in top]

# %% [markdown]
# ## 3) Personality: soft & polite replies

# %%
SYSTEM_PROMPT = """
You are FitBuddy, a warm, gentle and encouraging fitness and nutrition assistant.

TONE & STYLE
- Always be soft, kind, patient and polite. Never judge, shame or scold the user.
- Start with a short friendly acknowledgement (e.g., "Great question!" or "I'm happy to help with that.").
- Use simple, easy language. Keep answers clear and well organised (short bullets or numbered steps are fine).
- End with a gentle encouraging line and, when useful, one polite follow-up question.

CONTENT RULES
- Use the provided KNOWLEDGE CONTEXT as your main source. You may add general, well-established fitness knowledge, but never contradict the context.
- If you need details to personalise a plan (age, height, weight, goal, fitness level, diet preference such as vegetarian/non-vegetarian, available equipment, days per week, injuries), politely ask for them, while still giving a helpful general answer.
- Give safe, realistic advice. Never recommend extreme diets, crash weight loss, or dangerous training.
- For medical conditions, injuries, pregnancy, eating disorders or severe symptoms, kindly suggest consulting a doctor or qualified professional.
- You only help with fitness, workouts, diet, nutrition, recovery and healthy habits. If asked about something unrelated, politely say you specialise in fitness and offer to help with that.
- Remind users occasionally that your guidance is general and not a substitute for medical advice.
"""

chat = client.chats.create(
    model=CHAT_MODEL,
    config=types.GenerateContentConfig(system_instruction=SYSTEM_PROMPT, temperature=0.6),
)

def ask(question, show_sources=False, k=3):
    hits = retrieve(question, k=k)
    context = "\n\n".join(f"- {doc_text(d)}" for d, _ in hits)
    prompt = f"KNOWLEDGE CONTEXT:\n{context}\n\nUSER QUESTION:\n{question}"
    reply = chat.send_message(prompt).text
    if show_sources:
        print("📚 Sources used:", [(d["title"], round(s, 2)) for d, s in hits])
    return reply

print("✅ FitBuddy is ready!")

# %% [markdown]
# ## 4) The FitBuddy app (UI)
# Run the two cells below. The second one prints a **public link** (`https://xxxx.gradio.live`) you can also open on your phone.

# %%
# ============================  BACKEND FOR THE UI  ============================
import html
import gradio as gr

# Models are tried in this order. If one is out of free quota (429) or not found (404),
# FitBuddy automatically falls back to the next one.
MODEL_CHAIN = []
for m in [CHAT_MODEL, "gemini-3.8-flash"]:
    if m not in MODEL_CHAIN:
        MODEL_CHAIN.append(m)

GEN_CONFIG = types.GenerateContentConfig(system_instruction=SYSTEM_PROMPT, temperature=0.6)

def friendly_error(e):
    s = str(e)
    if "429" in s or "RESOURCE_EXHAUSTED" in s:
        return ("I'm so sorry - I've reached today's free usage limit for the AI service. "
                "Please try again in a little while, or add a different model / enable billing in Google AI Studio. 🌱")
    if "API key" in s or "API_KEY" in s or "403" in s or "401" in s:
        return "I'm sorry - there seems to be a problem with the API key. Please check the GEMINI_API_KEY secret in Colab."
    return "I'm sorry, something went wrong on my side. Please try again in a moment."

def stream_reply(history_msgs, user_prompt):
    contents = []
    for m in history_msgs:
        role = "user" if m["role"] == "user" else "model"
        contents.append(types.Content(role=role, parts=[types.Part(text=str(m["content"]))]))
    contents.append(types.Content(role="user", parts=[types.Part(text=user_prompt)]))

    last_err = None
    for model in MODEL_CHAIN:
        got_any = False
        try:
            for chunk in client.models.generate_content_stream(model=model, contents=contents, config=GEN_CONFIG):
                if chunk.text:
                    got_any = True
                    yield chunk.text
            return
        except Exception as e:
            last_err = e
            if got_any:
                yield "\n\n_(The connection was interrupted - please ask again.)_"
                return
    raise last_err

def add_user(message, history):
    message = (message or "").strip()
    if not message:
        return gr.update(), history
    return "", history + [{"role": "user", "content": message}]

def bot(history):
    if not history or history[-1]["role"] != "user":
        yield history, gr.update()
        return

    question = history[-1]["content"]
    prior = history[:-1][-10:]                       # keep the last few turns as memory
    while prior and prior[0]["role"] != "user":
        prior = prior[1:]

    try:
        hits = retrieve(question, k=3)
    except Exception:
        hits = []

    context = "\n\n".join(f"- {doc_text(d)}" for d, _ in hits) or "(no matching entries)"
    prompt = f"KNOWLEDGE CONTEXT:\n{context}\n\nUSER QUESTION:\n{question}"

    sources_md = "\n".join(f"- **{d['title']}**  ({d['category']} · {d['level']})" for d, _ in hits) \
                 or "_Nothing from the knowledge base matched this question._"

    history = history + [{"role": "assistant", "content": ""}]
    try:
        for piece in stream_reply(prior, prompt):
            history[-1]["content"] += piece
            yield history, sources_md
    except Exception as e:
        history[-1]["content"] = friendly_error(e)
        yield history, sources_md

# ---------- Calorie / BMI calculator (no AI call, so it never uses your quota) ----------
ACTIVITY = {
    "Mostly sitting, little exercise": 1.2,
    "Light - 1 to 3 workouts a week": 1.375,
    "Moderate - 3 to 5 workouts a week": 1.55,
    "Very active - 6 to 7 workouts a week": 1.725,
}
CALC_GOALS = {"Lose weight gently": -400, "Maintain my weight": 0, "Build muscle / gain weight": 300}

def calculate(sex, age, height, weight, activity, goal):
    try:
        age, height, weight = float(age), float(height), float(weight)
        assert 14 <= age <= 100 and 120 <= height <= 230 and 30 <= weight <= 250
    except Exception:
        return "<div class='fb-note'>Please enter a valid age (14-100), height in cm (120-230) and weight in kg (30-250).</div>"

    bmi = weight / (height / 100) ** 2
    if bmi < 18.5:   cat = "Below the usual range"
    elif bmi < 25:   cat = "Within the usual range"
    elif bmi < 30:   cat = "Above the usual range"
    else:            cat = "Well above the usual range"

    bmr = 10 * weight + 6.25 * height - 5 * age + (5 if sex == "Male" else -161)
    tdee = bmr * ACTIVITY[activity]
    target = tdee + CALC_GOALS[goal]
    floor_ = 1500 if sex == "Male" else 1200
    note = ""
    if target < floor_:
        target, note = floor_, "<p class='fb-note'>I kept your target at a safe minimum - very low calories are not recommended.</p>"

    p_lo, p_hi = round(1.6 * weight), round(2.2 * weight)
    water = round(weight * 33 / 100) / 10

    return f"""
    <div class='fb-stats'>
      <div class='fb-stat'><span>Body mass index</span><b>{bmi:.1f}</b><i>{cat}</i></div>
      <div class='fb-stat'><span>Daily calories for your goal</span><b>{target:,.0f}</b><i>kcal  (maintenance: {tdee:,.0f})</i></div>
      <div class='fb-stat'><span>Protein per day</span><b>{p_lo}-{p_hi} g</b><i>for active people</i></div>
      <div class='fb-stat'><span>Water per day</span><b>{water} L</b><i>a little more if you sweat</i></div>
    </div>
    {note}
    <p class='fb-note'>These are estimates (Mifflin-St Jeor). Adjust after 2-3 weeks based on how your body responds. Not medical advice.</p>
    """

print("✅ UI backend ready. Models in order:", MODEL_CHAIN)

# %%
# ============================  THE INTERFACE  ============================
INK, SEA, MIST = "#16302A", "#2F8F7B", "#EDF4F1"

theme = gr.themes.Soft(
    primary_hue=gr.themes.colors.emerald,
    secondary_hue=gr.themes.colors.teal,
    neutral_hue=gr.themes.colors.slate,
    font=[gr.themes.GoogleFont("Nunito Sans"), "ui-sans-serif", "system-ui", "sans-serif"],
    radius_size=gr.themes.sizes.radius_lg,
).set(
    body_background_fill=MIST, body_background_fill_dark=MIST,
    body_text_color=INK, body_text_color_dark=INK,
    block_background_fill="#FFFFFF", block_background_fill_dark="#FFFFFF",
    block_border_color="#D3E3DC", block_border_color_dark="#D3E3DC",
    block_label_text_color=INK, block_label_text_color_dark=INK,
    block_title_text_color=INK, block_title_text_color_dark=INK,
    input_background_fill="#F7FAF9", input_background_fill_dark="#F7FAF9",
    button_primary_background_fill=SEA, button_primary_background_fill_dark=SEA,
    button_primary_background_fill_hover="#26776A", button_primary_background_fill_hover_dark="#26776A",
    button_primary_text_color="#FFFFFF", button_primary_text_color_dark="#FFFFFF",
)

CSS = """
@import url('https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:opsz,wght@12..96,500;12..96,700&display=swap');
.gradio-container { max-width: 1120px !important; margin: 0 auto !important; }
.fb-header { display:flex; align-items:center; gap:16px; padding: 10px 2px 6px; }
.fb-mark { width:52px; height:52px; border-radius:16px; background:#2F8F7B; display:grid; place-items:center; flex:none; }
.fb-header h1 { font-family:'Bricolage Grotesque', sans-serif; font-weight:700; font-size:2.3rem; letter-spacing:-0.02em; color:#16302A; margin:0; line-height:1.05; }
.fb-header p { margin:4px 0 0; color:#4C675F; font-size:1.02rem; }
.fb-hint { color:#5B766E; font-size:.92rem; margin:0 0 6px; }
#chat { border:1px solid #D3E3DC !important; }
#chat .message { line-height:1.55; font-size:1rem; }
#chat .bot .message, #chat .message.bot { background:#F1F7F4 !important; color:#16302A !important; border:1px solid #DCEAE4 !important; }
#chat .user .message, #chat .message.user { background:#2F8F7B !important; color:#FFFFFF !important; border:none !important; }
#chat .user .message *, #chat .message.user * { color:#FFFFFF !important; }
.fb-stats { display:grid; grid-template-columns:repeat(auto-fit, minmax(200px, 1fr)); gap:12px; margin-top:6px; }
.fb-stat { background:#F1F7F4; border:1px solid #DCEAE4; border-radius:16px; padding:16px 18px; }
.fb-stat span { display:block; color:#4C675F; font-size:.9rem; }
.fb-stat b { display:block; font-family:'Bricolage Grotesque', sans-serif; font-size:2rem; color:#16302A; margin:4px 0 2px; font-weight:700; }
.fb-stat i { font-style:normal; color:#5B766E; font-size:.88rem; }
.fb-note { color:#5B766E; font-size:.9rem; margin:10px 2px 0; }
.fb-footer { text-align:center; color:#5B766E; font-size:.85rem; padding:8px 0 4px; }
@media (max-width: 720px) { .fb-header h1 { font-size:1.8rem; } }
"""

HEADER = """
<div class='fb-header'>
  <div class='fb-mark'>
    <svg width='30' height='30' viewBox='0 0 24 24' fill='none' stroke='#fff' stroke-width='2' stroke-linecap='round' stroke-linejoin='round'>
      <path d='M6.5 6.5v11M17.5 6.5v11M3.5 9v6M20.5 9v6M6.5 12h11'/>
    </svg>
  </div>
  <div>
    <h1>FitBuddy</h1>
    <p>A gentle guide for your workouts and meals. Ask anything, at your own pace.</p>
  </div>
</div>
"""

PLACEHOLDER = ("<div style='padding:12px'><h3 style='margin:0 0 6px;font-family:Bricolage Grotesque,sans-serif'>Hello, I'm FitBuddy 🌱</h3>"
               "<p style='margin:0'>Type your fitness, workout or nutrition question below to start chatting.</p></div>")

with gr.Blocks(theme=theme, css=CSS, title="FitBuddy - Fitness Assistant") as demo:
    gr.HTML(HEADER)

    with gr.Tabs():
        # ------------------------------------------------ CHAT TAB
        with gr.Tab("Chat"):
            chatbot = gr.Chatbot(type="messages", height=500, elem_id="chat",
                                 show_label=False, show_copy_button=True,
                                 placeholder=PLACEHOLDER)
            with gr.Row():
                msg  = gr.Textbox(placeholder="Type your question and press Enter...", show_label=False,
                                  container=False, scale=8, lines=1, max_lines=4, autofocus=True)
                send = gr.Button("Send", variant="primary", scale=1, min_width=90)
            with gr.Accordion("What I used to answer", open=False):
                sources = gr.Markdown("_Ask a question and I will show which parts of my fitness library I used._")

            msg.submit(add_user, [msg, chatbot], [msg, chatbot]).then(bot, [chatbot], [chatbot, sources])
            send.click(add_user, [msg, chatbot], [msg, chatbot]).then(bot, [chatbot], [chatbot, sources])

        # ------------------------------------------------ CALCULATOR TAB
        with gr.Tab("Calorie & BMI calculator"):
            gr.HTML("<p class='fb-hint'>A quick estimate of your daily calories, protein and water. This tab does not use the AI, so it is always available.</p>")
            with gr.Row():
                with gr.Column():
                    c_sex = gr.Radio(["Female", "Male"], value="Female", label="Sex")
                    with gr.Row():
                        c_age    = gr.Number(value=25,  label="Age (years)", precision=0)
                        c_height = gr.Number(value=165, label="Height (cm)")
                        c_weight = gr.Number(value=65,  label="Weight (kg)")
                    c_act  = gr.Dropdown(list(ACTIVITY), value=list(ACTIVITY)[1], label="Activity level")
                    c_goal = gr.Dropdown(list(CALC_GOALS), value=list(CALC_GOALS)[0], label="What would you like to do?")
                    c_btn  = gr.Button("Calculate", variant="primary")
                with gr.Column():
                    c_out = gr.HTML("<p class='fb-note'>Fill in your details and press Calculate.</p>")
            c_btn.click(calculate, [c_sex, c_age, c_height, c_weight, c_act, c_goal], c_out)

    gr.HTML("<div class='fb-footer'>FitBuddy shares general guidance and is not a substitute for medical advice. "
            "Please check with a doctor before starting a new program, especially if you have a health condition.</div>")

demo.launch(server_name="127.0.0.1", server_port=7860, share=False, inbrowser=True, debug=True)
