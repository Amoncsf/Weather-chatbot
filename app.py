from flask import Flask, render_template, request, jsonify
from datetime import datetime
import requests
from groq import Groq
import os

app = Flask(__name__)

WEATHER_API_KEY = "d565c9c1b709e3909f020a71af861560"

# ── Groq client (reads GROQ_API_KEY from environment) ──
client = Groq(api_key=os.environ["GROQ_API_KEY"])


def kelvin_to_celsius(k):
    return round(k - 273.15, 1)


def get_weather(city):
    """Fetch current weather + 5-day forecast from OpenWeatherMap."""
    base = "https://api.openweathermap.org/data/2.5"
    w = requests.get(f"{base}/weather", params={"q": city, "appid": WEATHER_API_KEY}, timeout=8).json()
    f = requests.get(f"{base}/forecast", params={"q": city, "appid": WEATHER_API_KEY}, timeout=8).json()
    return w, f


def build_weather_context(weather, forecast):
    """Turn raw API data into a readable context string for the AI."""
    temp           = kelvin_to_celsius(weather["main"]["temp"])
    feels          = kelvin_to_celsius(weather["main"]["feels_like"])
    humid          = weather["main"]["humidity"]
    desc           = weather["weather"][0]["description"]
    wind           = round(weather["wind"]["speed"] * 3.6, 1)   # m/s → km/h
    city           = weather["name"]
    country        = weather["sys"]["country"]
    timezone_offset = weather["timezone"]  # seconds offset from UTC

    # Convert forecast times to city local time
    upcoming = []
    for item in forecast["list"][:6]:
        t        = kelvin_to_celsius(item["main"]["temp"])
        d        = item["weather"][0]["description"]
        local_dt = datetime.utcfromtimestamp(item["dt"] + timezone_offset)
        time     = local_dt.strftime("%H:%M")
        upcoming.append(f"{time} (local time) — {t}°C, {d}")

    # Current local time in the city
    now_local = datetime.utcfromtimestamp(datetime.utcnow().timestamp() + timezone_offset)
    current_time = now_local.strftime("%H:%M")

    context = f"""
Current weather in {city}, {country}:
- Local time: {current_time}
- Temperature: {temp}°C (feels like {feels}°C)
- Humidity: {humid}%
- Conditions: {desc}
- Wind speed: {wind} km/h

Upcoming forecast (all times are {city} local time):
{chr(10).join(upcoming)}
""".strip()

    return context, city


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/weather", methods=["POST"])
def weather():
    city = request.json.get("city", "").strip()
    if not city:
        return jsonify({"error": "No city provided"}), 400
    try:
        w, f = get_weather(city)
        if w.get("cod") != 200:
            return jsonify({"error": w.get("message", "City not found")}), 404
        context, name = build_weather_context(w, f)
        return jsonify({
            "city": name,
            "country": w["sys"]["country"],
            "temp": kelvin_to_celsius(w["main"]["temp"]),
            "feels_like": kelvin_to_celsius(w["main"]["feels_like"]),
            "humidity": w["main"]["humidity"],
            "description": w["weather"][0]["description"],
            "wind_kph": round(w["wind"]["speed"] * 3.6, 1),
            "weather_id": w["weather"][0]["id"],
            "timezone": w["timezone"],
            "sunrise": w["sys"]["sunrise"],
            "sunset": w["sys"]["sunset"],
            "forecast": [
                {
                    "dt": item["dt"],
                    "temp": kelvin_to_celsius(item["main"]["temp"]),
                    "description": item["weather"][0]["description"],
                    "weather_id": item["weather"][0]["id"],
                    "dt_txt": item["dt_txt"]
                }
                for item in f["list"][:8]
            ],
            "context": context
        })
    except requests.exceptions.RequestException:
        return jsonify({"error": "Could not reach weather service"}), 503


@app.route("/chat", methods=["POST"])
def chat():
    data          = request.json
    user_message  = data.get("message", "").strip()
    weather_ctx   = data.get("weather_context", "")
    history       = data.get("history", [])

    if not user_message:
        return jsonify({"error": "Empty message"}), 400

    system_prompt = f"""You are a friendly, knowledgeable weather assistant.
You have access to the following live weather data for the user's chosen city:

{weather_ctx if weather_ctx else "No weather data loaded yet. Ask the user to search for a city first."}

All forecast times are already in the city's local time — use them exactly as shown.
Use this data to answer questions accurately. Be conversational and helpful.
Give practical advice — what to wear, whether to go outside, commute tips, etc.
Keep responses concise (2-4 sentences unless detail is needed).
If asked something unrelated to weather, politely redirect the conversation."""

    messages = [{"role": "system", "content": system_prompt}] + history + [{"role": "user", "content": user_message}]

    try:
        response = client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=messages,
            max_tokens=512
        )
        reply = response.choices[0].message.content.strip()
        return jsonify({"reply": reply})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    app.run(debug=True, ssl_context="adhoc")
