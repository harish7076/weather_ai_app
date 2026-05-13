from flask import Flask, render_template, request, jsonify
import requests, joblib, numpy as np, os
from datetime import datetime, timedelta
from dotenv import load_dotenv

load_dotenv()
app = Flask(__name__)

KEY = os.getenv('OPENWEATHER_API_KEY')
if not KEY: raise ValueError("OPENWEATHER_API_KEY not found")

model = joblib.load("model.pkl") if os.path.exists("model.pkl") else None
cache = {}

COUNTRIES = {"US":"US","GB":"UK","IN":"India","AU":"Australia","CA":"Canada","DE":"Germany","FR":"France","JP":"Japan"}

def get_weather(city):
    key = f"{city}_{datetime.now().strftime('%Y-%m-%d-%H')}"
    if key in cache and datetime.now()-cache[key][0]<timedelta(seconds=300):
        return cache[key][1]
    try:
        cur = requests.get(f"http://api.openweathermap.org/data/2.5/weather?q={city}&appid={KEY}&units=metric", timeout=10).json()
        if cur.get("cod") != 200: return {"error": cur.get("message")}
        lat, lon = cur['coord']['lat'], cur['coord']['lon']
        forecast = requests.get(f"http://api.openweathermap.org/data/2.5/forecast?q={city}&appid={KEY}&units=metric", timeout=10).json()
        air = requests.get(f"http://api.openweathermap.org/data/2.5/air_pollution?lat={lat}&lon={lon}&appid={KEY}", timeout=10).json()
        res = {"current": cur, "forecast": forecast, "air": air}
        cache[key] = (datetime.now(), res)
        return res
    except: return {"error": "Failed to fetch weather"}

@app.route('/')
def home(): return render_template('index.html', countries=COUNTRIES)

@app.route('/predict', methods=['POST'])
def predict():
    city = f"{request.form['city'].strip()},{request.form.get('country','')}".strip(',')
    if not city: return render_template('index.html', error="Enter city", countries=COUNTRIES)
    
    data = get_weather(city)
    if "error" in data: return render_template('index.html', error=data["error"], countries=COUNTRIES)
    
    c = data["current"]
    t, h, p, w = c['main']['temp'], c['main']['humidity'], c['main']['pressure'], c['wind']['speed']
    
    from datetime import datetime as dt
    sunrise = dt.fromtimestamp(c['sys']['sunrise']).strftime('%I:%M %p')
    sunset = dt.fromtimestamp(c['sys']['sunset']).strftime('%I:%M %p')
    
    if model:
        try:
            pred = model.predict(np.array([[t, h, p, w, t*h/100]]))[0]
            ml_pred = round(max(t-5, min(t+5, pred)), 1)
        except: ml_pred = round(t + (t-20)*0.05, 1)
    else: ml_pred = round(t + (t-20)*0.05, 1)
    
    forecast_data = []
    if data["forecast"].get("cod") == "200":
        days = {}
        for item in data["forecast"]["list"][:8]:
            date = dt.fromtimestamp(item['dt']).strftime('%Y-%m-%d')
            if date not in days:
                days[date] = {'day': dt.fromtimestamp(item['dt']).strftime('%a'), 'date': date,
                             'temp_max': item['main']['temp_max'], 'temp_min': item['main']['temp_min'],
                             'icon': item['weather'][0]['icon'], 'description': item['weather'][0]['description']}
        forecast_data = list(days.values())[:5]
    
    air_data = None
    if "air" in data and data["air"].get("list"):
        aqi = data["air"]["list"][0]['main']['aqi']
        comp = data["air"]["list"][0]['components']
        air_data = {'index': aqi, 'text': ['Good','Fair','Moderate','Poor','Very Poor'][aqi-1],
                   'pm2_5': round(comp.get('pm2_5',0),1), 'pm10': round(comp.get('pm10',0),1),
                   'no2': round(comp.get('no2',0),1), 'o3': round(comp.get('o3',0),1)}
    
    advice = "😊 Enjoy your day!"
    if t > 35: advice = "🥵 Extreme heat! Stay hydrated!"
    elif t > 30: advice = "☀️ Hot weather! Wear light clothes."
    elif t < 10: advice = "🥶 Cold! Wear warm clothes."
    if "rain" in c['weather'][0]['description'].lower(): advice += " ☔ Take umbrella!"
    
    return render_template('result.html', city=f"{c['name']},{c['sys']['country']}", temp=round(t,1),
                         feels_like=round(c['main']['feels_like'],1), humidity=h, wind=round(w,1),
                         pressure=p, clouds=c['clouds']['all'], description=c['weather'][0]['description'].capitalize(),
                         icon_code=c['weather'][0]['icon'], sunrise=sunrise, sunset=sunset,
                         timestamp=datetime.now().strftime("%B %d, %Y • %I:%M %p"), ml_prediction=ml_pred,
                         forecast=forecast_data, air_quality=air_data, advice=advice,
                         visibility=round(c.get('visibility',10000)/1000,1), uv_index='N/A', wind_deg=c['wind'].get('deg',0))

@app.route('/autocomplete')
def autocomplete():
    q = request.args.get('q', '').lower()
    cities = [{"name":"London","country":"GB"},{"name":"New York","country":"US"},{"name":"Tokyo","country":"JP"},
             {"name":"Paris","country":"FR"},{"name":"Mumbai","country":"IN"},{"name":"Delhi","country":"IN"},
             {"name":"Dubai","country":"AE"},{"name":"Singapore","country":"SG"}]
    results = [{"name":c["name"],"country":c["country"],"display":f"{c['name']}, {c['country']}"} 
               for c in cities if q in c['name'].lower()]
    return jsonify(results[:5])

if __name__ == "__main__":
    app.run(debug=True, port=5000)