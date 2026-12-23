"""Generate synthetic material and a clearly labelled mock result."""
import base64
import json
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
from app import Config, analyze

def main():
    root = Path(__file__).resolve().parent / 'samples'
    root.mkdir(exist_ok=True)
    image = Image.new('RGB', (1200, 720), '#152238')
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default(size=36)
    small = ImageFont.load_default(size=23)
    draw.rounded_rectangle((40, 40, 1160, 100), radius=12, fill='#e6a43b')
    draw.text((65, 50), 'SYNTHETIC DEMO - NOT A REAL LIVE STREAM', fill='#101828', font=font)
    draw.rounded_rectangle((80, 160, 730, 640), radius=24, fill='#305477')
    draw.rectangle((240, 270, 570, 520), fill='#ebf4fa')
    draw.text((290, 365), 'PRODUCT', fill='#193555', font=font)
    draw.text((790, 190), 'DEMO STORE', fill='white', font=font)
    draw.text((790, 290), 'Offer information', fill='#cee0ef', font=small)
    draw.text((790, 340), 'No real customer data', fill='#cee0ef', font=small)
    draw.text((790, 430), 'Chat placeholder', fill='#cee0ef', font=small)
    draw.text((790, 480), 'Metrics unavailable', fill='#cee0ef', font=small)
    path = root / 'synthetic-live.png'
    image.save(path)
    url = 'data:image/png;base64,' + base64.b64encode(path.read_bytes()).decode('ascii')
    result = analyze({'images': [url]}, Config())
    (root / 'mock-report.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    print('Created synthetic-live.png and mock-report.json; no external API called.')

if __name__ == '__main__':
    main()
