import os
import base64
import io
from PIL import Image, ImageDraw, ImageFont
from datetime import datetime, timedelta
import html
import unicodedata
from huggingface_hub import InferenceClient
from dotenv import load_dotenv

# Suppress Gemini ALTS credentials warning
os.environ['GRPC_VERBOSITY'] = 'ERROR'
load_dotenv()

HF_TOKEN = os.getenv("HF_TOKEN", "")
QWEN_MODEL = "black-forest-labs/FLUX.1-Kontext-dev"

# Initialize InferenceClient
client = InferenceClient(
    provider="fal-ai",
    api_key=HF_TOKEN,
)

# Helper to call Qwen-Image-Edit via Hugging Face InferenceClient
def query_qwen_image_edit(image_bytes, prompt):
    """Call image-to-image using InferenceClient with image bytes."""
    try:
        print(f"[DEBUG] Calling image-to-image with prompt: {prompt[:100]}...")
        print(f"[DEBUG] Input image size: {len(image_bytes)} bytes")
        
        # Call image_to_image - output is a PIL.Image object
        output_image = client.image_to_image(
            image_bytes,
            prompt=prompt,
            model=QWEN_MODEL,
        )
        
        print(f"[DEBUG] Received PIL Image: format={output_image.format}, size={output_image.size}")
        
        # Convert PIL Image to bytes
        img_byte_arr = io.BytesIO()
        output_image.save(img_byte_arr, format='PNG')
        image_output_bytes = img_byte_arr.getvalue()
        
        print(f"[DEBUG] Converted to bytes: {len(image_output_bytes)} bytes")
        
        return image_output_bytes
        
    except Exception as e:
        print(f"[ERROR] Failed calling image-to-image API: {e}")
        raise RuntimeError(f'Failed calling Qwen Image Edit API: {e}')

import re
from flask import Flask, render_template, request, jsonify, session, send_from_directory, abort
import sqlite3
import google.generativeai as genai
from werkzeug.security import generate_password_hash, check_password_hash


# Helper to save generated image bytes to the public gallery folder and return the relative path
def save_generated_image(image_bytes: bytes, product_name: str, folder: str = 'static/gallery') -> str:
    """Save image bytes to disk under folder with a timestamped filename.

    Returns the relative path (starting with /static/...) for use in responses.
    Prints debug info to the terminal.
    """
    try:
        os.makedirs(folder, exist_ok=True)
        timestamp = datetime.now().strftime('%Y%m%dT%H%M%SZ')
        safe_name = ''.join(c for c in (product_name or 'ad') if c.isalnum() or c in (' ', '-', '_')).rstrip()
        safe_name = safe_name.replace(' ', '_')[:40]
        filename = f"gen_{safe_name}_{timestamp}.png"
        path = os.path.join(folder, filename)
        # First validate image bytes in memory before saving
        try:
            # Try to open image from bytes
            im = Image.open(io.BytesIO(image_bytes))
            im.verify()  # Verify image integrity
            
            # If verify passes, then load image to check format and size
            im = Image.open(io.BytesIO(image_bytes))
            if im.format not in ('PNG', 'JPEG', 'JPG'):
                raise ValueError(f"Invalid image format: {im.format}")
            
            width, height = im.size
            print(f"[DEBUG] Valid image detected in memory: format={im.format}, size={width}x{height}")
            
            # Save validated image
            with open(path, 'wb') as f:
                f.write(image_bytes)
            print(f"[DEBUG] Saved generated image to {path} (bytes={len(image_bytes)})")
            
        except Exception as e:
            print(f"[ERROR] Invalid image data received from API: {e}")
            raise ValueError("Generated image failed validation")
            
        # Return URL-friendly path (public static path)
        filename_only = os.path.basename(path)
        return f"/static/gallery/{filename_only}"
    except Exception as e:
        print(f"[ERROR] Failed to save generated image: {e}")
        raise


# Helper to clean and normalize generated caption text
def clean_caption(text: str) -> str:
    """Cleans model-generated caption text for display.

    - Removes markdown/code fences and large blocks
    - Unescapes HTML entities
    - Collapses repeated whitespace and trims
    - Removes excessive newlines and leading/trailing bullets
    """
    if not text:
        return ''
    original = text
    try:
        # Remove common code fences
        text = text.replace('```', '')
        # Remove markdown headings and list markers
        text = re.sub(r'(^|\n)#+\s*', '\1', text)
        text = re.sub(r'(^|\n)\s*[-*+]\s*', '\1', text)
        # Remove bold/italic markers
        text = re.sub(r"\*{1,3}([^*]+)\*{1,3}", r"\1", text)
        text = re.sub(r"_{1,3}([^_]+)_{1,3}", r"\1", text)
        # Unescape HTML entities and normalize unicode
        text = html.unescape(text)
        text = unicodedata.normalize('NFKC', text)
        # Collapse multiple blank lines
        text = re.sub(r'\n{3,}', '\n\n', text)
        # Collapse excessive whitespace
        text = re.sub(r'[ \t]{2,}', ' ', text)
        # Trim
        text = text.strip()
        # Optionally limit length
        if len(text) > 2000:
            text = text[:2000].rsplit('\n', 1)[0] + '\n\n[truncated]'
        print('[DEBUG] Caption cleaned. Original length:', len(original), 'Cleaned length:', len(text))
        return text
    except Exception as e:
        print('[WARN] Failed cleaning caption:', e)
        return original

# Initialize the Flask application

app = Flask(__name__)
app.secret_key = os.getenv('FLASK_SECRET_KEY', 'change-me')
app.permanent_session_lifetime = timedelta(days=7)
app.config.update(
    SESSION_COOKIE_SAMESITE='Lax',
    SESSION_COOKIE_SECURE=False,  # must be False on http://localhost
)


# Gemini API Key (replace with your actual key)
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
genai.configure(api_key=GEMINI_API_KEY)

# Helper to build prompt for marketing strategy
def build_strategy_prompt(form_data):
    prompt = (
        "You are an expert marketing strategist. "
        "Given the following business details, generate a marketing strategy in a structured format with clear section headlines. "
        "Use <h3> tags for each section headline (e.g., Target Audience, Key Message, Channels, Budget Allocation, Timeline, Success Metrics) and <p> for content. "
        "Format the output in HTML for direct display on a web page. "
        "Here are the business details:\n"
    )
    for key, value in form_data.items():
        prompt += f"{key}: {value}\n"
    prompt += (
        "Limit the strategy to the specified budget. "
        "Make it actionable and visually appealing. "
        "Respond only with the HTML content."
    )
    return prompt

# Database setup
DB_PATH = os.path.join(os.path.dirname(__file__), 'users.db')

def init_db():
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute('''CREATE TABLE IF NOT EXISTS users (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        username TEXT UNIQUE NOT NULL,
        email TEXT UNIQUE NOT NULL,
        password TEXT NOT NULL
    )''')
    # Store generated ads for history display
    c.execute('''CREATE TABLE IF NOT EXISTS ads (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        username TEXT,
        product_name TEXT,
        ad_goal TEXT,
        tone TEXT,
        image_url TEXT,
        caption TEXT,
        created_at TEXT
    )''')
    # Lightweight migration: ensure required columns exist on older DBs
    try:
        c.execute("PRAGMA table_info(ads)")
        cols = {row[1] for row in c.fetchall()}
        if 'username' not in cols:
            c.execute("ALTER TABLE ads ADD COLUMN username TEXT")
        if 'image_url' not in cols:
            c.execute("ALTER TABLE ads ADD COLUMN image_url TEXT")
        if 'caption' not in cols:
            c.execute("ALTER TABLE ads ADD COLUMN caption TEXT")
        if 'created_at' not in cols:
            c.execute("ALTER TABLE ads ADD COLUMN created_at TEXT")
    except Exception as e:
        print('[WARN] Ads table migration skipped:', e)
    # Store per-user brand kit preferences
    c.execute('''CREATE TABLE IF NOT EXISTS brand_kits (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        username TEXT UNIQUE,
        primary_color TEXT,
        secondary_color TEXT,
        font_family TEXT,
        logo_path TEXT
    )''')
    conn.commit()
    conn.close()

init_db()

# Route to serve the main HTML page
@app.route('/')
def home():
    """Renders the main frontend page."""
    return render_template('front.html')

# --- API Endpoints for the Frontend ---
# The frontend JavaScript will call these routes. For now, they just
# print the data they receive and return a success message.

@app.route('/api/auth/register', methods=['POST'])
def register_user():
    try:
        data = request.get_json()
        print("Received registration data:", data)  # Debug log
        
        # Extract data from the request
        firstname = data.get('signup-firstname', '').strip()
        lastname = data.get('signup-lastname', '').strip()
        email = data.get('signup-email', '').strip()
        password = data.get('signup-password', '').strip()
        confirm_password = data.get('signup-confirm-password', '').strip()
        
        # Validate required fields
        if not firstname or not lastname or not email or not password:
            return jsonify({"msg": "Please fill in all required fields"}), 400
            
        if password != confirm_password:
            return jsonify({"msg": "Passwords do not match"}), 400
            
        # Create password hash
        hashed_pw = generate_password_hash(password)
        
        # Save to database
        conn = sqlite3.connect(DB_PATH)
        c = conn.cursor()
        c.execute("INSERT INTO users (username, email, password) VALUES (?, ?, ?)",
                  (email, email, hashed_pw))
        conn.commit()
        conn.close()
        
        return jsonify({"msg": "Registration successful! Please log in."}), 201
        
    except sqlite3.IntegrityError:
        return jsonify({"msg": "This email is already registered"}), 409
    except Exception as e:
        print("Registration error:", str(e))  # Debug log
        return jsonify({"msg": "An error occurred during registration"}), 500

# --- Login Endpoint ---
@app.route('/api/auth/login', methods=['POST'])
def login_user():
    data = request.get_json()
    username = data.get('username')
    password = data.get('password')
    if not username or not password:
        return jsonify({"msg": "Username and password required."}), 400
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("SELECT password FROM users WHERE username=?", (username,))
    row = c.fetchone()
    conn.close()
    if row and check_password_hash(row[0], password):
        session['username'] = username
        session.permanent = True
        return jsonify({"msg": "Login successful!"}), 200
    else:
        return jsonify({"msg": "Invalid username or password."}), 401

@app.route('/api/auth/me', methods=['GET'])
def auth_me():
    user = session.get('username')
    if user:
        return jsonify({"username": user}), 200
    return jsonify({"msg": "Not authenticated"}), 401

@app.route('/api/auth/logout', methods=['POST'])
def logout_user():
    session.pop('username', None)
    return jsonify({"msg": "Logged out"}), 200

@app.route('/api/contact/send', methods=['POST'])
def send_contact_message():
    """A dummy endpoint for the contact form."""
    data = request.get_json()
    print(f"Received contact message: {data}")
    # In a real app, you would use a service to send an email.
    return jsonify({"msg": "Message sent successfully! Thank you."}), 200

@app.route('/api/subscribe/add', methods=['POST'])
def add_subscriber():
    """A dummy endpoint for the newsletter subscription."""
    data = request.get_json()
    print(f"New subscriber added: {data}")
    # In a real app, you would add this email to your mailing list.
    return jsonify({"msg": "Thank you for subscribing!"}), 200



@app.route('/api/generate_ad', methods=['POST'])
def generate_ad_creative():
    # Accept multipart/form-data
    print('[DEBUG] /api/generate_ad called')
    try:
        print('[DEBUG] form keys:', list(request.form.keys()))
        print('[DEBUG] files keys:', list(request.files.keys()))
    except Exception as _:
        pass
    product_name = request.form.get('product_name')
    product_desc = request.form.get('product_description') or ''  # allow minimal/empty
    ad_goal = request.form.get('ad_goal')
    tone = request.form.get('tone')
    # Optional details from steps 2–5
    audience_type = request.form.get('audience_type') or ''
    audience_desc = request.form.get('audience_description') or ''
    cta = request.form.get('cta') or ''
    business_phone = request.form.get('business_phone') or ''
    website_or_handle = request.form.get('website_or_handle') or ''
    offer_type = request.form.get('offer_type') or ''
    discount_value = request.form.get('discount_value') or ''
    other_offer = request.form.get('other_offer') or ''
    platforms = request.form.get('platforms') or ''
    image_file = request.files.get('product_image')

    # Require only the minimal intent fields; description may be minimal/empty
    if not all([product_name, ad_goal, tone]):
        return jsonify({"msg": "Please provide product name, goal and tone."}), 400

    # Save uploaded image temporarily, or create a placeholder if none provided
    upload_dir = os.path.join('private_media', 'uploads')
    os.makedirs(upload_dir, exist_ok=True)
    
    # Read image as bytes instead of saving to disk first
    if image_file:
        image_bytes = image_file.read()
        print(f'[DEBUG] Uploaded image size: {len(image_bytes)} bytes')
        
        # Validate uploaded image
        try:
            test_img = Image.open(io.BytesIO(image_bytes))
            test_img.verify()
            print(f'[DEBUG] Uploaded image is valid: {test_img.format}')
        except Exception as e:
            print(f'[ERROR] Invalid uploaded image: {e}')
            return jsonify({'msg': 'Uploaded file is not a valid image'}), 400
    else:
        # Create a simple placeholder image (white background) using Pillow
        print('[DEBUG] No image uploaded, creating placeholder')
        try:
            img = Image.new('RGB', (1024, 1024), color=(247, 237, 226))
            img_byte_arr = io.BytesIO()
            img.save(img_byte_arr, format='PNG')
            image_bytes = img_byte_arr.getvalue()
        except Exception as e:
            print('[ERROR] Failed to create placeholder image:', str(e))
            return jsonify({'msg': 'Server error creating placeholder image.'}), 500

    # Use the user's description verbatim as the design prompt for the image model.
    # If it's empty, fall back to a compact inferred prompt.
    high_level_prompt = (product_desc or (
        f"Create an ad banner for {product_name}. Goal: {ad_goal}. Tone: {tone}. Audience: {audience_type}."
    ))


    # Call Qwen-Image-Edit API using InferenceClient
    ad_image_bytes = None
    used_fallback = False
    try:
        print('[DEBUG] Sending image-edit prompt to model (length:', len(high_level_prompt), 'chars)')
        ad_image_bytes = query_qwen_image_edit(image_bytes, high_level_prompt)
        print('[DEBUG] Received image bytes from model (len=', len(ad_image_bytes), ')')
    except Exception as e:
        print('[WARNING] Qwen image edit failed:', str(e))
        print('[DEBUG] Falling back to plain uploaded image (no overlay, no text)')
        # Fallback: use the uploaded image as-is, normalized to PNG 1024x1024
        try:
            img = Image.open(io.BytesIO(image_bytes))
            img = img.convert('RGB')
            img = img.resize((1024, 1024), Image.Resampling.LANCZOS)
            img_byte_arr = io.BytesIO()
            img.save(img_byte_arr, format='PNG')
            ad_image_bytes = img_byte_arr.getvalue()
            print('[DEBUG] Created plain fallback image')
            used_fallback = True
        except Exception as fallback_error:
            print(f'[ERROR] Fallback plain image save failed: {fallback_error}')
            return jsonify({'msg': f'Image generation failed: {str(e)}'}), 500

    # Save the generated ad image to dedicated folder and get its URL path
    try:
        saved_url = save_generated_image(ad_image_bytes, product_name)
        print(f"[DEBUG] Generated image saved and accessible at: {saved_url}")
    except Exception as e:
        print('[ERROR] Could not save generated image:', e)
        return jsonify({'msg': 'Failed to save generated image.'}), 500

    # Generate caption with Gemini
    caption_prompt = (
        "You are an expert ad copywriter. Craft ONE short, punchy caption in 18-28 words. "
        "Do NOT copy or repeat any user-provided text. Do NOT use quotes, hashtags, emojis, markdown, or bullet points. "
        "Write natural, platform-ready copy.\n\n"
        f"Product Name: {product_name}\n"
        f"Description (may be minimal): {product_desc}\n"
        f"Goal: {ad_goal}\n"
        f"Tone: {tone}\n"
        f"Audience: {audience_type} | {audience_desc}\n"
        f"Offer: {offer_type} {discount_value or ''} {other_offer or ''}\n"
        f"CTA: {cta}\n"
        f"Platforms: {platforms}\n\n"
        "Return only the caption text."
    )
    try:
        print('[DEBUG] Sending caption prompt to Gemini (length:', len(caption_prompt), 'chars)')
        gemini_model = genai.GenerativeModel("models/gemini-2.5-flash-lite")
        gemini_response = gemini_model.generate_content(caption_prompt)
        raw_caption = getattr(gemini_response, 'text', '')
        print('[DEBUG] Raw caption length:', len(raw_caption))
        caption = clean_caption(raw_caption)
    except Exception as e:
        print("[ERROR] Gemini API error (caption):", str(e))
        caption = ""

    # Persist ad to history (if possible)
    try:
        conn = sqlite3.connect(DB_PATH)
        c = conn.cursor()
        c.execute(
            "INSERT INTO ads (username, product_name, ad_goal, tone, image_url, caption, created_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
            (
                session.get('username'),
                product_name,
                ad_goal,
                tone,
                saved_url,
                caption,
                datetime.now().isoformat(timespec='seconds')
            )
        )
        conn.commit()
        conn.close()
    except Exception as e:
        print('[WARN] Failed to save ad history:', e)

    # Return the saved image URL and cleaned caption
    return jsonify({
        "ad_image_url": saved_url,
        "caption": caption,
        "used_fallback": used_fallback
    }), 200

    

# Endpoint to download ad image
@app.route('/download_ad/<filename>')
def download_ad(filename):
    return send_from_directory('private_media/generated_ads', filename, as_attachment=True)

# Endpoint to serve generated ad image
@app.route('/media/ad/<filename>')
def serve_generated_ad(filename):
    return send_from_directory('private_media/generated_ads', filename)



# --- Ad History & Inspiration & Brand Kit APIs ---

@app.route('/api/ads/history', methods=['GET'])
def list_ad_history():
    try:
        username = session.get('username')
        limit = int(request.args.get('limit', 20))
        conn = sqlite3.connect(DB_PATH)
        c = conn.cursor()
        if username:
            c.execute("SELECT id, product_name, ad_goal, tone, image_url, caption, created_at FROM ads WHERE username = ? ORDER BY id DESC LIMIT ?", (username, limit))
        else:
            c.execute("SELECT id, product_name, ad_goal, tone, image_url, caption, created_at FROM ads ORDER BY id DESC LIMIT ?", (limit,))
        rows = c.fetchall()
        conn.close()
        items = [
            {
                "id": r[0],
                "product_name": r[1],
                "ad_goal": r[2],
                "tone": r[3],
                "ad_image_url": r[4],
                "caption": r[5],
                "created_at": r[6],
            }
            for r in rows
        ]
        return jsonify({"items": items}), 200
    except Exception as e:
        print('[ERROR] list_ad_history:', e)
        return jsonify({"msg": "Failed to load history"}), 500


@app.route('/api/ads/<int:ad_id>', methods=['DELETE'])
def delete_ad(ad_id: int):
    try:
        username = session.get('username')
        conn = sqlite3.connect(DB_PATH)
        c = conn.cursor()
        # fetch record
        if username:
            c.execute("SELECT image_url, username FROM ads WHERE id=?", (ad_id,))
        else:
            c.execute("SELECT image_url, username FROM ads WHERE id=?", (ad_id,))
        row = c.fetchone()
        if not row:
            conn.close()
            return jsonify({"msg": "Ad not found"}), 404
        image_url, owner = row
        # restrict deletion to owner if logged in
        if owner and username and owner != username:
            conn.close()
            return jsonify({"msg": "Forbidden"}), 403
        # delete db row first
        c.execute("DELETE FROM ads WHERE id=?", (ad_id,))
        conn.commit()
        conn.close()
        # try to delete image file if it's under our known folders
        try:
            filename = None
            if isinstance(image_url, str) and image_url.startswith('/media/ad/'):
                filename = image_url.split('/media/ad/', 1)[1]
            elif isinstance(image_url, str) and image_url.startswith('/download_ad/'):
                filename = image_url.split('/download_ad/', 1)[1]
            if filename:
                legacy_path = os.path.join('private_media', 'generated_ads', filename)
                if os.path.exists(legacy_path) and os.path.isfile(legacy_path):
                    os.remove(legacy_path)
            # current path if saved to static/gallery
            if isinstance(image_url, str) and image_url.startswith('/static/gallery/'):
                static_name = image_url.split('/static/gallery/', 1)[1]
                static_path = os.path.join('static', 'gallery', static_name)
                if os.path.exists(static_path) and os.path.isfile(static_path):
                    os.remove(static_path)
        except Exception as fe:
            print('[WARN] Failed to remove image file:', fe)
        return jsonify({"msg": "Ad deleted"}), 200
    except Exception as e:
        print('[ERROR] delete_ad:', e)
        return jsonify({"msg": "Failed to delete ad"}), 500


@app.route('/api/inspiration', methods=['GET'])
def list_inspiration():
    try:
        items = []
        # 1) Prefer user-generated ads from DB (if schema supports it)
        try:
            conn = sqlite3.connect(DB_PATH)
            c = conn.cursor()
            c.execute("SELECT id, image_url, product_name, created_at FROM ads ORDER BY id DESC LIMIT 60")
            rows = c.fetchall()
            conn.close()
            print(f"[DEBUG] Inspiration DB rows: {len(rows)}")
            for ad_id, image_url, product_name, created_at in rows:
                if not image_url:
                    continue
                items.append({
                    "id": ad_id,
                    "src": image_url,
                    "title": (product_name or 'Ad'),
                    "created_at": created_at or ''
                })
        except sqlite3.OperationalError as oe:
            # Older DB missing image_url; skip DB and rely on filesystem
            print('[WARN] Inspiration DB query skipped (likely old schema):', oe)
        # 1b) Also scan public gallery folder to include any image files not in DB
        try:
            gen_dir = os.path.join('static', 'gallery')
            if os.path.isdir(gen_dir):
                existing = {it["src"] for it in items}
                names = sorted(os.listdir(gen_dir), reverse=True)
                print(f"[DEBUG] Inspiration gallery files found: {len(names)} in {gen_dir}")
                for name in names:
                    if not name.lower().endswith(('.png', '.jpg', '.jpeg')):
                        continue
                    url = f"/static/gallery/{name}"
                    if url in existing:
                        continue
                    items.append({
                        "src": url,
                        "title": os.path.splitext(name)[0],
                        "created_at": ''
                    })
        except Exception as fe:
            print('[WARN] Inspiration filesystem scan failed:', fe)
        # 2) Final fallback to static/images (website assets) so the Gallery isn't blank
        if not items:
            try:
                img_dir = os.path.join('static', 'images')
                if os.path.isdir(img_dir):
                    names = [n for n in os.listdir(img_dir) if n.lower().endswith(('.png', '.jpg', '.jpeg'))]
                    print(f"[DEBUG] Inspiration fallback images: {len(names)} in {img_dir}")
                    for name in sorted(names, reverse=True)[:30]:
                        items.append({
                            "src": f"/static/images/{name}",
                            "title": os.path.splitext(name)[0],
                            "created_at": ''
                        })
            except Exception as e:
                print('[WARN] Inspiration static/images fallback failed:', e)
        return jsonify({"items": items}), 200
    except Exception as e:
        print('[ERROR] list_inspiration:', e)
        return jsonify({"items": []}), 500


@app.route('/api/brand_kit', methods=['GET', 'POST'])
def brand_kit_api():
    username = session.get('username')
    if not username:
        return jsonify({"msg": "Not authenticated"}), 401
    if request.method == 'GET':
        try:
            conn = sqlite3.connect(DB_PATH)
            c = conn.cursor()
            c.execute("SELECT primary_color, secondary_color, font_family, logo_path FROM brand_kits WHERE username=?", (username,))
            row = c.fetchone()
            conn.close()
            if not row:
                return jsonify({"primary_color": "", "secondary_color": "", "font_family": "", "logo_url": ""}), 200
            return jsonify({
                "primary_color": row[0] or "",
                "secondary_color": row[1] or "",
                "font_family": row[2] or "",
                "logo_url": row[3] or "",
            }), 200
        except Exception as e:
            print('[ERROR] brand_kit GET:', e)
            return jsonify({"msg": "Failed to load brand kit"}), 500
    else:
        # Support JSON or multipart with logo file
        try:
            primary_color = request.form.get('primary_color') or request.json.get('primary_color')
            secondary_color = request.form.get('secondary_color') or request.json.get('secondary_color')
            font_family = request.form.get('font_family') or request.json.get('font_family')

            logo_url = None
            logo_file = request.files.get('logo') if hasattr(request, 'files') else None
            if logo_file and logo_file.filename:
                logo_dir = os.path.join('private_media', 'brand_logos')
                os.makedirs(logo_dir, exist_ok=True)
                safe_name = f"{username}_logo_{datetime.now().strftime('%Y%m%dT%H%M%S')}" + os.path.splitext(logo_file.filename)[1]
                dest_path = os.path.join(logo_dir, safe_name)
                logo_file.save(dest_path)
                logo_url = f"/media/logo/{safe_name}"

            conn = sqlite3.connect(DB_PATH)
            c = conn.cursor()
            # Upsert
            c.execute("SELECT 1 FROM brand_kits WHERE username=?", (username,))
            exists = c.fetchone() is not None
            if exists:
                if logo_url:
                    c.execute("UPDATE brand_kits SET primary_color=?, secondary_color=?, font_family=?, logo_path=? WHERE username=?",
                              (primary_color, secondary_color, font_family, logo_url, username))
                else:
                    c.execute("UPDATE brand_kits SET primary_color=?, secondary_color=?, font_family=? WHERE username=?",
                              (primary_color, secondary_color, font_family, username))
            else:
                c.execute("INSERT INTO brand_kits (username, primary_color, secondary_color, font_family, logo_path) VALUES (?, ?, ?, ?, ?)",
                          (username, primary_color, secondary_color, font_family, logo_url))
            conn.commit()
            conn.close()
            return jsonify({"msg": "Brand kit saved", "logo_url": logo_url or ""}), 200
        except Exception as e:
            print('[ERROR] brand_kit POST:', e)
            return jsonify({"msg": "Failed to save brand kit"}), 500


@app.route('/media/logo/<filename>')
def serve_logo(filename):
    return send_from_directory(os.path.join('private_media', 'brand_logos'), filename)
# Helper to build prompt for marketing strategy
def build_strategy_prompt(form_data):
    prompt = (
        "You are an expert marketing strategist and creative director. Generate a marketing strategy as clean, ready-to-render HTML. "
        "Strictly include ONLY these 7 sections in order: "
        "1. Primary Goal, 2. Channels, 3. Key Performance Indicators (KPIs), 4. Tactics & Activities, 5. Budget Allocation (Estimated), 6. Team Roles & Responsibilities, 7. Timeline & Phasing. "
        "Do NOT include any other sections, titles, or boilerplate. Do NOT wrap the result in <html> or <body>. "
        
        "Design constraints (use if provided): apply brand colors and font where possible. "
        "Prefer inline, lightweight visuals (tables and simple inline SVG). Avoid external images or scripts. "
        
        "Primary Goal: concise 20–30 words. \n"
        "For list-like sections (Channels, KPIs, Tactics & Activities, Team Roles, Timeline & Phasing) use <ul> with <li>, starting each item with <strong>Label:</strong>. \n"
        
        "HTML structure rules for EACH of the 7 sections:\n"
        "1) Wrap each section in <div style=\"margin-top: 24px;\">.\n"
        "2) Section heading in <h4 style=\"font-weight:700;border-bottom:3px solid #e0e0e0;padding-bottom:8px;margin-bottom:12px;\">Title</h4>.\n"
        "3) Content in <p> and/or <ul>.\n"
        "4) Close the section <div>.\n"
        
        "VISUALS (MANDATORY): \n"
        "- In Budget Allocation: include BOTH a data table and a horizontal bar chart rendered as inline SVG. \n"
        "  • The table must list channels with numeric percentages that sum to 100%. \n"
        "  • The inline SVG should depict a stacked horizontal bar with segment widths proportional to the same percentages. Use brand primary/secondary colors; if not provided, use #E07A5F and #84A59D alternated. \n"
        "- In Timeline & Phasing: include a simple Gantt-like inline SVG illustrating phases across Month 1–3 (or as appropriate) as horizontal bars. \n"
        "- In KPIs: include a compact 2-column table of KPI name and target value. \n"
        
        "Respond ONLY with the HTML for these 7 sections. Do not include backticks. Start directly with the first <div>.\n"
        "--- Business Details ---\n"
    )
    for key, value in form_data.items():
        prompt += f"{key.replace('_', ' ').title()}: {value}\n"
    
    prompt += "\n--- End of Business Details ---"
    
    return prompt

@app.route('/api/predict_strategy', methods=['POST'])
def predict_strategy_api():
    data = request.get_json()
    print(f"[DEBUG] Received Strategy Prediction request with data: {data}")

    # Inject brand kit context if available
    try:
        username = session.get('username')
        if username:
            conn = sqlite3.connect(DB_PATH)
            c = conn.cursor()
            c.execute("SELECT primary_color, secondary_color, font_family FROM brand_kits WHERE username=?", (username,))
            row = c.fetchone()
            conn.close()
            if row:
                data = dict(data or {})
                data['brand_primary_color'] = row[0] or ''
                data['brand_secondary_color'] = row[1] or ''
                data['brand_font_family'] = row[2] or ''
    except Exception as e:
        print('[WARN] Could not inject brand kit into strategy prompt:', e)

    prompt = build_strategy_prompt(data)
    print(f"[DEBUG] Built prompt: {prompt}")

    try:
        # Use a supported Gemini model name (see ListModels output)
        model = genai.GenerativeModel("models/gemini-2.5-flash-lite")
        response = model.generate_content(prompt)
        strategy = response.text.strip()

        # Remove code block markers and 'html' prefix if present
        strategy = re.sub(r'^(```html|```|html\s*)', '', strategy, flags=re.IGNORECASE).strip()
        strategy = re.sub(r'```$', '', strategy).strip()

        print(f"[DEBUG] Cleaned Gemini response: {strategy}")
        return jsonify({"strategy": strategy}), 200
    except Exception as e:
        print("[ERROR] Gemini API error:", str(e))
        return jsonify({"msg": "Failed to generate strategy. Please try again later."}), 500

# Helper to build prompt for target audience
def build_audience_prompt(form_data):
    prompt = (
        "You are an expert in marketing and audience research. "
        "Given the following product or service details, predict the demographics of the most relevant and profitable target audience. "
        
        "You MUST ONLY generate the Demographics section, but structure the six core categories (Age, Gender, Income Level, Education, Occupation, and Location) as six separate numbered sections. "
        
        "Format the output strictly as HTML for direct web display. "
        
        # CRITICAL INSTRUCTIONS FOR STRUCTURE AND DETAIL:
        "You MUST follow this EXACT numbered and styled HTML structure for EACH of the six demographic categories:\n"
        
        # 1. ENFORCES SPACING between sections
        "1. Start with a <div> for the category. The <div> MUST have the following inline style: style=\"margin-top: 24px;\".\n"
        
        # 2. ENFORCES BOLD HEADINGS and structural line
        "2. Inside the div, use an <h4> tag for the headline. The headline text MUST be wrapped in a <strong> tag (e.g., <h4><strong>1. Age</strong></h4>). The <h4> tag MUST have the following inline style: style=\"font-weight: 700; border-bottom: 3px solid #e0e0e0; padding-bottom: 8px; margin-bottom: 12px;\".\n"
        
        # 3. ENFORCES DETAILED DESCRIPTION
        "3. After the headline, use a single <p> tag for the description. The description MUST be detailed, consisting of at least 20-30 words of informative text.\n"
        
        # 4. Closing Tag
        "4. Close the <div>.\n"
        
        # INSTRUCTIONS FOR HIGHLIGHTING:
        "You MUST wrap the key descriptive phrases in the description (like 'discretionary income', 'values longevity') in <strong> tags to highlight them. "
        
        # Clarification: Do NOT include the category label (e.g., 'Age:') inside the <p> tag, as the number and headline will serve that purpose.

        "The final output MUST include all six categories, starting with '1. Age' and ending with '6. Location'. "
        
        "Here are the product details:\n"
    )
    for key, value in form_data.items():
        prompt += f"{key}: {value}\n"
        
    prompt += (
        "Generate ONLY the HTML content for the six categories, starting immediately with the <div> for '1. Age'. "
        "Respond ONLY with the complete, structured HTML content."
    )
    return prompt

@app.route('/api/predict_audience', methods=['POST'])
def predict_audience_api():
    data = request.get_json()
    print(f"[DEBUG] Received Audience Prediction request with data: {data}")

    prompt = build_audience_prompt(data)
    print(f"[DEBUG] Built audience prompt: {prompt}")

    try:
        model = genai.GenerativeModel("models/gemini-2.5-flash-lite")
        response = model.generate_content(prompt)
        
        audience_html = response.text.strip()
        # Remove code block markers and 'html' prefix if present
        audience_html = re.sub(r'^(```html|```|html\s*)', '', audience_html, flags=re.IGNORECASE).strip()
        audience_html = re.sub(r'```$', '', audience_html).strip()

        print(f"[DEBUG] Cleaned Gemini audience response: {audience_html}")
        return jsonify({"audience": audience_html}), 200
    except Exception as e:
        print("[ERROR] Gemini API error (audience):", str(e))
        return jsonify({"msg": "Failed to predict audience. Please try again later."}), 500
    
# This is the entry point for running the application
if __name__ == '__main__':
    # We set the port to 5001 because the frontend JS is hardcoded to call it.
    app.run(debug=True, port=5001)