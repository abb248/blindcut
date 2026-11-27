"""Seed 56 curated, non-cliche prompts across all 8 categories and 4 interaction types."""

from __future__ import annotations

from typing import Any

from psycopg.types.json import Jsonb

from app.db import get_connection

SEED_PROMPTS: list[dict[str, Any]] = [
    # ===================== 12 VISUAL QUAD PROMPTS =====================
    {
        "slug": "vq_midnight_surface",
        "category_id": "atmosphere_light",
        "prompt_type": "visual_quad",
        "payload": {
            "prompt": "Gece yarısı eline alıp sıkmak isteyeceğin yüzeyi seç.",
            "options": [
                {
                    "id": "basalt",
                    "label": "Islak Bazalt",
                    "texture": "basalt",
                    "colors": ["#11151c", "#212d40", "#364156"],
                    "axis_delta": {"atmosphere_light": -0.85, "tension_risk": 0.45, "emotional_depth": 0.45},
                },
                {
                    "id": "velvet",
                    "label": "Eski Kadife & Pirinç",
                    "texture": "velvet",
                    "colors": ["#3b1f2b", "#7a3b2e", "#d4a373"],
                    "axis_delta": {"atmosphere_light": 0.25, "emotional_depth": 0.70, "social_warmth": 0.50},
                },
                {
                    "id": "neon_glass",
                    "label": "Kırık Neon Cam",
                    "texture": "neon",
                    "colors": ["#120924", "#7b2cbf", "#00f5d4"],
                    "axis_delta": {"atmosphere_light": -0.50, "order_chaos": 0.75, "escapism_realism": 0.65},
                },
                {
                    "id": "marble",
                    "label": "Gün Işığı Mermeri",
                    "texture": "marble",
                    "colors": ["#e9ecef", "#ced4da", "#f8edeb"],
                    "axis_delta": {"atmosphere_light": 0.85, "order_chaos": -0.75, "tension_risk": -0.50},
                },
            ],
        },
    },
    {
        "slug": "vq_room_light",
        "category_id": "atmosphere_light",
        "prompt_type": "visual_quad",
        "payload": {
            "prompt": "Şu an sadece 10 dakika oturacağın odanın ışığı hangisi?",
            "options": [
                {
                    "id": "sodium",
                    "label": "Sarı Sokak Lambası",
                    "texture": "glow",
                    "colors": ["#14110f", "#7f4f24", "#e09f3e"],
                    "axis_delta": {"atmosphere_light": -0.35, "emotional_depth": 0.60, "patience_pacing": -0.45},
                },
                {
                    "id": "fluorescent",
                    "label": "Soğuk Floresan",
                    "texture": "grid",
                    "colors": ["#0f1c24", "#3d5a6c", "#b8e1ff"],
                    "axis_delta": {"atmosphere_light": -0.20, "cognitive_mystery": 0.65, "social_warmth": -0.60},
                },
                {
                    "id": "sunbeam",
                    "label": "Pencereden Tozlu Güneş",
                    "texture": "rays",
                    "colors": ["#fefae0", "#faedcd", "#d4a373"],
                    "axis_delta": {"atmosphere_light": 0.80, "social_warmth": 0.55, "tension_risk": -0.55},
                },
                {
                    "id": "crimson",
                    "label": "Karanlık Oda Kırmızısı",
                    "texture": "vignette",
                    "colors": ["#140406", "#590d22", "#c9184a"],
                    "axis_delta": {"atmosphere_light": -0.80, "tension_risk": 0.75, "order_chaos": 0.40},
                },
            ],
        },
    },
    {
        "slug": "vq_sky_horizon",
        "category_id": "escapism_realism",
        "prompt_type": "visual_quad",
        "payload": {
            "prompt": "Başını kaldırdığında seni en çok içine çeken gökyüzü.",
            "options": [
                {
                    "id": "nebula",
                    "label": "Mor Bulutsu",
                    "texture": "nebula",
                    "colors": ["#0b091a", "#3a0ca3", "#4cc9f0"],
                    "axis_delta": {"escapism_realism": 0.90, "cognitive_mystery": 0.45},
                },
                {
                    "id": "overcast",
                    "label": "Gri Kurşun Bulutlar",
                    "texture": "fog",
                    "colors": ["#2b2d42", "#6c757d", "#adb5bd"],
                    "axis_delta": {"escapism_realism": -0.70, "emotional_depth": 0.55, "atmosphere_light": -0.45},
                },
                {
                    "id": "sunset_heat",
                    "label": "Kavurucu Çöl Gün Batımı",
                    "texture": "horizon",
                    "colors": ["#370617", "#dc2f02", "#ffba08"],
                    "axis_delta": {"patience_pacing": 0.55, "tension_risk": 0.45, "escapism_realism": 0.35},
                },
                {
                    "id": "clear_morning",
                    "label": "Berrak Sabah Mavisi",
                    "texture": "rays",
                    "colors": ["#90e0ef", "#caf0f8", "#ffffff"],
                    "axis_delta": {"atmosphere_light": 0.85, "social_warmth": 0.50, "tension_risk": -0.60},
                },
            ],
        },
    },
    {
        "slug": "vq_doorway",
        "category_id": "cognitive_mystery",
        "prompt_type": "visual_quad",
        "payload": {
            "prompt": "Hiç düşünmeden açacağın kapı.",
            "options": [
                {
                    "id": "steel_hatch",
                    "label": "Numaralı Çelik Kapak",
                    "texture": "grid",
                    "colors": ["#1b263b", "#415a77", "#778da9"],
                    "axis_delta": {"cognitive_mystery": 0.80, "tension_risk": 0.55, "escapism_realism": 0.45},
                },
                {
                    "id": "wooden_arch",
                    "label": "Sarmaşıklı Ahşap Kemer",
                    "texture": "velvet",
                    "colors": ["#1b4332", "#40916c", "#d8f3dc"],
                    "axis_delta": {"escapism_realism": 0.65, "social_warmth": 0.45, "tension_risk": -0.45},
                },
                {
                    "id": "red_curtain",
                    "label": "Ağır Kırmızı Perde",
                    "texture": "vignette",
                    "colors": ["#240008", "#800f2f", "#ff4d6d"],
                    "axis_delta": {"order_chaos": 0.70, "cognitive_mystery": 0.60, "emotional_depth": 0.45},
                },
                {
                    "id": "glass_revolving",
                    "label": "Şeffaf Döner Cam",
                    "texture": "marble",
                    "colors": ["#dee2e6", "#adb5bd", "#495057"],
                    "axis_delta": {"order_chaos": -0.65, "escapism_realism": -0.55, "patience_pacing": 0.35},
                },
            ],
        },
    },
    {
        "slug": "vq_geometry_mood",
        "category_id": "order_chaos",
        "prompt_type": "visual_quad",
        "payload": {
            "prompt": "Gözünü en uzun süre üzerinde tutmak istediğin desen.",
            "options": [
                {
                    "id": "strict_grid",
                    "label": "Kusursuz Izgara",
                    "texture": "grid",
                    "colors": ["#14213d", "#fca311", "#e5e5e5"],
                    "axis_delta": {"order_chaos": -0.85, "cognitive_mystery": 0.40},
                },
                {
                    "id": "glitch_static",
                    "label": "Bozuk Sinyal",
                    "texture": "neon",
                    "colors": ["#0d0d0d", "#ff006e", "#3a86ff"],
                    "axis_delta": {"order_chaos": 0.90, "patience_pacing": 0.55, "tension_risk": 0.45},
                },
                {
                    "id": "organic_fog",
                    "label": "Dağılan Mürekkep",
                    "texture": "fog",
                    "colors": ["#101419", "#34495e", "#95a5a6"],
                    "axis_delta": {"emotional_depth": 0.65, "patience_pacing": -0.60, "order_chaos": 0.25},
                },
                {
                    "id": "warm_rings",
                    "label": "Eşmerkezli Sıcak Halkalar",
                    "texture": "glow",
                    "colors": ["#2f1b0c", "#bc6c25", "#dda15e"],
                    "axis_delta": {"social_warmth": 0.65, "order_chaos": -0.45, "tension_risk": -0.50},
                },
            ],
        },
    },
    {
        "slug": "vq_weather_window",
        "category_id": "emotional_depth",
        "prompt_type": "visual_quad",
        "payload": {
            "prompt": "Cama vuran hava durumu şu an ruh halini yansıtsa hangisi olurdu?",
            "options": [
                {
                    "id": "heavy_rain",
                    "label": "Gece Sağanağı",
                    "texture": "basalt",
                    "colors": ["#0b132b", "#1c2541", "#5bc0be"],
                    "axis_delta": {"emotional_depth": 0.75, "atmosphere_light": -0.70, "social_warmth": -0.40},
                },
                {
                    "id": "lightning",
                    "label": "Şimşekli Fırtına",
                    "texture": "neon",
                    "colors": ["#10002b", "#5a189a", "#e0aaff"],
                    "axis_delta": {"tension_risk": 0.85, "patience_pacing": 0.70},
                },
                {
                    "id": "snow_silence",
                    "label": "Sessiz Kar Örtüsü",
                    "texture": "marble",
                    "colors": ["#caf0f8", "#edf2f4", "#8d99ae"],
                    "axis_delta": {"patience_pacing": -0.75, "emotional_depth": 0.55, "tension_risk": -0.35},
                },
                {
                    "id": "summer_breeze",
                    "label": "Altın İkindi Esintisi",
                    "texture": "rays",
                    "colors": ["#ffedd8", "#f3d5b5", "#e7bc91"],
                    "axis_delta": {"social_warmth": 0.75, "emotional_depth": -0.45, "atmosphere_light": 0.75},
                },
            ],
        },
    },
    {
        "slug": "vq_sound_visual",
        "category_id": "patience_pacing",
        "prompt_type": "visual_quad",
        "payload": {
            "prompt": "Bir sesi renk olarak görebilseydin hangisini dinlemek isterdin?",
            "options": [
                {
                    "id": "sub_bass",
                    "label": "Derin Bas Titreşimi",
                    "texture": "vignette",
                    "colors": ["#0d0d12", "#2b193d", "#ef233c"],
                    "axis_delta": {"patience_pacing": 0.75, "tension_risk": 0.65},
                },
                {
                    "id": "vinyl_crackle",
                    "label": "Eski Plak Cızırtısı",
                    "texture": "glow",
                    "colors": ["#22181c", "#8d5b4c", "#e6ccb2"],
                    "axis_delta": {"patience_pacing": -0.65, "emotional_depth": 0.60, "social_warmth": 0.35},
                },
                {
                    "id": "synth_arpeggio",
                    "label": "Hızlı Synth Dalgaları",
                    "texture": "neon",
                    "colors": ["#090b1a", "#00bbf9", "#f15bb5"],
                    "axis_delta": {"patience_pacing": 0.65, "escapism_realism": 0.70, "order_chaos": 0.35},
                },
                {
                    "id": "acoustic_room",
                    "label": "Güneşli Oda Akustiği",
                    "texture": "rays",
                    "colors": ["#f6f4d2", "#cbdfbd", "#d4e09b"],
                    "axis_delta": {"patience_pacing": -0.25, "social_warmth": 0.70, "tension_risk": -0.60},
                },
            ],
        },
    },
    {
        "slug": "vq_table_seat",
        "category_id": "social_warmth",
        "prompt_type": "visual_quad",
        "payload": {
            "prompt": "Bu gece bir masaya oturacaksın — atmosferi seç.",
            "options": [
                {
                    "id": "noisy_bistro",
                    "label": "Kalabalık Sıcak Masa",
                    "texture": "glow",
                    "colors": ["#3c1518", "#a44200", "#f2f3ae"],
                    "axis_delta": {"social_warmth": 0.90, "emotional_depth": -0.30, "atmosphere_light": 0.45},
                },
                {
                    "id": "corner_booth",
                    "label": "Loş Köşe Kabini",
                    "texture": "velvet",
                    "colors": ["#161a1d", "#660708", "#ba181b"],
                    "axis_delta": {"social_warmth": -0.35, "cognitive_mystery": 0.55, "tension_risk": 0.40},
                },
                {
                    "id": "rooftop_alone",
                    "label": "Boş Teras Korkuluğu",
                    "texture": "basalt",
                    "colors": ["#0d1b2a", "#1b263b", "#415a77"],
                    "axis_delta": {"social_warmth": -0.85, "emotional_depth": 0.65, "patience_pacing": -0.50},
                },
                {
                    "id": "neon_diner",
                    "label": "04:00 Otoyol Lokantası",
                    "texture": "neon",
                    "colors": ["#101926", "#e63946", "#457b9d"],
                    "axis_delta": {"social_warmth": 0.15, "order_chaos": 0.55, "atmosphere_light": -0.35},
                },
            ],
        },
    },
    {
        "slug": "vq_object_pocket",
        "category_id": "tension_risk",
        "prompt_type": "visual_quad",
        "payload": {
            "prompt": "Cebinde şu an tek bir nesne bulsan hangisi hoşuna giderdi?",
            "options": [
                {
                    "id": "brass_compass",
                    "label": "Pusula",
                    "texture": "glow",
                    "colors": ["#1d2d44", "#b08968", "#ede0d4"],
                    "axis_delta": {"escapism_realism": 0.65, "tension_risk": 0.30, "cognitive_mystery": 0.45},
                },
                {
                    "id": "loaded_die",
                    "label": "Tek Zar",
                    "texture": "vignette",
                    "colors": ["#1a090d", "#9b2226", "#ee9b00"],
                    "axis_delta": {"tension_risk": 0.80, "order_chaos": 0.65, "patience_pacing": 0.45},
                },
                {
                    "id": "folded_photo",
                    "label": "Katlı Eski Fotoğraf",
                    "texture": "velvet",
                    "colors": ["#2b2118", "#7f5539", "#ddb892"],
                    "axis_delta": {"emotional_depth": 0.80, "escapism_realism": -0.50},
                },
                {
                    "id": "clean_keycard",
                    "label": "İsimsiz Manyetik Kart",
                    "texture": "grid",
                    "colors": ["#0b132b", "#3a506b", "#6fffe9"],
                    "axis_delta": {"cognitive_mystery": 0.80, "tension_risk": 0.55, "order_chaos": -0.30},
                },
            ],
        },
    },
    {
        "slug": "vq_city_fabric",
        "category_id": "escapism_realism",
        "prompt_type": "visual_quad",
        "payload": {
            "prompt": "Kaybolmak istediğin harita dokusu hangisi?",
            "options": [
                {
                    "id": "megacity",
                    "label": "Yağmurlu Gökdelen Kanyonu",
                    "texture": "neon",
                    "colors": ["#0a0e17", "#1d3557", "#00f5d4"],
                    "axis_delta": {"escapism_realism": 0.70, "atmosphere_light": -0.70, "tension_risk": 0.45},
                },
                {
                    "id": "old_alley",
                    "label": "Taş Arka Sokak",
                    "texture": "basalt",
                    "colors": ["#22223b", "#4a4e69", "#c9ada7"],
                    "axis_delta": {"escapism_realism": -0.70, "emotional_depth": 0.55, "cognitive_mystery": 0.35},
                },
                {
                    "id": "endless_desert",
                    "label": "Sonsuz Tuz Çölü",
                    "texture": "horizon",
                    "colors": ["#582f0e", "#c2c5aa", "#f4f1de"],
                    "axis_delta": {"patience_pacing": -0.55, "escapism_realism": 0.60, "social_warmth": -0.60},
                },
                {
                    "id": "coastal_town",
                    "label": "Renkli Sahil Kasabası",
                    "texture": "rays",
                    "colors": ["#0077b6", "#ffd166", "#fefae0"],
                    "axis_delta": {"social_warmth": 0.75, "atmosphere_light": 0.80, "tension_risk": -0.60},
                },
            ],
        },
    },
    {
        "slug": "vq_mirror_state",
        "category_id": "cognitive_mystery",
        "prompt_type": "visual_quad",
        "payload": {
            "prompt": "Aynaya baktığında cam nasıl dursun?",
            "options": [
                {
                    "id": "cracked_prism",
                    "label": "Çoklu Prizma Çatlağı",
                    "texture": "neon",
                    "colors": ["#141414", "#9d4edd", "#48bfe3"],
                    "axis_delta": {"cognitive_mystery": 0.85, "order_chaos": 0.70},
                },
                {
                    "id": "steamed_blur",
                    "label": "Buharlı & Silik",
                    "texture": "fog",
                    "colors": ["#2b2d42", "#8d99ae", "#edf2f4"],
                    "axis_delta": {"emotional_depth": 0.70, "patience_pacing": -0.50},
                },
                {
                    "id": "sharp_clean",
                    "label": "Bıçak Gibi Net",
                    "texture": "marble",
                    "colors": ["#212529", "#adb5bd", "#f8f9fa"],
                    "axis_delta": {"order_chaos": -0.80, "escapism_realism": -0.60},
                },
                {
                    "id": "golden_antique",
                    "label": "Sararmış Antika Çerçeve",
                    "texture": "glow",
                    "colors": ["#3d2b1f", "#9c6644", "#e6ccb2"],
                    "axis_delta": {"emotional_depth": 0.55, "escapism_realism": 0.35, "social_warmth": 0.30},
                },
            ],
        },
    },
    {
        "slug": "vq_palette_instinct",
        "category_id": "order_chaos",
        "prompt_type": "visual_quad",
        "payload": {
            "prompt": "Bu gecenin sinematik renk paletini tek tıkla seç.",
            "options": [
                {
                    "id": "wes_pastel",
                    "label": "Pastel Simetri",
                    "texture": "rays",
                    "colors": ["#f4a261", "#e9c46a", "#2a9d8f"],
                    "axis_delta": {"order_chaos": -0.55, "social_warmth": 0.65, "atmosphere_light": 0.70},
                },
                {
                    "id": "fincher_green",
                    "label": "Kirli Yeşil & Kömür",
                    "texture": "basalt",
                    "colors": ["#0d1312", "#283618", "#606c38"],
                    "axis_delta": {"atmosphere_light": -0.80, "cognitive_mystery": 0.75, "tension_risk": 0.65},
                },
                {
                    "id": "cyber_magenta",
                    "label": "Gece Elektrik",
                    "texture": "neon",
                    "colors": ["#0b0719", "#ff007f", "#00e5ff"],
                    "axis_delta": {"escapism_realism": 0.80, "patience_pacing": 0.60, "order_chaos": 0.55},
                },
                {
                    "id": "autumn_cinema",
                    "label": "Sıcak Kehribar",
                    "texture": "velvet",
                    "colors": ["#2b1205", "#bb3e03", "#ee9b00"],
                    "axis_delta": {"emotional_depth": 0.65, "social_warmth": 0.50, "atmosphere_light": 0.15},
                },
            ],
        },
    },
    # ===================== 6 UNIQUE MICRO-GAMES =====================
    {
        "slug": "mg_patience_99",
        "category_id": "patience_pacing",
        "prompt_type": "minigame",
        "payload": {
            "game": "patience_99",
            "title": "Sıradaki sinyal hazırlanıyor...",
            "subtitle": "Lütfen bağlantının tamamlanmasını bekle.",
            "auto_complete_ms": 6500,
        },
    },
    {
        "slug": "mg_balloon_risk",
        "category_id": "tension_risk",
        "prompt_type": "minigame",
        "payload": {
            "game": "balloon_risk",
            "title": "Basılı tut ve şişir",
            "subtitle": "Ne zaman patlayacağını bilmiyorsun. Tam istediğin an bırak.",
        },
    },
    {
        "slug": "mg_pulse_tempo",
        "category_id": "patience_pacing",
        "prompt_type": "minigame",
        "payload": {
            "game": "pulse_tempo",
            "title": "Hangi nabız şu an sana daha yakın?",
            "subtitle": "Gözünü 2 saniye iki ritimde gezdir, içgüdünle seç.",
        },
    },
    {
        "slug": "mg_dodge_confront",
        "category_id": "tension_risk",
        "prompt_type": "minigame",
        "payload": {
            "game": "dodge_confront",
            "title": "Bir şey yaklaşıyor",
            "subtitle": "Üstüne tıklayıp parçalayabilir ya da yana kayıp geçmesine izin verebilirsin.",
        },
    },
    {
        "slug": "mg_dark_lantern",
        "category_id": "cognitive_mystery",
        "prompt_type": "minigame",
        "payload": {
            "game": "dark_lantern",
            "title": "Karanlıkta 3 iz saklı",
            "subtitle": "Fenerle aramak zorunda değilsin — istediğin an geçebilirsin.",
        },
    },
    {
        "slug": "mg_chaos_symmetry",
        "category_id": "order_chaos",
        "prompt_type": "minigame",
        "payload": {
            "game": "chaos_symmetry",
            "title": "Bu çerçeveler yamuk duruyor",
            "subtitle": "Düzeltmek için tıklayabilir ya da olduğu gibi bırakıp geçebilirsin.",
        },
    },
    # ===================== 24 RAPID REFLEX PAIRS =====================
    {
        "slug": "rp_silence_noise",
        "category_id": "patience_pacing",
        "prompt_type": "reflex_pair",
        "payload": {
            "duration_ms": 2800,
            "left": {"id": "silence", "label": "Sessizlik", "axis_delta": {"patience_pacing": -0.75, "social_warmth": -0.35}},
            "right": {"id": "noise", "label": "Yüksek Ritim", "axis_delta": {"patience_pacing": 0.80, "tension_risk": 0.35}},
        },
    },
    {
        "slug": "rp_rain_neon",
        "category_id": "atmosphere_light",
        "prompt_type": "reflex_pair",
        "payload": {
            "duration_ms": 2800,
            "left": {"id": "rain", "label": "Yağmurlu Sokak", "axis_delta": {"atmosphere_light": -0.65, "emotional_depth": 0.55}},
            "right": {"id": "sun", "label": "Sıcak Gün Işığı", "axis_delta": {"atmosphere_light": 0.80, "social_warmth": 0.45}},
        },
    },
    {
        "slug": "rp_escape_shelter",
        "category_id": "escapism_realism",
        "prompt_type": "reflex_pair",
        "payload": {
            "duration_ms": 2800,
            "left": {"id": "escape", "label": "Başka Bir Evren", "axis_delta": {"escapism_realism": 0.85, "patience_pacing": 0.25}},
            "right": {"id": "shelter", "label": "Gerçek Hayat", "axis_delta": {"escapism_realism": -0.80, "emotional_depth": 0.40}},
        },
    },
    {
        "slug": "rp_puzzle_flow",
        "category_id": "cognitive_mystery",
        "prompt_type": "reflex_pair",
        "payload": {
            "duration_ms": 2800,
            "left": {"id": "puzzle", "label": "Çözülecek Sır", "axis_delta": {"cognitive_mystery": 0.85, "tension_risk": 0.30}},
            "right": {"id": "flow", "label": "Kafayı Boşalt", "axis_delta": {"cognitive_mystery": -0.85, "tension_risk": -0.35}},
        },
    },
    {
        "slug": "rp_order_chaos",
        "category_id": "order_chaos",
        "prompt_type": "reflex_pair",
        "payload": {
            "duration_ms": 2800,
            "left": {"id": "order", "label": "Kusursuz Plan", "axis_delta": {"order_chaos": -0.80, "cognitive_mystery": 0.35}},
            "right": {"id": "chaos", "label": "Kontrolsüz Kaos", "axis_delta": {"order_chaos": 0.85, "patience_pacing": 0.40}},
        },
    },
    {
        "slug": "rp_alone_crowd",
        "category_id": "social_warmth",
        "prompt_type": "reflex_pair",
        "payload": {
            "duration_ms": 2800,
            "left": {"id": "alone", "label": "Tek Başınalık", "axis_delta": {"social_warmth": -0.85, "emotional_depth": 0.40}},
            "right": {"id": "crowd", "label": "Ekip Ruhu", "axis_delta": {"social_warmth": 0.85, "patience_pacing": 0.25}},
        },
    },
    {
        "slug": "rp_cry_laugh",
        "category_id": "emotional_depth",
        "prompt_type": "reflex_pair",
        "payload": {
            "duration_ms": 2800,
            "left": {"id": "deep", "label": "İçine İşlesin", "axis_delta": {"emotional_depth": 0.85, "patience_pacing": -0.30}},
            "right": {"id": "witty", "label": "Zekice Güldürsün", "axis_delta": {"emotional_depth": -0.70, "social_warmth": 0.55}},
        },
    },
    {
        "slug": "rp_safe_edge",
        "category_id": "tension_risk",
        "prompt_type": "reflex_pair",
        "payload": {
            "duration_ms": 2800,
            "left": {"id": "safe", "label": "Huzurlu Liman", "axis_delta": {"tension_risk": -0.85, "atmosphere_light": 0.35}},
            "right": {"id": "edge", "label": "Bıçak Sırtı", "axis_delta": {"tension_risk": 0.90, "atmosphere_light": -0.35}},
        },
    },
    {
        "slug": "rp_cassette_hologram",
        "category_id": "escapism_realism",
        "prompt_type": "reflex_pair",
        "payload": {
            "duration_ms": 2800,
            "left": {"id": "cassette", "label": "Eski Kaset", "axis_delta": {"escapism_realism": -0.45, "emotional_depth": 0.55}},
            "right": {"id": "hologram", "label": "Hologram", "axis_delta": {"escapism_realism": 0.85, "cognitive_mystery": 0.35}},
        },
    },
    {
        "slug": "rp_3am_noon",
        "category_id": "atmosphere_light",
        "prompt_type": "reflex_pair",
        "payload": {
            "duration_ms": 2800,
            "left": {"id": "3am", "label": "Saat 03:00", "axis_delta": {"atmosphere_light": -0.85, "social_warmth": -0.35}},
            "right": {"id": "noon", "label": "Öğlen 13:00", "axis_delta": {"atmosphere_light": 0.80, "patience_pacing": 0.25}},
        },
    },
    {
        "slug": "rp_whisper_explosion",
        "category_id": "patience_pacing",
        "prompt_type": "reflex_pair",
        "payload": {
            "duration_ms": 2800,
            "left": {"id": "whisper", "label": "Fısıltı", "axis_delta": {"patience_pacing": -0.75, "cognitive_mystery": 0.45}},
            "right": {"id": "explosion", "label": "Kıvılcım", "axis_delta": {"patience_pacing": 0.80, "tension_risk": 0.45}},
        },
    },
    {
        "slug": "rp_labyrinth_highway",
        "category_id": "cognitive_mystery",
        "prompt_type": "reflex_pair",
        "payload": {
            "duration_ms": 2800,
            "left": {"id": "labyrinth", "label": "Labirent", "axis_delta": {"cognitive_mystery": 0.85, "order_chaos": 0.35}},
            "right": {"id": "highway", "label": "Düz Otoyol", "axis_delta": {"cognitive_mystery": -0.70, "patience_pacing": 0.50}},
        },
    },
    {
        "slug": "rp_mask_bare",
        "category_id": "order_chaos",
        "prompt_type": "reflex_pair",
        "payload": {
            "duration_ms": 2800,
            "left": {"id": "mask", "label": "Sürreal Maske", "axis_delta": {"order_chaos": 0.75, "escapism_realism": 0.50}},
            "right": {"id": "bare", "label": "Çıplak Gerçek", "axis_delta": {"order_chaos": -0.55, "escapism_realism": -0.70}},
        },
    },
    {
        "slug": "rp_fire_ice",
        "category_id": "emotional_depth",
        "prompt_type": "reflex_pair",
        "payload": {
            "duration_ms": 2800,
            "left": {"id": "fire", "label": "Şömine Sıcaklığı", "axis_delta": {"social_warmth": 0.75, "atmosphere_light": 0.40}},
            "right": {"id": "ice", "label": "Buz Gibi Mesafe", "axis_delta": {"social_warmth": -0.65, "atmosphere_light": -0.65, "tension_risk": 0.35}},
        },
    },
    {
        "slug": "rp_sprint_drift",
        "category_id": "patience_pacing",
        "prompt_type": "reflex_pair",
        "payload": {
            "duration_ms": 2800,
            "left": {"id": "sprint", "label": "Koşmak", "axis_delta": {"patience_pacing": 0.85, "tension_risk": 0.45}},
            "right": {"id": "drift", "label": "Sürüklenmek", "axis_delta": {"patience_pacing": -0.80, "emotional_depth": 0.45}},
        },
    },
    {
        "slug": "rp_chess_poker",
        "category_id": "tension_risk",
        "prompt_type": "reflex_pair",
        "payload": {
            "duration_ms": 2800,
            "left": {"id": "chess", "label": "Satranç", "axis_delta": {"order_chaos": -0.70, "cognitive_mystery": 0.65}},
            "right": {"id": "poker", "label": "Blöf & Şans", "axis_delta": {"tension_risk": 0.75, "order_chaos": 0.50}},
        },
    },
    {
        "slug": "rp_root_wings",
        "category_id": "escapism_realism",
        "prompt_type": "reflex_pair",
        "payload": {
            "duration_ms": 2800,
            "left": {"id": "root", "label": "Kök Salmak", "axis_delta": {"escapism_realism": -0.65, "social_warmth": 0.55}},
            "right": {"id": "wings", "label": "Uzaklaşmak", "axis_delta": {"escapism_realism": 0.75, "social_warmth": -0.35}},
        },
    },
    {
        "slug": "rp_irony_sincere",
        "category_id": "emotional_depth",
        "prompt_type": "reflex_pair",
        "payload": {
            "duration_ms": 2800,
            "left": {"id": "irony", "label": "Kara Mizah", "axis_delta": {"order_chaos": 0.60, "emotional_depth": -0.45}},
            "right": {"id": "sincere", "label": "Saf Samimiyet", "axis_delta": {"emotional_depth": 0.75, "social_warmth": 0.55}},
        },
    },
    {
        "slug": "rp_fog_laser",
        "category_id": "atmosphere_light",
        "prompt_type": "reflex_pair",
        "payload": {
            "duration_ms": 2800,
            "left": {"id": "fog", "label": "Yoğun Sis", "axis_delta": {"cognitive_mystery": 0.65, "patience_pacing": -0.45}},
            "right": {"id": "laser", "label": "Keskin Lazer", "axis_delta": {"patience_pacing": 0.65, "escapism_realism": 0.55}},
        },
    },
    {
        "slug": "rp_banter_monologue",
        "category_id": "social_warmth",
        "prompt_type": "reflex_pair",
        "payload": {
            "duration_ms": 2800,
            "left": {"id": "banter", "label": "Hızlı Atışma", "axis_delta": {"social_warmth": 0.80, "patience_pacing": 0.45}},
            "right": {"id": "monologue", "label": "İç Ses", "axis_delta": {"social_warmth": -0.75, "emotional_depth": 0.65}},
        },
    },
    {
        "slug": "rp_twist_closure",
        "category_id": "cognitive_mystery",
        "prompt_type": "reflex_pair",
        "payload": {
            "duration_ms": 2800,
            "left": {"id": "twist", "label": "Sarsıcı Ters Köşe", "axis_delta": {"cognitive_mystery": 0.80, "tension_risk": 0.55}},
            "right": {"id": "closure", "label": "Tatmin Eden Son", "axis_delta": {"tension_risk": -0.55, "order_chaos": -0.55}},
        },
    },
    {
        "slug": "rp_neon_candle",
        "category_id": "atmosphere_light",
        "prompt_type": "reflex_pair",
        "payload": {
            "duration_ms": 2800,
            "left": {"id": "neon", "label": "Neon Işığı", "axis_delta": {"escapism_realism": 0.65, "atmosphere_light": -0.45}},
            "right": {"id": "candle", "label": "Mum Işığı", "axis_delta": {"emotional_depth": 0.60, "social_warmth": 0.40}},
        },
    },
    {
        "slug": "rp_rebel_stoic",
        "category_id": "order_chaos",
        "prompt_type": "reflex_pair",
        "payload": {
            "duration_ms": 2800,
            "left": {"id": "rebel", "label": "Kural Yıkmak", "axis_delta": {"order_chaos": 0.80, "tension_risk": 0.45}},
            "right": {"id": "stoic", "label": "Soğukkanlı Denge", "axis_delta": {"order_chaos": -0.75, "patience_pacing": -0.35}},
        },
    },
    {
        "slug": "rp_spark_ember",
        "category_id": "tension_risk",
        "prompt_type": "reflex_pair",
        "payload": {
            "duration_ms": 2800,
            "left": {"id": "spark", "label": "Ani Adrenalin", "axis_delta": {"tension_risk": 0.80, "patience_pacing": 0.70}},
            "right": {"id": "ember", "label": "Yavaş Yanan Kor", "axis_delta": {"patience_pacing": -0.70, "emotional_depth": 0.65}},
        },
    },
    # ===================== 14 SURREAL FILL-IN-THE-BLANK PROMPTS =====================
    {
        "slug": "fb_train_window",
        "category_id": "escapism_realism",
        "prompt_type": "fill_blank",
        "payload": {
            "before": "Saat 03:14. Boş bir trende camdan dışarı baktığında, karanlıkta tam olarak",
            "after": "geçmesini isterdin.",
            "placeholder": "sisli bir orman, uzay gemisi, eski bir arkadaş...",
        },
    },
    {
        "slug": "fb_old_suitcase",
        "category_id": "emotional_depth",
        "prompt_type": "fill_blank",
        "payload": {
            "before": "Tavan arasındaki eski bavulun gizli gözünden",
            "after": "çıksaydı hiç şaşırmazdın.",
            "placeholder": "eski bir kaset, yabancı pasaport, kırık saat...",
        },
    },
    {
        "slug": "fb_elevator_99",
        "category_id": "cognitive_mystery",
        "prompt_type": "fill_blank",
        "payload": {
            "before": "Asansör haritada olmayan 99. katta durdu. Kapı açıldığında içeride sadece",
            "after": "vardı.",
            "placeholder": "sonsuz bir kütüphane, yağmur, tek bir sandalye...",
        },
    },
    {
        "slug": "fb_phone_3am",
        "category_id": "social_warmth",
        "prompt_type": "fill_blank",
        "payload": {
            "before": "Gece yarısı bilinmeyen bir numaradan tek kelimelik bir mesaj geldi:",
            "after": "yazıyordu.",
            "placeholder": "kaç, hatırla, hazır mısın, gülüyorum...",
        },
    },
    {
        "slug": "fb_sound_erase",
        "category_id": "atmosphere_light",
        "prompt_type": "fill_blank",
        "payload": {
            "before": "Şu an dünyadaki tüm sesleri kapatıp sadece",
            "after": "sesini bırakabilirsin.",
            "placeholder": "yağmur, şehir uğultusu, caz, motor sesi...",
        },
    },
    {
        "slug": "fb_weather_invention",
        "category_id": "order_chaos",
        "prompt_type": "fill_blank",
        "payload": {
            "before": "Bugün gökyüzünden yağmur yerine",
            "after": "yağsa tam bu geceye yakışırdı.",
            "placeholder": "kıvılcım, konfeti, kül, yıldız tozu...",
        },
    },
    {
        "slug": "fb_city_erase",
        "category_id": "tension_risk",
        "prompt_type": "fill_blank",
        "payload": {
            "before": "Şehirdeki tüm ışıklar 10 dakikalığına kesildi. İlk hissettiğin şey",
            "after": "olurdu.",
            "placeholder": "heyecan, huzur, paranoya, özgürlük...",
        },
    },
    {
        "slug": "fb_time_pause",
        "category_id": "patience_pacing",
        "prompt_type": "fill_blank",
        "payload": {
            "before": "Zamanı 1 saatliğine dondurabilsen o saati",
            "after": "yaparak geçirirdin.",
            "placeholder": "hızlı araba sürmek, yürümek, gizli yerlere girmek...",
        },
    },
    {
        "slug": "fb_book_title",
        "category_id": "emotional_depth",
        "prompt_type": "fill_blank",
        "payload": {
            "before": "Bugünün hayatını tek bir bölüm başlığıyla özetlesen adı",
            "after": "olurdu.",
            "placeholder": "fırtına öncesi, kayıp sinyal, yeni başlangıç...",
        },
    },
    {
        "slug": "fb_stranger_gift",
        "category_id": "cognitive_mystery",
        "prompt_type": "fill_blank",
        "payload": {
            "before": "Tanımadığın biri sessizce masana bir zarf bıraktı. İçinde",
            "after": "olmasını umardın.",
            "placeholder": "tek yön bilet, bir şifre, eski bir harita...",
        },
    },
    {
        "slug": "fb_color_taste",
        "category_id": "atmosphere_light",
        "prompt_type": "fill_blank",
        "payload": {
            "before": "Şu anki ruh halin bir mekân olsaydı, içerisi",
            "after": "kokardı.",
            "placeholder": "ıslak asfalt, kahve, deniz tuzu, eski kâğıt...",
        },
    },
    {
        "slug": "fb_dream_door",
        "category_id": "escapism_realism",
        "prompt_type": "fill_blank",
        "payload": {
            "before": "Bu gece rüyanda tek bir şeyi kontrol edebilsen o",
            "after": "olurdu.",
            "placeholder": "uçmak, geçmişe dönmek, okyanusun dibi...",
        },
    },
    {
        "slug": "fb_last_song",
        "category_id": "social_warmth",
        "prompt_type": "fill_blank",
        "payload": {
            "before": "Bir yol yolculuğuna çıksan yanında kesinlikle",
            "after": "olmalı.",
            "placeholder": "en yakın dostum, yalnızlık, yüksek müzik...",
        },
    },
    {
        "slug": "fb_rule_break",
        "category_id": "order_chaos",
        "prompt_type": "fill_blank",
        "payload": {
            "before": "Fizik kurallarından birini bir geceliğine bozabilsen",
            "after": "kuralını kapatırdın.",
            "placeholder": "yerçekimi, zaman, ses hızı, mesafe...",
        },
    },
]


def seed_prompts() -> int:
    sql = """
        INSERT INTO prompts (slug, category_id, prompt_type, payload, weight, is_active)
        VALUES (%(slug)s, %(category_id)s, %(prompt_type)s, %(payload)s, 1.0, true)
        ON CONFLICT (slug) DO UPDATE SET
            category_id = EXCLUDED.category_id,
            prompt_type = EXCLUDED.prompt_type,
            payload = EXCLUDED.payload,
            is_active = true
    """
    rows = [{**p, "payload": Jsonb(p["payload"])} for p in SEED_PROMPTS]
    with get_connection() as conn, conn.cursor() as cur:
        cur.executemany(sql, rows)
        conn.commit()
    return len(rows)


if __name__ == "__main__":
    count = seed_prompts()
    print(f"Seeded {count} prompts into Supabase.")
