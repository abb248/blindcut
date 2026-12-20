"""Seed 72 curated, cinema-mood-grounded prompts across all 8 categories.

- Every `reflex_pair` has a crisp 4-7 word contextual question stem (`prompt`) anchored to tonight's mood.
- Every `visual_quad` option has an evocative English `tagline` for typography-first scene cards.
- Only `pulse_tempo_v2` (2 distinct sonic variants) is active as a minigame; deprecated games
  are softly deactivated via `is_active = false` to preserve historical session FK integrity.
- Expanded pool (18 visual_quad + 2 pulse_tempo_v2 + 34 reflex_pair + 18 fill_blank = 72) supports
  all pacing modes (Quick 10 · Standard 16 · Deep 22) without repetition.
"""

from __future__ import annotations

from typing import Any

from psycopg.types.json import Jsonb

from app.db import get_connection
from app.engine.telemetry import reflex_time_limit_ms

RETIRED_SLUGS: tuple[str, ...] = (
    "mg_balloon_risk",
    "mg_dodge_confront",
    "mg_pulse_tempo",
    "mg_dark_lantern",
    "mg_patience_99",
    "mg_chaos_symmetry",
    "mg_flappy_choice",
    "mg_drift_choice",
    "vq_midnight_surface",
    "vq_mirror_state",
    "vq_palette_instinct",
    # Soft-retired prompt slugs
    "rp_classic_weird",
    "rp_order_chaos",
    "fb_elevator_99",
    "fb_old_suitcase",
    "fb_phone_3am",
    "fb_city_erase",
)


def _vq_opt(
    opt_id: str,
    label: str,
    tagline: str,
    texture: str,
    colors: list[str],
    axis_delta: dict[str, float],
) -> dict[str, Any]:
    return {
        "id": opt_id,
        "label": label,
        "tagline": tagline,
        "texture": texture,
        "colors": colors,
        "axis_delta": axis_delta,
    }


def _reflex(
    slug: str,
    category_id: str,
    prompt: str,
    left: dict[str, Any],
    right: dict[str, Any],
) -> dict[str, Any]:
    char_count = len(prompt) + len(str(left["label"])) + len(str(right["label"]))
    return {
        "slug": slug,
        "category_id": category_id,
        "prompt_type": "reflex_pair",
        "payload": {
            "prompt": prompt,
            "duration_ms": reflex_time_limit_ms(char_count, num_options=2),
            "prompt_chars": char_count,
            "left": left,
            "right": right,
        },
    }


SEED_PROMPTS: list[dict[str, Any]] = [
    # ===================== 18 CINEMATIC VISUAL QUAD PROMPTS =====================
    {
        "slug": "vq_midnight_cinema_scene",
        "category_id": "atmosphere_light",
        "prompt_type": "visual_quad",
        "payload": {
            "prompt": "Which atmosphere feels closest to the movie you want tonight?",
            "options": [
                _vq_opt("rain_alley", "Rain-Slicked Back Alley", "Wet asphalt, neon glow, and uneasy silence", "neon", ["#0d1321", "#1d3557", "#00f5d4"], {"atmosphere_light": -0.80, "tension_risk": 0.45, "escapism_realism": 0.35}),
                _vq_opt("warm_train", "Amber-Lit Night Train", "Passing window lights, nostalgia, and unhurried time", "velvet", ["#2b1912", "#8d5b4c", "#e9c46a"], {"atmosphere_light": 0.15, "emotional_depth": 0.70, "patience_pacing": -0.45}),
                _vq_opt("lighthouse_cliff", "Stormy Cliff Lighthouse", "Cold wind, solitude, and a secret waiting to surface", "basalt", ["#0b132b", "#3a506b", "#adb5bd"], {"atmosphere_light": -0.60, "cognitive_mystery": 0.70, "social_warmth": -0.55}),
                _vq_opt("sunlit_terrace", "Sunlit Coastal Terrace", "Warm daylight, open air, and easy conversation", "rays", ["#fefae0", "#f4a261", "#2a9d8f"], {"atmosphere_light": 0.85, "social_warmth": 0.65, "tension_risk": -0.55}),
            ],
        },
    },
    {
        "slug": "vq_opening_scene",
        "category_id": "patience_pacing",
        "prompt_type": "visual_quad",
        "payload": {
            "prompt": "What should hook you in the first five minutes?",
            "options": [
                _vq_opt("heist_chase", "Breathless Chase", "High pulse and relentless cuts from frame one", "neon", ["#1a0a12", "#9d0208", "#f48c06"], {"patience_pacing": 0.85, "tension_risk": 0.65}),
                _vq_opt("quiet_morning", "Quiet Morning Shot", "Wordless, delicate, pulling you in slowly", "fog", ["#1b263b", "#415a77", "#e0e1dd"], {"patience_pacing": -0.80, "emotional_depth": 0.55}),
                _vq_opt("crime_clue", "Unexplained Clue", "A strange puzzle that hijacks your mind instantly", "grid", ["#0f172a", "#334155", "#38bdf8"], {"cognitive_mystery": 0.85, "tension_risk": 0.40}),
                _vq_opt("witty_dialogue", "Sharp, Fast Banter", "Sparkling dialogue and electric character chemistry", "rays", ["#3c1518", "#bc6c25", "#fefae0"], {"social_warmth": 0.75, "emotional_depth": -0.50}),
            ],
        },
    },
    {
        "slug": "vq_room_light",
        "category_id": "atmosphere_light",
        "prompt_type": "visual_quad",
        "payload": {
            "prompt": "Pick the lighting of a room you could sit in for ten quiet minutes.",
            "options": [
                _vq_opt("sodium", "Sodium Streetlight", "Dim amber haze and calm midnight melancholy", "glow", ["#14110f", "#7f4f24", "#e09f3e"], {"atmosphere_light": -0.35, "emotional_depth": 0.60, "patience_pacing": -0.45}),
                _vq_opt("fluorescent", "Cold Fluorescent", "Sterile, crisp focus with an edge of tension", "grid", ["#0f1c24", "#3d5a6c", "#b8e1ff"], {"atmosphere_light": -0.20, "cognitive_mystery": 0.65, "social_warmth": -0.60}),
                _vq_opt("sunbeam", "Dusty Window Sunbeam", "Warm afternoon light and effortless peace", "rays", ["#fefae0", "#faedcd", "#d4a373"], {"atmosphere_light": 0.80, "social_warmth": 0.55, "tension_risk": -0.55}),
                _vq_opt("crimson", "Darkroom Crimson", "Deep shadows, danger, and rising adrenaline", "vignette", ["#140406", "#590d22", "#c9184a"], {"atmosphere_light": -0.80, "tension_risk": 0.75, "order_chaos": 0.40}),
            ],
        },
    },
    {
        "slug": "vq_sky_horizon",
        "category_id": "escapism_realism",
        "prompt_type": "visual_quad",
        "payload": {
            "prompt": "Under which sky should tonight's story unfold?",
            "options": [
                _vq_opt("nebula", "Distant Nebula", "Alien worlds and total escape from the ordinary", "nebula", ["#0b091a", "#3a0ca3", "#4cc9f0"], {"escapism_realism": 0.90, "cognitive_mystery": 0.45}),
                _vq_opt("overcast", "Heavy Slate Clouds", "Unfiltered life, real weight, zero gloss", "fog", ["#2b2d42", "#6c757d", "#adb5bd"], {"escapism_realism": -0.70, "emotional_depth": 0.55, "atmosphere_light": -0.45}),
                _vq_opt("sunset_heat", "Scorching Desert Dusk", "Dust, high stakes, and an unstoppable journey", "horizon", ["#370617", "#dc2f02", "#ffba08"], {"patience_pacing": 0.55, "tension_risk": 0.45, "escapism_realism": 0.35}),
                _vq_opt("clear_morning", "Crisp Morning Blue", "Bright, hopeful, and effortlessly breezy", "rays", ["#90e0ef", "#caf0f8", "#ffffff"], {"atmosphere_light": 0.85, "social_warmth": 0.50, "tension_risk": -0.60}),
            ],
        },
    },
    {
        "slug": "vq_doorway",
        "category_id": "cognitive_mystery",
        "prompt_type": "visual_quad",
        "payload": {
            "prompt": "You step into a story — which door do you open?",
            "options": [
                _vq_opt("steel_hatch", "Numbered Steel Hatch", "Hidden experiments, ciphers, and cerebral tension", "grid", ["#1b263b", "#415a77", "#778da9"], {"cognitive_mystery": 0.80, "tension_risk": 0.55, "escapism_realism": 0.45}),
                _vq_opt("wooden_arch", "Ivy-Covered Wood Arch", "Storybook discovery, warmth, and wonder", "velvet", ["#1b4332", "#40916c", "#d8f3dc"], {"escapism_realism": 0.65, "social_warmth": 0.45, "tension_risk": -0.45}),
                _vq_opt("red_curtain", "Heavy Velvet Curtain", "Strange rules, surreal dreams, and sharp twists", "vignette", ["#240008", "#800f2f", "#ff4d6d"], {"order_chaos": 0.70, "cognitive_mystery": 0.60, "emotional_depth": 0.45}),
                _vq_opt("glass_revolving", "Glass City Entrance", "Modern life, crisp craft, and grounded conflict", "marble", ["#dee2e6", "#adb5bd", "#495057"], {"order_chaos": -0.65, "escapism_realism": -0.55, "patience_pacing": 0.35}),
            ],
        },
    },
    {
        "slug": "vq_geometry_mood",
        "category_id": "order_chaos",
        "prompt_type": "visual_quad",
        "payload": {
            "prompt": "How tightly structured should tonight's storytelling feel?",
            "options": [
                _vq_opt("strict_grid", "Flawless Symmetry", "Clockwork precision where every piece clicks", "grid", ["#14213d", "#fca311", "#e5e5e5"], {"order_chaos": -0.85, "cognitive_mystery": 0.40}),
                _vq_opt("glitch_static", "Wild & Unpredictable", "Unruly, absurd, surprising, and off the rails", "neon", ["#0d0d0d", "#ff006e", "#3a86ff"], {"order_chaos": 0.90, "patience_pacing": 0.55, "tension_risk": 0.45}),
                _vq_opt("organic_fog", "Drifting Ink in Water", "Poetic, fluid, shaped purely by emotion", "fog", ["#101419", "#34495e", "#95a5a6"], {"emotional_depth": 0.65, "patience_pacing": -0.60, "order_chaos": 0.25}),
                _vq_opt("warm_rings", "Balanced & Effortless", "Harmonious, comforting, and easy to sink into", "glow", ["#2f1b0c", "#bc6c25", "#dda15e"], {"social_warmth": 0.65, "order_chaos": -0.45, "tension_risk": -0.50}),
            ],
        },
    },
    {
        "slug": "vq_weather_window",
        "category_id": "emotional_depth",
        "prompt_type": "visual_quad",
        "payload": {
            "prompt": "If your mood right now were weather, what would it be?",
            "options": [
                _vq_opt("heavy_rain", "Midnight Downpour", "Inward, aching, and deeply resonant", "basalt", ["#0b132b", "#1c2541", "#5bc0be"], {"emotional_depth": 0.75, "atmosphere_light": -0.70, "social_warmth": -0.40}),
                _vq_opt("lightning", "Electric Thunderstorm", "Charged tension and adrenaline ready to break", "neon", ["#10002b", "#5a189a", "#e0aaff"], {"tension_risk": 0.85, "patience_pacing": 0.70}),
                _vq_opt("snow_silence", "Silent Snowfall", "Slow, meditative, reflective, and melancholic", "marble", ["#caf0f8", "#edf2f4", "#8d99ae"], {"patience_pacing": -0.75, "emotional_depth": 0.55, "tension_risk": -0.35}),
                _vq_opt("summer_breeze", "Golden Afternoon Breeze", "Light, warm, cheerful, and stress-free", "rays", ["#ffedd8", "#f3d5b5", "#e7bc91"], {"social_warmth": 0.75, "emotional_depth": -0.45, "atmosphere_light": 0.75}),
            ],
        },
    },
    {
        "slug": "vq_sound_visual",
        "category_id": "patience_pacing",
        "prompt_type": "visual_quad",
        "payload": {
            "prompt": "Choose the soundtrack texture for tonight.",
            "options": [
                _vq_opt("sub_bass", "Deep Sub-Bass Pulse", "A dark, driving rhythm that cranks up suspense", "vignette", ["#0d0d12", "#2b193d", "#ef233c"], {"patience_pacing": 0.75, "tension_risk": 0.65}),
                _vq_opt("vinyl_crackle", "Vinyl & Solo Piano", "Nostalgic, tender, and slow to unfold", "glow", ["#22181c", "#8d5b4c", "#e6ccb2"], {"patience_pacing": -0.65, "emotional_depth": 0.60, "social_warmth": 0.35}),
                _vq_opt("synth_arpeggio", "Neon Synth Waves", "Futuristic, energetic, and out of this world", "neon", ["#090b1a", "#00bbf9", "#f15bb5"], {"patience_pacing": 0.65, "escapism_realism": 0.70, "order_chaos": 0.35}),
                _vq_opt("acoustic_room", "Warm Acoustic Guitar", "Soothing, intimate, and gently uplifting", "rays", ["#f6f4d2", "#cbdfbd", "#d4e09b"], {"patience_pacing": -0.25, "social_warmth": 0.70, "tension_risk": -0.60}),
            ],
        },
    },
    {
        "slug": "vq_table_seat",
        "category_id": "social_warmth",
        "prompt_type": "visual_quad",
        "payload": {
            "prompt": "Where would you rather take a seat tonight?",
            "options": [
                _vq_opt("noisy_bistro", "Crowded Warm Table", "Laughter, loyalty, and shared warmth", "glow", ["#3c1518", "#a44200", "#f2f3ae"], {"social_warmth": 0.90, "emotional_depth": -0.30, "atmosphere_light": 0.45}),
                _vq_opt("corner_booth", "Dim Corner Booth", "Whispered secrets and slow-building intrigue", "velvet", ["#161a1d", "#660708", "#ba181b"], {"social_warmth": -0.35, "cognitive_mystery": 0.55, "tension_risk": 0.40}),
                _vq_opt("rooftop_alone", "Empty Rooftop Rail", "Solitude, city lights, and quiet reflection", "basalt", ["#0d1b2a", "#1b263b", "#415a77"], {"social_warmth": -0.85, "emotional_depth": 0.65, "patience_pacing": -0.50}),
                _vq_opt("neon_diner", "4 AM Highway Diner", "Odd strangers, dark humor, and night energy", "neon", ["#101926", "#e63946", "#457b9d"], {"social_warmth": 0.15, "order_chaos": 0.55, "atmosphere_light": -0.35}),
            ],
        },
    },
    {
        "slug": "vq_object_pocket",
        "category_id": "tension_risk",
        "prompt_type": "visual_quad",
        "payload": {
            "prompt": "One object falls out of the lead's pocket — which story hooks you?",
            "options": [
                _vq_opt("brass_compass", "Old Brass Compass", "Uncharted routes, discovery, and adventure", "glow", ["#1d2d44", "#b08968", "#ede0d4"], {"escapism_realism": 0.65, "tension_risk": 0.30, "cognitive_mystery": 0.45}),
                _vq_opt("loaded_die", "Weighted Die", "High-stakes bluffs, betrayal, and sharp nerve", "vignette", ["#1a090d", "#9b2226", "#ee9b00"], {"tension_risk": 0.80, "order_chaos": 0.65, "patience_pacing": 0.45}),
                _vq_opt("folded_photo", "Creased Old Photo", "Lost memories, longing, and raw human drama", "velvet", ["#2b2118", "#7f5539", "#ddb892"], {"emotional_depth": 0.80, "escapism_realism": -0.50}),
                _vq_opt("clean_keycard", "Blank Keycard", "Conspiracy, locked doors, and cold mystery", "grid", ["#0b132b", "#3a506b", "#6fffe9"], {"cognitive_mystery": 0.80, "tension_risk": 0.55, "order_chaos": -0.30}),
            ],
        },
    },
    {
        "slug": "vq_city_fabric",
        "category_id": "escapism_realism",
        "prompt_type": "visual_quad",
        "payload": {
            "prompt": "Which setting do you want to disappear into tonight?",
            "options": [
                _vq_opt("megacity", "Rainy Skyscraper Canyon", "Dystopia, future tech, and nocturnal suspense", "neon", ["#0a0e17", "#1d3557", "#00f5d4"], {"escapism_realism": 0.70, "atmosphere_light": -0.70, "tension_risk": 0.45}),
                _vq_opt("old_alley", "Cobblestone Backstreet", "Real city life, lived-in grit, and honest drama", "basalt", ["#22223b", "#4a4e69", "#c9ada7"], {"escapism_realism": -0.70, "emotional_depth": 0.55, "cognitive_mystery": 0.35}),
                _vq_opt("endless_desert", "Endless Salt Flats", "Vast silence and an existential horizon", "horizon", ["#582f0e", "#c2c5aa", "#f4f1de"], {"patience_pacing": -0.55, "escapism_realism": 0.60, "social_warmth": -0.60}),
                _vq_opt("coastal_town", "Colorful Seaside Town", "Summer warmth, lively locals, and easy joy", "rays", ["#0077b6", "#ffd166", "#fefae0"], {"social_warmth": 0.75, "atmosphere_light": 0.80, "tension_risk": -0.60}),
            ],
        },
    },
    {
        "slug": "vq_detective_clue",
        "category_id": "cognitive_mystery",
        "prompt_type": "visual_quad",
        "payload": {
            "prompt": "You can examine one clue on the desk — which grabs you?",
            "options": [
                _vq_opt("cipher_disk", "Brass Cipher Disk", "An intricate puzzle demanding sharp logic", "grid", ["#141b2d", "#415a77", "#fca311"], {"cognitive_mystery": 0.85, "order_chaos": -0.45}),
                _vq_opt("cassette_tape", "Unlabeled Cassette Tape", "An old confession buried in emotional silence", "velvet", ["#1e152a", "#5c374c", "#e07a5f"], {"emotional_depth": 0.65, "cognitive_mystery": 0.55, "escapism_realism": -0.35}),
                _vq_opt("torn_map", "Torn Island Map", "Uncharted territory, danger, and grand adventure", "horizon", ["#23190f", "#7f5539", "#ede0d4"], {"escapism_realism": 0.70, "tension_risk": 0.40, "patience_pacing": 0.30}),
                _vq_opt("wax_letter", "Wax-Sealed Envelope", "A slow-burning secret of love, legacy, or family", "vignette", ["#240b12", "#780000", "#fdf0d5"], {"emotional_depth": 0.70, "social_warmth": 0.35, "patience_pacing": -0.40}),
            ],
        },
    },
    {
        "slug": "vq_protagonist_lens",
        "category_id": "social_warmth",
        "prompt_type": "visual_quad",
        "payload": {
            "prompt": "Whose eyes do you want to see tonight's world through?",
            "options": [
                _vq_opt("lone_wolf", "Solitary Night Watcher", "Far from the crowd, alone with their thoughts", "basalt", ["#0b132b", "#1c2541", "#3a506b"], {"social_warmth": -0.85, "emotional_depth": 0.55, "atmosphere_light": -0.45}),
                _vq_opt("heist_crew", "Tight-Knit Crew", "Clever plans, loyalty, and quick banter", "glow", ["#2b1205", "#9b2226", "#ee9b00"], {"social_warmth": 0.85, "patience_pacing": 0.55, "tension_risk": 0.35}),
                _vq_opt("obsessed_mind", "Obsessed Mind", "A detective or genius pushing past every limit", "grid", ["#101820", "#334155", "#94a3b8"], {"cognitive_mystery": 0.85, "tension_risk": 0.50, "social_warmth": -0.40}),
                _vq_opt("chaotic_rebel", "Rule-Breaking Rebel", "Irreverent, darkly funny, and gloriously wild", "neon", ["#120924", "#c9184a", "#00f5d4"], {"order_chaos": 0.85, "emotional_depth": -0.35}),
            ],
        },
    },
    {
        "slug": "vq_ending_feeling",
        "category_id": "emotional_depth",
        "prompt_type": "visual_quad",
        "payload": {
            "prompt": "When the credits roll, what feeling should stay with you?",
            "options": [
                _vq_opt("catharsis", "A Bittersweet Ache", "Deeply moving, echoing long after the screen fades", "velvet", ["#1a1423", "#6d597a", "#e56b6f"], {"emotional_depth": 0.90, "patience_pacing": -0.30}),
                _vq_opt("mind_blown", "A Head Full of Theories", "A jolting finale you'll keep untangling for hours", "grid", ["#0b132b", "#1d3557", "#48cae4"], {"cognitive_mystery": 0.90, "order_chaos": 0.35}),
                _vq_opt("adrenaline_rush", "Charged & Electric", "That wide-awake buzz after a killer thrill ride", "vignette", ["#1b0709", "#ae2012", "#f4a261"], {"tension_risk": 0.70, "patience_pacing": 0.75}),
                _vq_opt("warm_smile", "A Quiet, Warm Smile", "Comforting, restorative, and gently uplifting", "rays", ["#f4f1de", "#f2cc8f", "#81b29a"], {"emotional_depth": -0.45, "tension_risk": -0.75, "social_warmth": 0.65}),
            ],
        },
    },
    {
        "slug": "vq_stakes_level",
        "category_id": "tension_risk",
        "prompt_type": "visual_quad",
        "payload": {
            "prompt": "How high should the stakes feel tonight?",
            "options": [
                _vq_opt("life_death", "Knife's-Edge Survival", "Every choice carries brutal risk and held breath", "vignette", ["#120406", "#780000", "#e63946"], {"tension_risk": 0.90, "patience_pacing": 0.50}),
                _vq_opt("psych_pressure", "Quiet Psychological Dread", "Paranoia and slow mental pressure over violence", "basalt", ["#0f172a", "#1e293b", "#64748b"], {"tension_risk": 0.65, "cognitive_mystery": 0.70, "atmosphere_light": -0.50}),
                _vq_opt("human_dilemma", "Human Crossroads", "Heartbreaking choices instead of gunfights", "velvet", ["#2b1912", "#7f5539", "#ddb892"], {"emotional_depth": 0.75, "escapism_realism": -0.65, "tension_risk": -0.15}),
                _vq_opt("zero_stress", "Zero Stress, Pure Comfort", "Easy, soothing, and completely free of dread", "rays", ["#edf6f9", "#83c5be", "#ffddd2"], {"tension_risk": -0.90, "atmosphere_light": 0.65, "social_warmth": 0.50}),
            ],
        },
    },
    {
        "slug": "vq_world_rules",
        "category_id": "escapism_realism",
        "prompt_type": "visual_quad",
        "payload": {
            "prompt": "How far should tonight's world sit from everyday reality?",
            "options": [
                _vq_opt("pure_reality", "Right Here, Today", "Ordinary people, real streets, unfiltered talk", "fog", ["#22223b", "#4a4e69", "#9a8c98"], {"escapism_realism": -0.90, "emotional_depth": 0.45}),
                _vq_opt("period_history", "A Past Era", "Rich historical texture and true-to-life weight", "glow", ["#2b1e16", "#8c5e3c", "#e6ccb2"], {"escapism_realism": -0.45, "order_chaos": -0.40, "emotional_depth": 0.40}),
                _vq_opt("near_future", "Near-Future Twist", "Familiar ground bent by one clever idea", "grid", ["#0b132b", "#2a6f97", "#61a5c2"], {"escapism_realism": 0.55, "cognitive_mystery": 0.60}),
                _vq_opt("epic_realm", "Another Universe Entirely", "Space, magic, or vast worlds with their own laws", "nebula", ["#10002b", "#5a189a", "#00bbf9"], {"escapism_realism": 0.95, "patience_pacing": 0.35}),
            ],
        },
    },
    {
        "slug": "vq_humor_tone",
        "category_id": "order_chaos",
        "prompt_type": "visual_quad",
        "payload": {
            "prompt": "Where should the humor-to-seriousness dial land?",
            "options": [
                _vq_opt("dead_serious", "Dead Serious", "Unflinching, crisp, zero jokes to break the spell", "basalt", ["#11151c", "#212d40", "#7d8597"], {"emotional_depth": 0.65, "order_chaos": -0.55, "tension_risk": 0.35}),
                _vq_opt("dark_satire", "Razor Dark Satire", "Absurd, biting, and wickedly self-aware", "neon", ["#140f1d", "#9d0208", "#ffb703"], {"order_chaos": 0.80, "emotional_depth": -0.35, "cognitive_mystery": 0.30}),
                _vq_opt("bittersweet", "Warm & Bittersweet", "Honest laughs woven into real human feeling", "glow", ["#3c1518", "#bc6c25", "#f4e285"], {"emotional_depth": 0.40, "social_warmth": 0.70, "escapism_realism": -0.35}),
                _vq_opt("pure_fun", "Light, Nimble & Fun", "Playful, breezy, and light on heavy drama", "rays", ["#0077b6", "#00b4d8", "#ffd166"], {"emotional_depth": -0.80, "social_warmth": 0.65, "tension_risk": -0.45}),
            ],
        },
    },
    {
        "slug": "vq_dialogue_silence",
        "category_id": "patience_pacing",
        "prompt_type": "visual_quad",
        "payload": {
            "prompt": "What kind of storytelling voice pulls you in most?",
            "options": [
                _vq_opt("rapid_wit", "Rapid-Fire Wit", "Sharp verbal sparring and brisk momentum", "neon", ["#1a1423", "#e63946", "#fca311"], {"patience_pacing": 0.75, "social_warmth": 0.65}),
                _vq_opt("visual_silence", "Few Words, Pure Image", "Long silences where every glance speaks volumes", "fog", ["#0d1b2a", "#415a77", "#e0e1dd"], {"patience_pacing": -0.85, "emotional_depth": 0.60, "social_warmth": -0.45}),
                _vq_opt("layered_subtext", "Subtext & Mind Games", "Everyone hides something behind polite smiles", "grid", ["#161a1d", "#495057", "#6fffe9"], {"cognitive_mystery": 0.80, "tension_risk": 0.45}),
                _vq_opt("honest_talks", "Raw, Natural Talk", "Unpolished, genuine, intimate conversation", "velvet", ["#2f1b0c", "#a44200", "#faedcd"], {"escapism_realism": -0.70, "social_warmth": 0.70, "emotional_depth": 0.40}),
            ],
        },
    },
    # ===================== 2 PULSE-TEMPO V2 VARIANTS (ONLY ACTIVE MINIGAME) =====================
    {
        "slug": "mg_pulse_tempo_v2",
        "category_id": "patience_pacing",
        "prompt_type": "minigame",
        "payload": {
            "game": "pulse_tempo_v2",
            "schema_v": 2,
            "title": "Your Inner Cinema Pulse",
            "subtitle": "Tap 6 times or drag the BPM dial to match tonight's pacing, then pick the sonic texture.",
            "textures": [
                {
                    "id": "warm_analog",
                    "label": "Warm Analog Tone",
                    "choice": -1,
                    "axis_loadings": {"tension_risk": 0.75, "emotional_depth": -0.35},
                },
                {
                    "id": "tense_pulse",
                    "label": "Sharp, Tense Synth",
                    "choice": 1,
                    "axis_loadings": {"tension_risk": 0.75, "emotional_depth": -0.35},
                },
            ],
        },
    },
    {
        "slug": "mg_pulse_tempo_noir",
        "category_id": "patience_pacing",
        "prompt_type": "minigame",
        "payload": {
            "game": "pulse_tempo_v2",
            "schema_v": 2,
            "title": "Midnight Rhythm & Edit",
            "subtitle": "Set your inner tempo by tapping or turning the dial, then pick the sound that pulls you closer.",
            "textures": [
                {
                    "id": "warm_analog",
                    "label": "Soft Night Piano",
                    "choice": -1,
                    "axis_loadings": {"tension_risk": 0.70, "emotional_depth": -0.35},
                },
                {
                    "id": "tense_pulse",
                    "label": "Dark Electric Bass",
                    "choice": 1,
                    "axis_loadings": {"tension_risk": 0.70, "emotional_depth": -0.35},
                },
            ],
        },
    },
    # ===================== 34 CONTEXTUAL REFLEX PAIRS (WITH CLEAR QUESTION STEMS) =====================
    _reflex("rp_silence_noise", "patience_pacing", "What should tonight's pacing feel like?",
            {"id": "silence", "label": "Calm & Meditative", "axis_delta": {"patience_pacing": -0.75, "social_warmth": -0.35}},
            {"id": "noise", "label": "High-Energy Pulse", "axis_delta": {"patience_pacing": 0.80, "tension_risk": 0.35}}),
    _reflex("rp_rain_neon", "atmosphere_light", "What visual mood do you want on screen?",
            {"id": "rain", "label": "Rainy & Dark", "axis_delta": {"atmosphere_light": -0.65, "emotional_depth": 0.55}},
            {"id": "sun", "label": "Bright & Warm", "axis_delta": {"atmosphere_light": 0.80, "social_warmth": 0.45}}),
    _reflex("rp_escape_shelter", "escapism_realism", "Escape reality tonight, or lean into it?",
            {"id": "escape", "label": "Another Universe", "axis_delta": {"escapism_realism": 0.85, "patience_pacing": 0.25}},
            {"id": "shelter", "label": "Real Life", "axis_delta": {"escapism_realism": -0.80, "emotional_depth": 0.40}}),
    _reflex("rp_puzzle_flow", "cognitive_mystery", "What does your brain want to do right now?",
            {"id": "puzzle", "label": "Solve a Mystery", "axis_delta": {"cognitive_mystery": 0.85, "tension_risk": 0.30}},
            {"id": "flow", "label": "Turn Off & Drift", "axis_delta": {"cognitive_mystery": -0.85, "tension_risk": -0.35}}),
    _reflex("rp_pace_breath", "order_chaos", "Follow the rules, or break them completely?",
            {"id": "order", "label": "Poised & Controlled", "axis_delta": {"order_chaos": -0.75, "tension_risk": -0.20}},
            {"id": "chaos", "label": "Unpredictable & Wild", "axis_delta": {"order_chaos": 0.80, "patience_pacing": 0.35}}),
    _reflex("rp_alone_crowd", "social_warmth", "One lone character, or a tight-knit crew?",
            {"id": "alone", "label": "Lone Protagonist", "axis_delta": {"social_warmth": -0.85, "emotional_depth": 0.40}},
            {"id": "crowd", "label": "Strong Ensemble", "axis_delta": {"social_warmth": 0.85, "patience_pacing": 0.25}}),
    _reflex("rp_cry_laugh", "emotional_depth", "What should tonight's watch leave you feeling?",
            {"id": "deep", "label": "Deeply Moved", "axis_delta": {"emotional_depth": 0.85, "patience_pacing": -0.30}},
            {"id": "witty", "label": "Smartly Entertained", "axis_delta": {"emotional_depth": -0.70, "social_warmth": 0.55}}),
    _reflex("rp_safe_edge", "tension_risk", "How do you want to sit on the couch?",
            {"id": "safe", "label": "Relaxed & Cozy", "axis_delta": {"tension_risk": -0.85, "atmosphere_light": 0.35}},
            {"id": "edge", "label": "Edge of Your Seat", "axis_delta": {"tension_risk": 0.90, "atmosphere_light": -0.35}}),
    _reflex("rp_cassette_hologram", "escapism_realism", "Should the story look backward or forward?",
            {"id": "cassette", "label": "Analog & Past", "axis_delta": {"escapism_realism": -0.45, "emotional_depth": 0.55}},
            {"id": "hologram", "label": "Futuristic Vision", "axis_delta": {"escapism_realism": 0.85, "cognitive_mystery": 0.35}}),
    _reflex("rp_3am_noon", "atmosphere_light", "What hour feels right for tonight's story?",
            {"id": "3am", "label": "3:00 AM", "axis_delta": {"atmosphere_light": -0.85, "social_warmth": -0.35}},
            {"id": "noon", "label": "Sunny 1:00 PM", "axis_delta": {"atmosphere_light": 0.80, "patience_pacing": 0.25}}),
    _reflex("rp_whisper_explosion", "patience_pacing", "How should each scene build momentum?",
            {"id": "whisper", "label": "Slow & Whispered", "axis_delta": {"patience_pacing": -0.75, "cognitive_mystery": 0.45}},
            {"id": "explosion", "label": "Fast & Explosive", "axis_delta": {"patience_pacing": 0.80, "tension_risk": 0.45}}),
    _reflex("rp_labyrinth_highway", "cognitive_mystery", "What kind of plot road do you want?",
            {"id": "labyrinth", "label": "Layered Labyrinth", "axis_delta": {"cognitive_mystery": 0.85, "order_chaos": 0.35}},
            {"id": "highway", "label": "Clean Open Road", "axis_delta": {"cognitive_mystery": -0.70, "patience_pacing": 0.50}}),
    _reflex("rp_mask_bare", "order_chaos", "Surreal dream logic, or bare reality?",
            {"id": "mask", "label": "Surreal & Strange", "axis_delta": {"order_chaos": 0.75, "escapism_realism": 0.50}},
            {"id": "bare", "label": "Bare Reality", "axis_delta": {"order_chaos": -0.55, "escapism_realism": -0.70}}),
    _reflex("rp_fire_ice", "social_warmth", "How warm should the human bonds feel?",
            {"id": "fire", "label": "Fireside Warmth", "axis_delta": {"social_warmth": 0.75, "atmosphere_light": 0.40}},
            {"id": "ice", "label": "Ice-Cold Distance", "axis_delta": {"social_warmth": -0.65, "atmosphere_light": -0.65, "tension_risk": 0.35}}),
    _reflex("rp_sprint_drift", "patience_pacing", "Pick your watching energy right now.",
            {"id": "sprint", "label": "Sharp & Dynamic", "axis_delta": {"patience_pacing": 0.85, "tension_risk": 0.45}},
            {"id": "drift", "label": "Slowly Drift In", "axis_delta": {"patience_pacing": -0.80, "emotional_depth": 0.45}}),
    _reflex("rp_chess_poker", "tension_risk", "What flavor of conflict pulls you in?",
            {"id": "chess", "label": "Cold Strategy Chess", "axis_delta": {"order_chaos": -0.70, "cognitive_mystery": 0.65}},
            {"id": "poker", "label": "Risky High-Stakes Bluff", "axis_delta": {"tension_risk": 0.75, "order_chaos": 0.50}}),
    _reflex("rp_root_wings", "escapism_realism", "A story about belonging, or running away?",
            {"id": "root", "label": "Putting Down Roots", "axis_delta": {"escapism_realism": -0.65, "social_warmth": 0.55}},
            {"id": "wings", "label": "Leaving Everything Behind", "axis_delta": {"escapism_realism": 0.75, "social_warmth": -0.35}}),
    _reflex("rp_irony_sincere", "emotional_depth", "Which emotional register fits tonight?",
            {"id": "irony", "label": "Dry Dark Humor", "axis_delta": {"order_chaos": 0.60, "emotional_depth": -0.45}},
            {"id": "sincere", "label": "Pure Sincerity", "axis_delta": {"emotional_depth": 0.75, "social_warmth": 0.55}}),
    _reflex("rp_fog_laser", "atmosphere_light", "Hazy ambiguity, or razor-sharp clarity?",
            {"id": "fog", "label": "Foggy & Ambiguous", "axis_delta": {"cognitive_mystery": 0.65, "patience_pacing": -0.45}},
            {"id": "laser", "label": "Sharp & Clear", "axis_delta": {"patience_pacing": 0.65, "escapism_realism": 0.55}}),
    _reflex("rp_banter_monologue", "social_warmth", "What should the film sound like?",
            {"id": "banter", "label": "Quick Banter & Laughs", "axis_delta": {"social_warmth": 0.80, "patience_pacing": 0.45}},
            {"id": "monologue", "label": "Quiet Inner Voice", "axis_delta": {"social_warmth": -0.75, "emotional_depth": 0.65}}),
    _reflex("rp_twist_closure", "cognitive_mystery", "What satisfies you more at the end?",
            {"id": "twist", "label": "A Jaw-Dropping Twist", "axis_delta": {"cognitive_mystery": 0.80, "tension_risk": 0.55}},
            {"id": "closure", "label": "Peaceful Clean Closure", "axis_delta": {"tension_risk": -0.55, "order_chaos": -0.55}}),
    _reflex("rp_neon_candle", "atmosphere_light", "Which glow lights the scene?",
            {"id": "neon", "label": "Cool Neon Glow", "axis_delta": {"escapism_realism": 0.65, "atmosphere_light": -0.45}},
            {"id": "candle", "label": "Warm Candlelight", "axis_delta": {"emotional_depth": 0.60, "social_warmth": 0.40}}),
    _reflex("rp_rebel_stoic", "order_chaos", "How should the lead carry themselves?",
            {"id": "rebel", "label": "Rule-Breaking Rebel", "axis_delta": {"order_chaos": 0.80, "tension_risk": 0.45}},
            {"id": "stoic", "label": "Composed & Steady", "axis_delta": {"order_chaos": -0.75, "patience_pacing": -0.35}}),
    _reflex("rp_spark_ember", "tension_risk", "How do you want to feel the thrill?",
            {"id": "spark", "label": "Sudden Adrenaline Jolt", "axis_delta": {"tension_risk": 0.80, "patience_pacing": 0.70}},
            {"id": "ember", "label": "Slow-Burning Ember", "axis_delta": {"patience_pacing": -0.70, "emotional_depth": 0.65}}),
    _reflex("rp_city_nature", "escapism_realism", "City streets, or wide open nature?",
            {"id": "city", "label": "Midnight Metropolis", "axis_delta": {"escapism_realism": -0.45, "atmosphere_light": -0.55, "tension_risk": 0.35}},
            {"id": "nature", "label": "Open Air & Horizon", "axis_delta": {"atmosphere_light": 0.60, "patience_pacing": -0.40, "tension_risk": -0.35}}),
    _reflex("rp_memory_future", "emotional_depth", "Where does the story's heart beat?",
            {"id": "memory", "label": "Old Memories & Longing", "axis_delta": {"emotional_depth": 0.80, "patience_pacing": -0.40}},
            {"id": "future", "label": "A Fresh Beginning", "axis_delta": {"atmosphere_light": 0.55, "social_warmth": 0.55, "emotional_depth": -0.25}}),
    _reflex("rp_trust_paranoia", "tension_risk", "What hangs in the air between characters?",
            {"id": "trust", "label": "Deep Trust & Loyalty", "axis_delta": {"social_warmth": 0.80, "tension_risk": -0.60}},
            {"id": "paranoia", "label": "Doubt & Paranoia", "axis_delta": {"tension_risk": 0.80, "cognitive_mystery": 0.25, "social_warmth": -0.45}}),
    _reflex("rp_small_epic", "escapism_realism", "How big should the canvas feel?",
            {"id": "small", "label": "Intimate Two-Person Story", "axis_delta": {"escapism_realism": -0.45, "emotional_depth": 0.65, "patience_pacing": -0.35}},
            {"id": "epic", "label": "Grand Epic Scale", "axis_delta": {"escapism_realism": 0.45, "patience_pacing": 0.55}}),
    _reflex("rp_tone_playful", "order_chaos", "Pick the attitude of tonight's film.",
            {"id": "grounded_neat", "label": "Clean & Measured", "axis_delta": {"order_chaos": -0.70, "tension_risk": -0.25}},
            {"id": "wild_satire", "label": "Offbeat & Ironic", "axis_delta": {"order_chaos": 0.75, "emotional_depth": -0.30}}),
    _reflex("rp_escape_confront", "emotional_depth", "Forget your worries, or face them?",
            {"id": "escape_fun", "label": "Pure Distraction", "axis_delta": {"emotional_depth": -0.70, "escapism_realism": 0.60, "tension_risk": -0.35}},
            {"id": "confront", "label": "Face the Truth", "axis_delta": {"emotional_depth": 0.80, "escapism_realism": -0.70}}),
    _reflex("rp_winter_summer", "atmosphere_light", "Which season fits tonight?",
            {"id": "winter", "label": "Cold Winter Night", "axis_delta": {"atmosphere_light": -0.75, "social_warmth": -0.35, "emotional_depth": 0.40}},
            {"id": "summer", "label": "Warm Summer Evening", "axis_delta": {"atmosphere_light": 0.75, "social_warmth": 0.60}}),
    _reflex("rp_short_deep", "patience_pacing", "How should the story hold your attention?",
            {"id": "short_punch", "label": "Tight & Snappy", "axis_delta": {"patience_pacing": 0.80}},
            {"id": "deep_soak", "label": "Long & Immersive", "axis_delta": {"patience_pacing": -0.80, "emotional_depth": 0.55}}),
    _reflex("rp_truth_illusion", "cognitive_mystery", "Know the truth upfront, or be fooled?",
            {"id": "truth", "label": "Cards on the Table", "axis_delta": {"cognitive_mystery": -0.75, "order_chaos": -0.40}},
            {"id": "illusion", "label": "Nothing Is What It Seems", "axis_delta": {"cognitive_mystery": 0.85, "order_chaos": 0.45}}),
    _reflex("rp_hero_antihero", "order_chaos", "Who pulls you in more right now?",
            {"id": "hero", "label": "Principled, Hopeful Lead", "axis_delta": {"atmosphere_light": 0.50, "social_warmth": 0.55, "order_chaos": -0.45}},
            {"id": "antihero", "label": "Flawed Dark Anti-Hero", "axis_delta": {"atmosphere_light": -0.55, "tension_risk": 0.55, "order_chaos": 0.50}}),
    # ===================== 18 MOOD-NEUTRAL FILL-IN-THE-BLANK PROMPTS =====================
    {
        "slug": "fb_mood_color",
        "category_id": "tension_risk",
        "prompt_type": "fill_blank",
        "payload": {
            "before": "In the first ten minutes after hitting play, I want to feel",
            "after": ".",
            "placeholder": "laughter, curiosity, calm, high tension...",
        },
    },
    {
        "slug": "fb_train_window",
        "category_id": "escapism_realism",
        "prompt_type": "fill_blank",
        "payload": {
            "before": "Looking out a train window on a long ride, I wish I saw",
            "after": ".",
            "placeholder": "a sunlit coast, misty pines, a future skyline...",
        },
    },
    {
        "slug": "fb_ideal_place",
        "category_id": "emotional_depth",
        "prompt_type": "fill_blank",
        "payload": {
            "before": "If I could step inside one movie scene tonight, I'd be in",
            "after": ".",
            "placeholder": "a loud dinner with friends, a rainy alley, an old beach...",
        },
    },
    {
        "slug": "fb_night_soundtrack",
        "category_id": "cognitive_mystery",
        "prompt_type": "fill_blank",
        "payload": {
            "before": "If tonight's story were just one word, that word would be",
            "after": ".",
            "placeholder": "twist, joy, longing, mystery, adventure...",
        },
    },
    {
        "slug": "fb_window_view",
        "category_id": "social_warmth",
        "prompt_type": "fill_blank",
        "payload": {
            "before": "The kind of character I want to hang out with tonight is",
            "after": ".",
            "placeholder": "quick-witted, calm and deep, fearless, a little chaotic...",
        },
    },
    {
        "slug": "fb_sound_erase",
        "category_id": "atmosphere_light",
        "prompt_type": "fill_blank",
        "payload": {
            "before": "If I could mute the whole world and keep just one sound, it'd be",
            "after": ".",
            "placeholder": "steady rain, distant city hum, soft jazz, ocean waves...",
        },
    },
    {
        "slug": "fb_weather_invention",
        "category_id": "order_chaos",
        "prompt_type": "fill_blank",
        "payload": {
            "before": "Tonight, instead of rain, it would feel right if the sky dropped",
            "after": ".",
            "placeholder": "sparks, silence, confetti, stardust...",
        },
    },
    {
        "slug": "fb_time_pause",
        "category_id": "patience_pacing",
        "prompt_type": "fill_blank",
        "payload": {
            "before": "If I could freeze time for one hour, I would spend it",
            "after": ".",
            "placeholder": "driving at night, walking slowly, exploring hidden rooms...",
        },
    },
    {
        "slug": "fb_book_title",
        "category_id": "emotional_depth",
        "prompt_type": "fill_blank",
        "payload": {
            "before": "If today had a chapter title, it would be called",
            "after": ".",
            "placeholder": "calm before the storm, lost signal, fresh start...",
        },
    },
    {
        "slug": "fb_stranger_gift",
        "category_id": "cognitive_mystery",
        "prompt_type": "fill_blank",
        "payload": {
            "before": "A stranger leaves a sealed envelope on your table. You hope it holds",
            "after": ".",
            "placeholder": "a one-way ticket, a cipher, an old map...",
        },
    },
    {
        "slug": "fb_color_taste",
        "category_id": "atmosphere_light",
        "prompt_type": "fill_blank",
        "payload": {
            "before": "If my current mood were a room, it would smell like",
            "after": ".",
            "placeholder": "wet asphalt, roasted coffee, sea salt, old paper...",
        },
    },
    {
        "slug": "fb_dream_door",
        "category_id": "escapism_realism",
        "prompt_type": "fill_blank",
        "payload": {
            "before": "If I could control one thing in my dream tonight, it would be",
            "after": ".",
            "placeholder": "flying, visiting the past, walking the ocean floor...",
        },
    },
    {
        "slug": "fb_last_song",
        "category_id": "social_warmth",
        "prompt_type": "fill_blank",
        "payload": {
            "before": "On a long midnight road trip, I definitely need",
            "after": "with me.",
            "placeholder": "my closest friend, pure solitude, loud music...",
        },
    },
    {
        "slug": "fb_rule_break",
        "category_id": "order_chaos",
        "prompt_type": "fill_blank",
        "payload": {
            "before": "If I could switch off one law of physics for tonight, I'd turn off",
            "after": ".",
            "placeholder": "gravity, time, distance, sound...",
        },
    },
    {
        "slug": "fb_cinema_escape",
        "category_id": "emotional_depth",
        "prompt_type": "fill_blank",
        "payload": {
            "before": "When the film ends tonight, the lingering feeling I want most is",
            "after": ".",
            "placeholder": "peace, awe, adrenaline, sweet melancholy...",
        },
    },
    {
        "slug": "fb_empty_theater",
        "category_id": "atmosphere_light",
        "prompt_type": "fill_blank",
        "payload": {
            "before": "An entire empty theater opens just for you; as the curtain lifts, you feel",
            "after": ".",
            "placeholder": "freedom, a shiver, curiosity, quiet warmth...",
        },
    },
    {
        "slug": "fb_secret_room",
        "category_id": "cognitive_mystery",
        "prompt_type": "fill_blank",
        "payload": {
            "before": "You find a locked door in your home you never noticed before; your first instinct is",
            "after": ".",
            "placeholder": "open it now, listen closely, step back, laugh...",
        },
    },
    {
        "slug": "fb_tonight_need",
        "category_id": "patience_pacing",
        "prompt_type": "fill_blank",
        "payload": {
            "before": "After a day like today, what I really need right now is",
            "after": ".",
            "placeholder": "a gripping thriller, a quiet drama, pure laughs...",
        },
    },
]


def seed_prompts() -> int:
    """Idempotently upsert all active prompts and soft-retire deprecated slugs."""
    upsert_sql = """
        INSERT INTO prompts (slug, category_id, prompt_type, payload, weight, is_active)
        VALUES (%(slug)s, %(category_id)s, %(prompt_type)s, %(payload)s, 1.0, true)
        ON CONFLICT (slug) DO UPDATE SET
            category_id = EXCLUDED.category_id,
            prompt_type = EXCLUDED.prompt_type,
            payload = EXCLUDED.payload,
            is_active = true
    """
    retire_sql = "UPDATE prompts SET is_active = false WHERE slug = ANY(%s)"
    rows = [{**p, "payload": Jsonb(p["payload"])} for p in SEED_PROMPTS]
    with get_connection() as conn, conn.cursor() as cur:
        cur.executemany(upsert_sql, rows)
        cur.execute(retire_sql, (list(RETIRED_SLUGS),))
        conn.commit()
    return len(rows)


if __name__ == "__main__":
    count = seed_prompts()
    print(f"Seeded {count} active prompts and retired {len(RETIRED_SLUGS)} legacy slugs in Supabase.")
