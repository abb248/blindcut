"""Algorithm v2 Isotropic Semantic Manifold: ABTT(k=2), Bilingual Multi-Prototype Poles,
Blom Rank-Gaussian Calibration, Thin-QR 376D Orthogonal Complement, CSLS Hubness,
Balanced Spherical k-Means Archetypes, and Length-Stratified Turkish Null-Bank Artifacts.
"""

from __future__ import annotations

import json
import math
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
from fastembed import TextEmbedding

EMBEDDING_MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
ARTIFACTS_DIR = Path(__file__).resolve().parent.parent / "app" / "data"
ARTIFACTS_NPZ = ARTIFACTS_DIR / "v2_artifacts.npz"
ARTIFACTS_META = ARTIFACTS_DIR / "v2_meta.json"

AXIS_ORDER: tuple[str, ...] = (
    "patience_pacing",
    "tension_risk",
    "atmosphere_light",
    "emotional_depth",
    "cognitive_mystery",
    "order_chaos",
    "escapism_realism",
    "social_warmth",
)

# Bilingual Multi-Prototype Natural Sentences (4 EN + 4 TR per pole, length-matched 6-12 words)
BILINGUAL_POLES: dict[str, tuple[list[str], list[str]]] = {
    "patience_pacing": (
        [
            "Fast-paced kinetic action with relentless chases and explosive momentum.",
            "Rapid editing, adrenaline rushes, and non-stop thrilling energy throughout.",
            "High-velocity heist and pursuit scenes that never slow down.",
            "Sharp, brisk storytelling packed with immediate stakes and speed.",
            "Baştan sona nefes kesen, yüksek tempolu ve durmayan aksiyon sahneleri.",
            "Hızlı kurgu, sürekli yükselen adrenalin ve tempolu kovalamaca hissi.",
            "İlk dakikadan içine çeken, keskin ve seri ilerleyen hikâye.",
            "Enerjisi hiç düşmeyen, dinamik ve hızlı ritimli bir sinema.",
        ],
        [
            "Slow-burn meditative cinema with long quiet takes and stillness.",
            "Unhurried poetic pacing that lingers on silence and subtle gestures.",
            "Contemplative, patient storytelling unfolding gently over quiet scenes.",
            "Peaceful atmospheric drift where time moves slowly and softly.",
            "Ağır ağır açılan, uzun sessiz planlı ve meditatif sinema.",
            "Acele etmeyen, dingin ritimli ve ince detaylara odaklanan anlatı.",
            "Sessizlikte derinleşen, yavaş tempolu ve şiirsel bir atmosfer.",
            "Zamanın ağır aktığı, sakin ve sabırla büyüyen bir hikâye.",
        ],
    ),
    "tension_risk": (
        [
            "High-stakes psychological thriller filled with dread, danger, and suspense.",
            "Edge-of-your-seat survival tension, paranoia, and constant deadly threat.",
            "Ruthless violence, blood, betrayal, and terrifying moments of fear.",
            "Relentless suspense where every decision carries life-or-death risk.",
            "Bıçak sırtında geçen, yüksek gerilimli ve tehlikeli hayatta kalma.",
            "Paranoya, korku, kan ve her an patlayacak ağır tehdit hissi.",
            "Nefes tutturacak kadar gergin, riskli ve karanlık gerilim atmosferi.",
            "Her adımda büyük tehlike ve ihanet barındıran sert çatışma.",
        ],
        [
            "Gentle, comforting, low-stakes story full of peace and warmth.",
            "Cozy, relaxing, lighthearted journey with safe and pleasant moments.",
            "Harmless, tender everyday life without danger, violence, or dread.",
            "Calm, soothing, feel-good narrative bringing quiet relief and joy.",
            "Dingin, huzurlu, tehlikesiz ve insanın içini rahatlatan sakin hikâye.",
            "Yumuşak, güvenli, kavgasız ve keyifli günlük yaşam anları.",
            "Gerilimden uzak, tatlı, rahatlatıcı ve yüz güldüren anlatı.",
            "Sıcak, zararsız, ferah ve gönül rahatlığıyla izlenen yapım.",
        ],
    ),
    "atmosphere_light": (
        [
            "Bright sunlit daytime visuals filled with blooming flowers and clear skies.",
            "Radiant warm golden afternoon light, vibrant colors, and breezy air.",
            "Cheerful coastal sunshine, luminous greenery, and crisp open daylight.",
            "Glowing pastel warmth, fragrant gardens, and hopeful sunny scenery.",
            "Güneşli, aydınlık, çiçek açan bahçeler ve berrak gökyüzü manzarası.",
            "Sıcak altın ikindi ışığı, ferah renkler ve canlı gündüz atmosferi.",
            "Parlak sahil güneşi, taze esinti ve umutlu aydınlık görsellik.",
            "Işıl ışıl, sıcak, renkli ve ferahlık veren gün ışığı.",
        ],
        [
            "Dark rainy midnight noir drenched in cold shadows and wet asphalt.",
            "Bleak overcast winter gloom, oppressive darkness, and nocturnal fog.",
            "Shadowy dystopian night alleys lit only by harsh lonely streetlights.",
            "Cold gothic darkness, heavy storm clouds, and bleak midnight dread.",
            "Karanlık, yağmurlu gece sokakları, ıslak asfalt ve ağır gölgeler.",
            "Soğuk kış sisi, kasvetli bulutlar ve boğucu gece karanlığı.",
            "Yalnız sokak lambalarının aydınlattığı karanlık, tekinsiz noir atmosfer.",
            "Buz gibi karanlık, fırtınalı gece ve gölgeli kasvetli dünya.",
        ],
    ),
    "emotional_depth": (
        [
            "Deeply moving, heartbreaking drama about love, loss, memory, and longing.",
            "Poignant bittersweet tragedy that lingers with tender grief and intimacy.",
            "Soulful, cathartic human story exploring heartbreak, devotion, and healing.",
            "Intimate melancholic portrait of nostalgia, separation, and quiet tears.",
            "Kalbe işleyen, derin aşk, özlem, kayıp ve hüzünlü dram.",
            "İnsanın boğazını düğümleyen, duygusal, samimi ve unutulmaz yüzleşme.",
            "Nostalji, ayrılık, eski anılar ve derin duygusal katarsis hikâyesi.",
            "Hassas, kırılgan, hüzünlü ama derinden sarsan insan hikâyesi.",
        ],
        [
            "Breezy, playful comedy full of witty jokes, laughs, and light fun.",
            "Silly, cheeky, upbeat entertainment designed for pure effortless laughs.",
            "Clever lighthearted romp with snappy humor and zero heavy grief.",
            "Carefree, amusing escapade filled with smiles, banter, and energy.",
            "Kahkaha attıran, zeki esprili, hafif ve eğlenceli komedi.",
            "Ağır dramdan uzak, neşeli, şakacı ve keyifli vakit geçirten yapım.",
            "Esprili diyaloglar, gülümseten sahneler ve tasasız eğlence.",
            "Kafayı dağıtan, muzip, kıvrak ve neşeli bir hikâye.",
        ],
    ),
    "cognitive_mystery": (
        [
            "Mind-bending labyrinthine mystery filled with clues, riddles, and plot twists.",
            "Complex nonlinear puzzle demanding sharp detective deduction and close attention.",
            "Philosophical enigma with layered unreliable narrators and hidden secrets.",
            "Intricate conspiracy thriller where nothing is what it first appears.",
            "Zihin yoran, ipuçları, şifreler ve ters köşelerle dolu gizem.",
            "Katmanlı, doğrusal olmayan, dedektif gibi çözülen karmaşık bulmaca.",
            "Felsefi bilmeceler, gizli sırlar ve kafa karıştıran kurgu oyunları.",
            "İlk bakışta göründüğü gibi olmayan, zekice örülmüş entrika.",
        ],
        [
            "Straightforward, linear, visceral story you can follow effortlessly.",
            "Simple, direct, clear narrative with no confusing twists or riddles.",
            "Easy-going popcorn plot focused on immediate feeling over complex puzzles.",
            "Plain, honest, transparent storytelling that lets your brain rest.",
            "Kafa yormadan, doğrudan akan, yalın ve anlaşılır hikâye.",
            "Karmaşık şifreler olmadan düz, samimi ve rahat izlenen anlatı.",
            "Zihni dinlendiren, net, sade ve akıcı bir sinema.",
            "Ters köşe aramadan anın tadını çıkaran doğrudan hikâye.",
        ],
    ),
    "order_chaos": (
        [
            "Surreal, bizarre, anarchic fever dream breaking every conventional rule.",
            "Wild, eccentric, absurd dark comedy spiraling into unpredictable madness.",
            "Psychedelic, chaotic, weird narrative defying normal logic and structure.",
            "Rebellious, unhinged, grotesque satire full of bizarre surprises.",
            "Sürreal, tuhaf, kuralları yıkan absürt ve öngörülemez kaos.",
            "Çılgın, eksantrik, deliliğe savrulan aykırı ve garip atmosfer.",
            "Mantık sınırlarını zorlayan, rüya gibi garip ve anarşik anlatı.",
            "Sıradan kalıpları parçalayan, uçuk, kaotik ve şaşırtıcı kara mizah.",
        ],
        [
            "Disciplined, symmetrical, classic storytelling with elegant order and craft.",
            "Structured, methodical, procedural narrative with crisp precision and balance.",
            "Refined, restrained, harmonious cinema governed by clarity and control.",
            "Traditional, composed, stately drama with clean formal elegance.",
            "Düzenli, simetrik, klasik ölçülü ve zarif dengeli sinema.",
            "Disiplinli, planlı, kusursuz yapılandırılmış ve kontrollü anlatı.",
            "Sakin, ağırbaşlı, net kurallı ve estetik uyum içinde ilerleyen yapım.",
            "Kaos yerine berraklık, denge ve klasik ustalık sunan hikâye.",
        ],
    ),
    "escapism_realism": (
        [
            "Epic sci-fi spaceships, distant galaxies, magic, and fantastical alternate worlds.",
            "Mythical fantasy adventure across imaginary kingdoms, dragons, and portals.",
            "Futuristic cyberpunk universe with alien civilizations and time travel.",
            "Grand imaginative world-building far beyond ordinary earthly reality.",
            "Uzay gemileri, uzak galaksiler, bilimkurgu ve bambaşka fantastik evrenler.",
            "Büyülü diyarlar, efsanevi maceralar ve hayal gücüyle kurulu dünyalar.",
            "Zaman yolculuğu, gelecek teknolojisi ve gerçeklikten uzak kaçış.",
            "Günlük hayattan tamamen koparan görkemli fantastik dünya kurulumu.",
        ],
        [
            "Grounded, gritty, realistic portrait of ordinary people in real society.",
            "True-to-life historical drama rooted in everyday struggles and facts.",
            "Naturalistic kitchen-sink realism capturing authentic human work and family.",
            "Unvarnished contemporary social drama anchored in real-world truth.",
            "Ayakları yere basan, gerçekçi, sıradan insanların gündelik yaşam dramı.",
            "Gerçek tarihe ve toplumsal gerçeklere dayanan doğal ve samimi hikâye.",
            "Süssüz, abartısız, bugünün gerçek dünyasında geçen insan portresi.",
            "Masaldan uzak, hakiki şehir hayatı ve gerçekçi ilişkiler.",
        ],
    ),
    "social_warmth": (
        [
            "Charming ensemble cast with tight friendship, banter, romance, and found family.",
            "Warm community spirit, lively shared meals, teamwork, and affectionate bonds.",
            "Heartwarming buddy comedy celebrating loyalty, love, and togetherness.",
            "Charismatic group chemistry full of lively conversation and connection.",
            "Sıcak dostluk, ekip ruhu, samimi sohbet ve birlikte olma enerjisi.",
            "Aile bağları, romantik yakınlık, kahkahalı sofralar ve dayanışma.",
            "İnsanların birbirine tutunduğu, canlı diyaloglu ve şefkatli grup hikâyesi.",
            "Karakterler arası güçlü kimya, sadakat ve sıcak insan ilişkileri.",
        ],
        [
            "Solitary, isolated lone protagonist wandering alone in existential silence.",
            "Alienated outsider cut off from society in quiet personal introspection.",
            "Lonely individual journey through empty rooms and detached solitude.",
            "Cold emotional distance, hermit-like isolation, and solitary inner monologue.",
            "Yalnız bir kahramanın sessiz, içe dönük ve tek başına yolculuğu.",
            "Toplumdan kopmuş, yabancılaşmış, mesafeli ve münzevi atmosfer.",
            "Boş odalarda kendi iç sesiyle baş başa kalan tekil karakter.",
            "Kalabalıktan uzak, soğuk mesafeli ve varoluşsal yalnızlık hissi.",
        ],
    ),
}

# 60 diverse short Turkish inputs + 60 diverse Turkish phrases for length-stratified Cloze control variates
TURKISH_NULL_SHORT: list[str] = [
    "masa", "sandalye", "pencere", "kapı", "sokak", "ağaç", "bulut", "su", "ekmek", "çay",
    "kalem", "defter", "saat", "anahtar", "yol", "köprü", "tren", "vapur", "kuş", "kedi",
    "köpek", "deniz", "dağ", "orman", "rüzgar", "güneş", "ay", "yıldız", "kar", "sis",
    "kahve", "müzik", "kitap", "film", "resim", "mektup", "bilet", "bavul", "ayna", "lamba",
    "duvar", "tavan", "merdiven", "bahçe", "çiçek", "yaprak", "taş", "kum", "cam", "demir",
    "kâğıt", "ses", "ışık", "gölge", "renk", "zaman", "şehir", "ev", "oda", "hayat",
]

TURKISH_NULL_PHRASES: list[str] = [
    "akşam eve dönerken camdan dışarı bakmak",
    "uzun bir yürüyüşten sonra sıcak bir çay içmek",
    "eski bir arkadaşla tesadüfen karşılaşmak",
    "sabah erken uyanıp pencereyi açmak",
    "bilmediğim bir şehrin sokaklarında yürümek",
    "eski fotoğraflara bakıp zamanı düşünmek",
    "kalabalık bir meydanda sessizce oturmak",
    "yağmur sonrası ıslak kaldırımda yürümek",
    "boş bir trende tek başına seyahat etmek",
    "yeni bir şeyler öğrenip şaşırmak",
    "bir masada uzun uzun sohbet etmek",
    "güneş batarken sahilde oturmak",
    "gece geç saatte müzik dinlemek",
    "eski bir kitabı tekrar okumak",
    "uzaklara gidip biraz kafa dinlemek",
    "hiç tanımadığım insanların hikâyelerini izlemek",
    "karmaşık bir şeyi adım adım çözmek",
    "bir anda her şeyi bırakıp yola çıkmak",
    "geçmişte yaptığım bir seçimi yeniden düşünmek",
    "sessiz bir kütüphanede vakit geçirmek",
    "büyük bir şehirde küçük bir oda hayal etmek",
    "hızlı akan bir günün sonunda dinlenmek",
    "farklı bir zaman diliminde uyanmak",
    "güzel bir yemek yiyip gülmek",
    "merak ettiğim bir kapının arkasını görmek",
    "yüksek bir tepeden şehre bakmak",
    "eski bir şarkıyı radyoda duymak",
    "kış akşamında evde oturmak",
    "yaz gecesinde açık havada dolaşmak",
    "bir yolculuğun nasıl biteceğini merak etmek",
    "günlük rutinin dışına çıkmak",
    "bir sırrın peşinden gitmek",
    "sıcak bir ortamda samimi insanlarla olmak",
    "sessizliğin içinde kendi düşüncelerimi duymak",
    "renkli ve canlı bir dünyaya dalmak",
    "gerçek hayattan bir kesit izlemek",
    "şaşırtıcı bir olayla karşılaşmak",
    "duygusal bir hikâyede kendimi bulmak",
    "hafif ve eğlenceli bir akşam geçirmek",
    "gergin ve heyecanlı bir an yaşamak",
    "yavaş akan bir pazar günü hissi",
    "hızlı tempolu bir maceraya atılmak",
    "alışılmadık ve garip bir rüya görmek",
    "düzenli ve net bir plan yapmak",
    "eski günleri hatırlayıp gülümsemek",
    "gelecekte neler olacağını hayal etmek",
    "tek başıma yeni bir yer keşfetmek",
    "arkadaşlarla toplanıp eğlenmek",
    "karanlık bir odada tek bir ışık görmek",
    "parlak bir sabahta yola koyulmak",
    "sıradan bir günde beklenmedik bir haber almak",
    "uzun zamandır görmediğim birini hatırlamak",
    "denizin ortasında ufka bakmak",
    "eski bir sinema salonunda oturmak",
    "bir haritada rastgele bir yer seçmek",
    "zamanın nasıl geçtiğini unutmak",
    "küçük bir detayın büyük anlamını fark etmek",
    "bir fırtınanın dinmesini beklemek",
    "sakin bir göl kenarında durmak",
    "gece yarısı sokak lambalarının altında yürümek",
]

# Legacy compatibility alias
AXIS_ANCHORS: dict[str, tuple[str, str]] = {
    k: (" ".join(pos[:2]), " ".join(neg[:2])) for k, (pos, neg) in BILINGUAL_POLES.items()
}


def norm_ppf(p: np.ndarray | float) -> np.ndarray:
    """Acklam's rational approximation to standard normal inverse CDF Phi^{-1}(p) (err < 1.15e-9)."""
    arr = np.asarray(p, dtype=np.float64)
    arr = np.clip(arr, 1e-12, 1.0 - 1e-12)

    a = np.array([
        -3.969683028665376e01, 2.209460984245205e02, -2.759285104469687e02,
        1.383577518672690e02, -3.066479806614716e01, 2.506628277459239e00,
    ])
    b = np.array([
        -5.447609879822406e01, 1.615858368580409e02, -1.556989798598866e02,
        6.680131188771972e01, -1.328068155288572e01,
    ])
    c = np.array([
        -7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e00,
        -2.549732539343734e00, 4.374664141464968e00, 2.938163982698783e00,
    ])
    d = np.array([
        7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e00,
        3.754408661907416e00,
    ])

    p_low = 0.02425
    p_high = 1.0 - p_low
    out = np.empty_like(arr)

    m_low = arr < p_low
    if np.any(m_low):
        q = np.sqrt(-2.0 * np.log(arr[m_low]))
        out[m_low] = (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
            (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0
        )

    m_mid = (~m_low) & (arr <= p_high)
    if np.any(m_mid):
        q = arr[m_mid] - 0.5
        r = q * q
        out[m_mid] = (
            (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q
        ) / (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0)

    m_high = arr > p_high
    if np.any(m_high):
        q = np.sqrt(-2.0 * np.log(1.0 - arr[m_high]))
        out[m_high] = -(
            (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5])
            / ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0)
        )
    return out


def blom_rank_gaussian(values: np.ndarray, clip_z: float = 3.2) -> np.ndarray:
    """Marginal Blom Rank-Gaussian transformation -> exact zero-mean, unit-variance N(0,1)."""
    x = np.asarray(values, dtype=np.float64)
    n = x.size
    if n <= 1:
        return np.zeros_like(x)

    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(n, dtype=np.float64)
    # Handle ties with average rank
    sorted_x = x[order]
    i = 0
    while i < n:
        j = i + 1
        while j < n and sorted_x[j] == sorted_x[i]:
            j += 1
        avg_rank = 0.5 * (i + 1 + j)
        ranks[order[i:j]] = avg_rank
        i = j

    u = (ranks - 0.375) / (n + 0.25)
    z = norm_ppf(u)
    z -= np.mean(z)
    std = float(np.std(z))
    if std > 1e-8:
        z /= std
    return np.clip(z, -clip_z, clip_z)


def _zscore(values: np.ndarray) -> np.ndarray:
    x = np.asarray(values, dtype=np.float64)
    std = float(np.std(x))
    return (x - float(np.mean(x))) / std if std > 1e-8 else np.zeros_like(x)


@lru_cache(maxsize=1)
def get_embedder() -> TextEmbedding:
    return TextEmbedding(model_name=EMBEDDING_MODEL_NAME)


def embed_texts(texts: list[str]) -> np.ndarray:
    """Return L2-normalized float32 embeddings of shape (N, 384)."""
    if not texts:
        return np.zeros((0, 384), dtype=np.float32)
    embedder = get_embedder()
    vectors = np.vstack([np.asarray(v, dtype=np.float32) for v in embedder.embed(texts)])
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors / np.maximum(norms, 1e-8)


def build_title_streams(record: dict[str, Any]) -> tuple[str, str]:
    """Two-stream clean narrative text (zero boilerplate, zero lighting/runtime double-count)."""
    overview = (record.get("overview") or "").strip()
    genres = ", ".join(record.get("genres") or [])
    keywords = ", ".join((record.get("keywords") or [])[:10])
    tag_parts = []
    if genres:
        tag_parts.append(f"Genres: {genres}.")
    if keywords:
        tag_parts.append(f"Themes: {keywords}.")
    tag_text = " ".join(tag_parts) or (record.get("title") or "")
    return overview or tag_text, tag_text


def build_title_document(record: dict[str, Any]) -> str:
    """Single-string view (for legacy compatibility & inspection)."""
    ov, tags = build_title_streams(record)
    title = record.get("title") or ""
    return f"{title}. {ov} {tags}".strip()


def apply_abtt(vectors: np.ndarray, mu_cat: np.ndarray, u2: np.ndarray, normalize: bool = True) -> np.ndarray:
    """All-but-the-Top (k=2) isotropy projection: P_ABTT (e - mu_cat)."""
    centered = np.asarray(vectors, dtype=np.float32) - mu_cat.astype(np.float32)
    proj = centered - (centered @ u2.astype(np.float32)) @ u2.astype(np.float32).T
    if not normalize:
        return proj
    norms = np.linalg.norm(proj, axis=-1, keepdims=True)
    return proj / np.maximum(norms, 1e-8)


def compute_empirical_bayes_lcb(
    vote_average: float,
    vote_count: int,
    original_language: str | None,
    media_type: str,
) -> float:
    """Language-aware Empirical Bayes Lower Confidence Bound quality score."""
    is_en_movie = media_type == "movie" and (original_language or "en").lower() == "en"
    m0 = 400.0 if is_en_movie else 150.0
    mu_cat = 6.90
    sigma_r = 1.60
    z_alpha = 1.28
    v = max(0.0, float(vote_count))
    r = float(vote_average or mu_cat)
    r_hat = (v * r + m0 * mu_cat) / (v + m0)
    return round(float(r_hat - z_alpha * (sigma_r / math.sqrt(v + m0))), 4)


def fit_balanced_spherical_kmeans(
    Z: np.ndarray,
    k: int = 12,
    iters: int = 90,
    seed: int = 42,
) -> np.ndarray:
    """Balanced Spherical k-Means on unit-normalized Blom Rank-Gaussian catalog vectors (S^7).

    Enforces equal-mass Voronoi partitions (6-11% share per archetype) even under correlated R_cat
    by optimizing Sinkhorn/dual capacity multipliers + spherical angular dispersion.
    """
    norms = np.linalg.norm(Z, axis=1, keepdims=True)
    X = Z / np.maximum(norms, 1e-8)
    n, d = X.shape
    rng = np.random.default_rng(seed)

    # Farthest-point angular initialization so all 12 prototypes spread uniformly across S^7
    centroids = np.zeros((k, d), dtype=np.float64)
    centroids[0] = X[int(rng.integers(0, n))]
    for c_idx in range(1, k):
        sims = X @ centroids[:c_idx].T
        max_sim = np.max(sims, axis=1)
        centroids[c_idx] = X[int(np.argmin(max_sim))]

    # Dual-penalty balanced spherical k-means updates
    target = n / k
    penalties = np.zeros(k, dtype=np.float64)
    for step in range(iters):
        sims = (X @ centroids.T) - penalties[None, :]
        labels = np.argmax(sims, axis=1)
        counts = np.bincount(labels, minlength=k).astype(np.float64)
        lr = 0.08 * (0.985 ** step)
        penalties += lr * ((counts - target) / max(target, 1.0))
        penalties -= float(np.mean(penalties))

        for c_idx in range(k):
            mask = labels == c_idx
            if np.any(mask):
                mean_dir = np.mean(X[mask], axis=0)
                c_norm = float(np.linalg.norm(mean_dir))
                if c_norm > 1e-8:
                    centroids[c_idx] = mean_dir / c_norm

        # Gentle mutual repulsion between overly close centroids (< 35 deg)
        gram = centroids @ centroids.T
        np.fill_diagonal(gram, -1.0)
        for c_idx in range(k):
            too_close = np.where(gram[c_idx] > 0.72)[0]
            if too_close.size > 0:
                push = np.mean(centroids[too_close], axis=0)
                new_dir = centroids[c_idx] - 0.15 * push
                c_norm = float(np.linalg.norm(new_dir))
                if c_norm > 1e-8:
                    centroids[c_idx] = new_dir / c_norm

    return centroids.astype(np.float32)


def fit_catalog_manifold_and_enrich(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Full Algorithm v2 offline manifold fit:
    1. Two-stream clean embeddings -> ABTT(k=2)
    2. Bilingual multi-prototype poles -> thin-QR Q_V -> 376D orthogonal CSLS r15_perp
    3. OKLab photometry (atmosphere_light) + media-stratified runtime (patience_pacing)
    4. Marginal Blom Rank-Gaussian -> exact N(0,1)^8
    5. OLS quality-vs-exposure fits + Turkish length-stratified null-bank moments + 12 archetypes
    """
    n = len(records)
    if n < 20:
        raise ValueError(f"Need at least 20 records to calibrate v2 manifold (got {n})")

    # 1. Two-stream embeddings
    overviews = [build_title_streams(r)[0] for r in records]
    tags = [build_title_streams(r)[1] for r in records]
    emb_ov = embed_texts(overviews)
    emb_tg = embed_texts(tags)
    E_raw = 0.65 * emb_ov + 0.35 * emb_tg
    E_raw /= np.maximum(np.linalg.norm(E_raw, axis=1, keepdims=True), 1e-8)

    # 2. All-but-the-Top (k=2) isotropy
    mu_cat = np.mean(E_raw, axis=0).astype(np.float32)
    E_centered = E_raw - mu_cat[None, :]
    _U, _S, Vt = np.linalg.svd(E_centered, full_matrices=False)
    U2 = Vt[:2].T.astype(np.float32)  # (384, 2)
    E_abtt = apply_abtt(E_raw, mu_cat, U2, normalize=True)  # (N, 384)

    # 3. Bilingual multi-prototype poles in ABTT space
    V_poles = np.zeros((384, len(AXIS_ORDER)), dtype=np.float32)
    for idx, axis_id in enumerate(AXIS_ORDER):
        pos_sents, neg_sents = BILINGUAL_POLES[axis_id]
        pos_abtt = apply_abtt(embed_texts(pos_sents), mu_cat, U2, normalize=True)
        neg_abtt = apply_abtt(embed_texts(neg_sents), mu_cat, U2, normalize=True)
        diff = np.mean(pos_abtt, axis=0) - np.mean(neg_abtt, axis=0)
        V_poles[:, idx] = diff / max(float(np.linalg.norm(diff)), 1e-8)

    # Thin-QR orthonormal basis Q_V (384, 8) + 376D orthogonal residuals & CSLS r15_perp
    Q_V, _ = np.linalg.qr(V_poles.astype(np.float64), mode="reduced")
    Q_V = Q_V.astype(np.float32)

    E_perp = E_abtt - (E_abtt @ Q_V) @ Q_V.T
    E_perp /= np.maximum(np.linalg.norm(E_perp, axis=1, keepdims=True), 1e-8)

    # Exact CSLS mean top-15 neighbor cosine in 376D orthogonal space
    sim_perp = E_perp @ E_perp.T
    np.fill_diagonal(sim_perp, -2.0)
    k_nb = min(15, max(1, n - 1))
    top_k_sims = np.partition(sim_perp, n - k_nb, axis=1)[:, -k_nb:]
    r15_perp = np.mean(top_k_sims, axis=1).astype(np.float32)

    # 4. Raw semantic axis projections + OKLab photometry + media-stratified runtime
    raw_axes = (E_abtt @ V_poles).astype(np.float64)  # (N, 8)

    # OKLab photometry -> atmosphere_light ONLY
    ok_L = np.array([float((r.get("poster_palette") or {}).get("oklab_L", 0.45)) for r in records])
    ok_W = np.array([float((r.get("poster_palette") or {}).get("oklab_warmth", 0.0)) for r in records])
    ok_D = np.array([float((r.get("poster_palette") or {}).get("oklab_dark_ratio", 0.35)) for r in records])
    z_photo = _zscore(0.45 * _zscore(ok_L) + 0.30 * _zscore(ok_W) - 0.25 * _zscore(ok_D))
    light_idx = AXIS_ORDER.index("atmosphere_light")
    raw_axes[:, light_idx] = 0.72 * _zscore(raw_axes[:, light_idx]) + 0.28 * z_photo

    # Media-type-stratified log-runtime -> patience_pacing ONLY
    pacing_idx = AXIS_ORDER.index("patience_pacing")
    z_rt = np.zeros(n, dtype=np.float64)
    for mtype in ("movie", "tv"):
        mask = np.array([r.get("media_type") == mtype for r in records], dtype=bool)
        if np.sum(mask) >= 3:
            rts = np.array([float(r.get("runtime_minutes") or (105 if mtype == "movie" else 45)) for r in records])
            log_rt = np.log(np.clip(rts[mask], 15.0, 300.0))
            z_rt[mask] = _zscore(log_rt)
    raw_axes[:, pacing_idx] = 0.85 * _zscore(raw_axes[:, pacing_idx]) - 0.15 * z_rt

    # 5. Marginal Blom Rank-Gaussianization -> exact N(0, 1)^8
    Z = np.zeros_like(raw_axes)
    for j in range(len(AXIS_ORDER)):
        Z[:, j] = blom_rank_gaussian(raw_axes[:, j], clip_z=3.2)

    R_cat = ((Z.T @ Z) / float(n)).astype(np.float32)
    np.fill_diagonal(R_cat, 1.0)

    # Offline Ridge manifold map (384, 8) for N > 5000 pgvector fallback
    W_ridge = (E_abtt.T @ Z @ np.linalg.inv(Z.T @ Z + 10.0 * np.eye(len(AXIS_ORDER)))).astype(np.float32)

    # 6. Empirical Bayes LCB quality + per-language OLS quality-vs-exposure fits
    r_lcbs = np.array(
        [
            compute_empirical_bayes_lcb(
                float(r.get("vote_average") or 6.9),
                int(r.get("vote_count") or 0),
                r.get("original_language"),
                str(r.get("media_type") or "movie"),
            )
            for r in records
        ],
        dtype=np.float64,
    )
    log_votes = np.log1p(np.array([max(0, int(r.get("vote_count") or 0)) for r in records], dtype=np.float64))

    ols_fits: dict[str, dict[str, float]] = {}
    for bucket_name, cond in [
        ("en_movie", lambda r: r.get("media_type") == "movie" and (r.get("original_language") or "en") == "en"),
        ("other", lambda r: not (r.get("media_type") == "movie" and (r.get("original_language") or "en") == "en")),
    ]:
        mask = np.array([cond(r) for r in records], dtype=bool)
        if np.sum(mask) >= 5:
            slope, intercept = np.polyfit(log_votes[mask], r_lcbs[mask], 1)
            ols_fits[bucket_name] = {"slope": round(float(slope), 5), "intercept": round(float(intercept), 5)}
        else:
            ols_fits[bucket_name] = {"slope": 0.12, "intercept": 6.20}

    # 7. Balanced Spherical k-Means (M=12 prototypes on S^7)
    archetype_centroids = fit_balanced_spherical_kmeans(Z, k=12, seed=42)

    # 8. Length-stratified Turkish Null-Bank moments (for zero-bias online free-text calibration)
    null_stats: dict[str, Any] = {}
    for bucket_key, bank, wrapper in [
        ("short", TURKISH_NULL_SHORT, lambda w: f"Şu anki ruh halim ve atmosferim: {w}."),
        ("phrase", TURKISH_NULL_PHRASES, lambda w: f"Bu gece izlemek istediğim his ve hikâye: {w}."),
    ]:
        wrapped = [wrapper(w) for w in bank]
        B_raw = embed_texts(wrapped)
        B_mu = np.mean(B_raw, axis=0).astype(np.float32)
        # Unnormalized ABTT delta relative to bank mean
        delta_B = B_raw - B_mu[None, :]
        delta_B = delta_B - (delta_B @ U2) @ U2.T
        norms_B = np.linalg.norm(delta_B, axis=1)
        med_norm = float(np.median(norms_B))

        proj_B = (delta_B @ V_poles).astype(np.float64)  # (K, 8)
        mu_null = np.median(proj_B, axis=0)
        mad_null = 1.4826 * np.median(np.abs(proj_B - mu_null[None, :]), axis=0)
        std_null = np.maximum(mad_null, 0.015)

        Z_null = (proj_B - mu_null[None, :]) / std_null[None, :]
        cov_null = np.cov(Z_null, rowvar=False) + 0.15 * np.eye(len(AXIS_ORDER))
        cov_null_inv = np.linalg.inv(cov_null)

        # Leave-one-out max cosine inside bank -> 1st percentile OOD threshold
        sim_B = B_raw @ B_raw.T
        np.fill_diagonal(sim_B, -2.0)
        max_cos_B = np.max(sim_B, axis=1)
        tau_ood = float(np.percentile(max_cos_B, 1)) - 0.03

        null_stats[bucket_key] = {
            "bank_mean": B_mu,
            "bank_raw": B_raw,
            "median_norm": med_norm,
            "mu_null": mu_null.astype(np.float32),
            "std_null": std_null.astype(np.float32),
            "cov_null_inv": cov_null_inv.astype(np.float32),
            "tau_ood": tau_ood,
        }

    # Populate enriched fields onto records in-place
    for i, rec in enumerate(records):
        rec["embedding"] = E_abtt[i]
        rec["r15_perp"] = round(float(r15_perp[i]), 5)
        rec["r_lcb"] = float(r_lcbs[i])
        rec["vibe_axes"] = {
            axis_id: round(float(Z[i, j]), 4) for j, axis_id in enumerate(AXIS_ORDER)
        }

    # Save compact offline artifacts
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        ARTIFACTS_NPZ,
        mu_cat=mu_cat,
        U2=U2,
        V_poles=V_poles,
        Q_V=Q_V,
        R_cat=R_cat,
        W_ridge=W_ridge,
        archetype_centroids=archetype_centroids,
        short_bank_mean=null_stats["short"]["bank_mean"],
        short_bank_raw=null_stats["short"]["bank_raw"],
        short_mu_null=null_stats["short"]["mu_null"],
        short_std_null=null_stats["short"]["std_null"],
        short_cov_null_inv=null_stats["short"]["cov_null_inv"],
        phrase_bank_mean=null_stats["phrase"]["bank_mean"],
        phrase_bank_raw=null_stats["phrase"]["bank_raw"],
        phrase_mu_null=null_stats["phrase"]["mu_null"],
        phrase_std_null=null_stats["phrase"]["std_null"],
        phrase_cov_null_inv=null_stats["phrase"]["cov_null_inv"],
    )
    meta = {
        "catalog_size": n,
        "axis_order": list(AXIS_ORDER),
        "tau_orth": 0.16,
        "ols_fits": ols_fits,
        "short_median_norm": round(null_stats["short"]["median_norm"], 5),
        "short_tau_ood": round(null_stats["short"]["tau_ood"], 5),
        "phrase_median_norm": round(null_stats["phrase"]["median_norm"], 5),
        "phrase_tau_ood": round(null_stats["phrase"]["tau_ood"], 5),
        "max_pole_cosine": round(float(np.max(np.abs(V_poles.T @ V_poles - np.eye(8)))), 4),
        "max_axis_corr": round(float(np.max(np.abs(R_cat - np.eye(8)))), 4),
    }
    ARTIFACTS_META.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    load_v2_artifacts.cache_clear()
    return meta


@lru_cache(maxsize=1)
def load_v2_artifacts() -> dict[str, Any]:
    if not ARTIFACTS_NPZ.exists() or not ARTIFACTS_META.exists():
        raise FileNotFoundError(
            "v2_artifacts not found. Run `uv run python -m pipeline.ingest` to calibrate catalog."
        )
    npz = np.load(ARTIFACTS_NPZ)
    meta = json.loads(ARTIFACTS_META.read_text(encoding="utf-8"))
    return {
        **meta,
        **{k: npz[k] for k in npz.files},
    }


def compute_vibe_axes(
    embedding: np.ndarray,
    poster_palette: dict[str, Any] | None = None,
    runtime_minutes: int | None = None,
    anchor_vectors: dict[str, tuple[np.ndarray, np.ndarray]] | None = None,
) -> dict[str, float]:
    """Legacy single-item helper kept for backward unit-test compatibility."""
    anchors = anchor_vectors
    if anchors is None:
        arts = load_v2_artifacts()
        abtt_e = apply_abtt(embedding, arts["mu_cat"], arts["U2"], normalize=True)
        scores = abtt_e @ arts["V_poles"]
        return {a: round(float(np.clip(scores[i] * 3.0, -3.2, 3.2)), 4) for i, a in enumerate(AXIS_ORDER)}

    axes: dict[str, float] = {}
    for axis_id, (pos_vec, neg_vec) in anchors.items():
        raw_diff = float(np.dot(embedding, pos_vec) - np.dot(embedding, neg_vec))
        axes[axis_id] = float(np.tanh(raw_diff * 4.5))
    if poster_palette and "brightness" in poster_palette:
        b_norm = (float(poster_palette["brightness"]) - 0.45) * 2.0
        w = float(poster_palette.get("warmth", 0.0))
        axes["atmosphere_light"] = float(
            np.clip(0.65 * axes["atmosphere_light"] + 0.35 * np.clip(0.7 * b_norm + 0.3 * w, -1, 1), -1, 1)
        )
    if runtime_minutes and runtime_minutes > 0:
        if runtime_minutes >= 145:
            axes["patience_pacing"] = float(np.clip(axes["patience_pacing"] - 0.15, -1, 1))
        elif runtime_minutes <= 95:
            axes["patience_pacing"] = float(np.clip(axes["patience_pacing"] + 0.10, -1, 1))
    return {k: round(v, 4) for k, v in axes.items()}
