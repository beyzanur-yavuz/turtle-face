"""
app.py
======

Kaplumbağa Yüz Tanıma çoklu ajan sistemi için Streamlit web arayüzü.

Çalıştırma:
    streamlit run app.py

Veri kümesi yüklenir, özellikler çıkarılır ve MatcherAgent veri tabanı
``st.cache_resource`` aracılığıyla sunucu başlatılırken YALNIZCA BİR KEZ
kaydedilir. Sonraki yüklemelerde yalnızca sorguya yönelik özellik
çıkarma + tahmin çalıştırılır.
"""

from __future__ import annotations

import io
import json
import logging
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, FrozenSet, Optional, Tuple

import cv2
import numpy as np
import streamlit as st
from PIL import Image

from src.data_agent import DataAgent, ProcessedSample
from src.feature_agent import FeatureAgent, FeatureSample, SIFTExtractor
from src.matcher_agent import ConfidenceStatus, FLANNMatcher, MatcherAgent


# --------------------------------------------------------------------------- #
# Yapılandırma
# --------------------------------------------------------------------------- #
DATASET_ROOT: str = "data"
IMAGES_SUBDIR: str = "images"
ANNOTATIONS_FILE: str = "annotations.json"
MAX_TURTLES: int = 15
# Sessizce hariç tutulan kaplumbağa kimlikleri (UI'da gösterilmez).
_EXCLUDED_TURTLE_IDS: FrozenSet[str] = frozenset({"t007"})
TURTLE_DIR_PATTERN = re.compile(r"^t\d+$", re.IGNORECASE)
TARGET_SIZE: Tuple[int, int] = (256, 256)
HEAD_CATEGORY_NAME: str = "head"

LOWE_RATIO: float = 0.75
CONFIDENCE_THRESHOLD: int = 10
TRAIN_RATIO: float = 1.0  # Mevcut TÜM örnekler veri tabanına kaydedilir.

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s")


# --------------------------------------------------------------------------- #
# Önbelleğe alınmış hat (sunucu yaşam döngüsünde bir kez yüklenir)
# --------------------------------------------------------------------------- #
@dataclass
class Pipeline:
    feature_agent: FeatureAgent
    matcher_agent: MatcherAgent
    database_size: int
    enrolled_turtles: Tuple[str, ...]


def _discover_turtle_ids() -> Tuple[str, ...]:
    """Images dizinini tarar ve en fazla ``MAX_TURTLES`` kaplumbağa kimliği seçer.

    - Yalnızca adı ``t<rakamlar>`` desenine uyan dizinler dikkate alınır.
    - ``_EXCLUDED_TURTLE_IDS`` listesindeki klasörler (büyük/küçük harf
      duyarsız) atlanır.
    - Kalan adlar alfabetik sıralanıp ``[:MAX_TURTLES]`` ile dilimlenir.

    Raises:
        FileNotFoundError: Images dizini yoksa.
        RuntimeError:      Filtreleme sonrası hiç geçerli klasör kalmadıysa.
    """
    images_dir = Path(DATASET_ROOT) / IMAGES_SUBDIR
    if not images_dir.is_dir():
        raise FileNotFoundError(f"Images dizini bulunamadı: {images_dir}")

    excluded_lower = {x.lower() for x in _EXCLUDED_TURTLE_IDS}
    candidates = sorted(
        p.name for p in images_dir.iterdir()
        if p.is_dir()
        and TURTLE_DIR_PATTERN.match(p.name)
        and p.name.lower() not in excluded_lower
    )
    if not candidates:
        raise RuntimeError(
            f"{images_dir} içinde geçerli kaplumbağa klasörü bulunamadı."
        )
    return tuple(candidates[:MAX_TURTLES])


@st.cache_resource(show_spinner="Veri kümesi yükleniyor, özellikler çıkarılıyor, veri tabanı kaydediliyor...")
def load_pipeline() -> Pipeline:
    """Tüm ajanları başlatır ve tüm veri tabanını kaydeder. YALNIZCA BİR KEZ çalışır."""
    allowed_turtle_ids = _discover_turtle_ids()
    logging.info(
        "Streamlit hattı %d kaplumbağa kullanıyor (hariç tutulanlar=%s): %s",
        len(allowed_turtle_ids),
        sorted(_EXCLUDED_TURTLE_IDS),
        list(allowed_turtle_ids),
    )

    data_agent = DataAgent(
        dataset_root=DATASET_ROOT,
        allowed_turtle_ids=allowed_turtle_ids,
        target_size=TARGET_SIZE,
    )
    data_agent.load()
    grouped = data_agent.get_samples_by_turtle()

    feature_agent = FeatureAgent(extractor=SIFTExtractor())
    enrollment: list[FeatureSample] = []
    for tid, samples in grouped.items():
        enrollment.extend(feature_agent.process_samples(samples))

    matcher_agent = MatcherAgent(
        matcher=FLANNMatcher(ratio=LOWE_RATIO),
        confidence_threshold=CONFIDENCE_THRESHOLD,
    )
    matcher_agent.enroll(enrollment)

    return Pipeline(
        feature_agent=feature_agent,
        matcher_agent=matcher_agent,
        database_size=matcher_agent.database_size,
        enrolled_turtles=tuple(sorted({s.turtle_id for s in enrollment})),
    )


# --------------------------------------------------------------------------- #
# Yardımcı fonksiyonlar
# --------------------------------------------------------------------------- #
def _pil_to_bgr(pil_image: Image.Image) -> np.ndarray:
    """Bir PIL görüntüsünü OpenCV BGR uint8 dizisine çevirir."""
    rgb = np.array(pil_image.convert("RGB"))
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def _preprocess_query(bgr: np.ndarray, size: Tuple[int, int]) -> np.ndarray:
    """DataAgent ön işlemeyle uyumlu şekilde gri tonlama + yeniden boyutlama."""
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    return cv2.resize(gray, size, interpolation=cv2.INTER_AREA)


def _extract_query_features(
    feature_agent: FeatureAgent, processed: np.ndarray
) -> FeatureSample | None:
    """Önişlenmiş sorgu görüntüsünü bir ProcessedSample içine sarıp SIFT çalıştırır."""
    h, w = processed.shape
    sample = ProcessedSample(
        turtle_id="<query>",
        image_id=-1,
        file_name="<uploaded>",
        image=processed,
        bbox=(0, 0, w, h),
    )
    features = feature_agent.process_samples([sample])
    return features[0] if features else None


@st.cache_resource(show_spinner="annotations.json'dan kafa sınırlayıcı kutuları dizinleniyor...")
def load_head_bbox_index() -> Dict[str, Tuple[int, int, int, int]]:
    """Kafa annotation'larının ``{basename_lower: (x, y, w, h)}`` dizinini kurar.

    Anahtar olarak her görüntü dosyasının yalnızca *basename*'i kullanılır,
    böylece kullanıcı COCO ``file_name`` alanındaki klasör yapısından
    bağımsız olarak yalnızca dosya adı (ör. ``CAluWEgwPX.JPG``) ile
    yükleyebilir.
    """
    path = os.path.join(DATASET_ROOT, ANNOTATIONS_FILE)
    with open(path, "r", encoding="utf-8") as fh:
        coco = json.load(fh)

    # 'head' kategorisinin kimliğini adından çöz.
    head_cat_id: Optional[int] = None
    for cat in coco.get("categories", []):
        if str(cat.get("name", "")).lower() == HEAD_CATEGORY_NAME:
            head_cat_id = int(cat["id"])
            break
    if head_cat_id is None:
        raise RuntimeError("Annotation'larda 'head' kategorisi bulunamadı.")

    # image_id -> basename_lower eşlemesi
    id_to_basename: Dict[int, str] = {
        int(img["id"]): os.path.basename(str(img["file_name"])).lower()
        for img in coco.get("images", [])
    }

    index: Dict[str, Tuple[int, int, int, int]] = {}
    for ann in coco.get("annotations", []):
        if int(ann.get("category_id", -1)) != head_cat_id:
            continue
        basename = id_to_basename.get(int(ann.get("image_id", -1)))
        if basename is None:
            continue
        bbox = ann.get("bbox")
        if not bbox or len(bbox) != 4:
            continue
        x, y, w, h = bbox
        index[basename] = (
            max(0, int(round(float(x)))),
            max(0, int(round(float(y)))),
            int(round(float(w))),
            int(round(float(h))),
        )
    logging.info("%d kafa sınırlayıcı kutusu dizinlendi.", len(index))
    return index


def _crop_to_bbox(
    bgr: np.ndarray, bbox: Tuple[int, int, int, int]
) -> Optional[np.ndarray]:
    """``bbox = (x, y, w, h)`` kullanarak ``bgr``'yi güvenli şekilde kırpar."""
    h_img, w_img = bgr.shape[:2]
    x, y, w, h = bbox
    x1 = max(0, x)
    y1 = max(0, y)
    x2 = min(w_img, x + w)
    y2 = min(h_img, y + h)
    if x2 <= x1 or y2 <= y1:
        return None
    return bgr[y1:y2, x1:x2]


def _confidence_badge(status: str) -> str:
    """Güven düzeyini emoji/renk ipucuna eşler."""
    return {
        ConfidenceStatus.HIGH: "🟢 HIGH",
        ConfidenceStatus.LOW: "🟡 LOW",
        ConfidenceStatus.UNKNOWN: "⚪ UNKNOWN",
    }.get(status, status)


# --------------------------------------------------------------------------- #
# Arayüz (UI)
# --------------------------------------------------------------------------- #
st.set_page_config(
    page_title="Kaplumbağa Yüz Tanıma",
    page_icon="🐢",
    layout="wide",
)

st.title("🐢 Kaplumbağa Yüz Tanıma Sistemi")
st.caption(
    "Çoklu Ajan hattı · OpenCV SIFT özellikleri · FLANN + Lowe oranı eşleştiricisi"
)

pipeline = load_pipeline()

# ----- Kenar çubuğu: hat durumu ------------------------------------------ #
with st.sidebar:
    st.header("📦 Veri Tabanı")
    st.metric("Kayıtlı görüntü", pipeline.database_size)
    st.metric("Tekil kaplumbağa", len(pipeline.enrolled_turtles))
    st.write("**Veri tabanındaki kaplumbağa kimlikleri:**")
    st.code(", ".join(pipeline.enrolled_turtles), language="text")

    st.divider()
    st.header("⚙️ Yapılandırma")
    st.write(f"**Çıkarıcı:** {pipeline.feature_agent.extractor_name}")
    st.write(f"**Eşleştirici:** {pipeline.matcher_agent.matcher_name}")
    st.write(f"**Lowe oranı:** {LOWE_RATIO}")
    st.write(f"**Güven eşiği:** ≥ {CONFIDENCE_THRESHOLD} eşleşme")
    st.write(f"**Hedef boyut:** {TARGET_SIZE[0]}×{TARGET_SIZE[1]}")

# ----- Ana bölüm: yükleme + tahmin ---------------------------------------- #
st.subheader("🔍 Bir Kaplumbağa Tanımla")
st.write(
    "Veri kümesinden bir kaplumbağa görüntüsü yükleyin. Sistem kafa "
    "sınırlayıcı kutusunu bulup görüntüyü kırpar ve kayıtlı veri tabanına "
    "karşı SIFT + FLANN eşleştirmesi yapar."
)

# Önbelleğe alınan bbox dizini.
head_bbox_index = load_head_bbox_index()

uploaded = st.file_uploader(
    "Bir görüntü yükleyin",
    type=["jpg", "jpeg", "png"],
    accept_multiple_files=False,
)

if uploaded is None:
    st.info("⬆️ Tahmin için bir görüntü yükleyin.")
    st.stop()

# --- Yüklenen dosyayı çöz --- #
try:
    pil_image = Image.open(io.BytesIO(uploaded.read()))
except Exception as exc:  # noqa: BLE001
    st.error(f"Görüntü çözülemedi: {exc}")
    st.stop()

bgr_full = _pil_to_bgr(pil_image)

# --- Dosya adı ile kafa bbox'ını bul --- #
basename_key = os.path.basename(uploaded.name).lower()
bbox = head_bbox_index.get(basename_key)
if bbox is None:
    st.warning(
        "Lütfen sistemin kafa sınırlayıcı kutusunu bulabilmesi için veri "
        "kümesinde tanınan bir görüntü yükleyin."
    )
    st.stop()

head_crop_bgr = _crop_to_bbox(bgr_full, bbox)
if head_crop_bgr is None:
    st.error("Bu görüntü için kafa sınırlayıcı kutusu geçersiz.")
    st.stop()

processed = _preprocess_query(head_crop_bgr, TARGET_SIZE)
head_crop_rgb = cv2.cvtColor(head_crop_bgr, cv2.COLOR_BGR2RGB)

# --- Üst satır: ham yükleme | dinamik kırpılmış kafa --- #
col_raw, col_crop = st.columns(2, gap="large")
with col_raw:
    st.markdown("##### 📷 Yüklenen Görüntü")
    st.image(pil_image, caption=uploaded.name, use_container_width=True)
with col_crop:
    st.markdown("##### ✂️ Kırpılmış Kafa (önişlenmiş)")
    st.image(
        head_crop_rgb,
        caption=f"bbox = (x={bbox[0]}, y={bbox[1]}, w={bbox[2]}, h={bbox[3]})",
        use_container_width=True,
    )
    st.image(
        processed,
        caption=f"Gri tonlamalı · {TARGET_SIZE[0]}×{TARGET_SIZE[1]} · SIFT'e gönderildi",
        use_container_width=True,
        clamp=True,
    )

st.divider()
st.markdown("### 🎯 Tahmin")

query_fs = _extract_query_features(pipeline.feature_agent, processed)

if query_fs is None:
    st.error(
        "Bu görüntüden SIFT özelliği çıkarılamadı. Daha keskin veya "
        "yüksek kontrastlı bir görüntü deneyin."
    )
    st.stop()

result = pipeline.matcher_agent.predict(query_fs)

predicted = result.get("predicted_turtle_id") or "Bilinmiyor"
match_count = int(result.get("best_match_count", 0))
confidence = str(result.get("confidence_status", ConfidenceStatus.UNKNOWN))
per_turtle = result.get("per_turtle_best", {}) or {}

# Başlık sonuç
if confidence == ConfidenceStatus.HIGH:
    st.success(f"✅ Tahmin Edilen Kaplumbağa: **{predicted}**")
elif confidence == ConfidenceStatus.LOW:
    st.warning(f"⚠️ En iyi tahmin: **{predicted}** (düşük güven)")
else:
    st.info("Güvenilir bir tahmin yapılamadı.")

# Metrikler
m1, m2, m3 = st.columns(3)
m1.metric("Tahmin Edilen ID", predicted)
m2.metric("İyi eşleşme sayısı", match_count)
m3.metric("Güven", _confidence_badge(confidence))

# Kaplumbağa bazında dağılım

if per_turtle:
    st.markdown("##### 📊 Kayıtlı her kaplumbağa için eşleşme sayıları")
    # Daha okunaklı sunum için eşleşme sayısına göre azalan sıralama.
    ranked = sorted(per_turtle.items(), key=lambda kv: kv[1], reverse=True)
    chart_data = {tid: count for tid, count in ranked}
    st.bar_chart(chart_data, horizontal=False)
    with st.expander("Ham sayıları göster"):
        st.json(chart_data)

# Tanılayıcı (diagnostics)
with st.expander("🔬 Sorgu özellik tanılaması"):
    st.write(f"**Tespit edilen anahtar nokta:** {len(query_fs.keypoints)}")
    st.write(
        f"**Betimleyici şekli:** {query_fs.descriptors.shape} "
        f"(dtype: `{query_fs.descriptors.dtype}`)"
    )
