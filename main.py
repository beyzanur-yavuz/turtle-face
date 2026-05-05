"""
main.py
=======

Kaplumbağa yüz tanıma çoklu ajan sisteminin giriş noktası (entry point).

Bu betik dört ajanı birbirine bağlayarak uçtan uca değerlendirme hattını
çalıştırır:

    DataAgent  ->  FeatureAgent (SIFT)  ->  MatcherAgent (FLANN)
                              ->  CoordinatorAgent.run_evaluation_pipeline()
"""

from __future__ import annotations

import logging
import re
import sys
from pathlib import Path
from typing import FrozenSet, Tuple

from src.coordinator import CoordinatorAgent
from src.data_agent import DataAgent
from src.feature_agent import FeatureAgent, SIFTExtractor
from src.matcher_agent import FLANNMatcher, MatcherAgent


# --------------------------------------------------------------------------- #
# Yapılandırma
# --------------------------------------------------------------------------- #
DATASET_ROOT: str = "data"
IMAGES_SUBDIR: str = "images"
MAX_TURTLES: int = 15
# Sessizce hariç tutulan kaplumbağa kimlikleri (SIFT eşleştirmesini
# baskılayan dominant sınıf).
EXCLUDED_TURTLE_IDS: FrozenSet[str] = frozenset({"t007"})
TURTLE_DIR_PATTERN = re.compile(r"^t\d+$", re.IGNORECASE)
TARGET_SIZE = (256, 256)

LOWE_RATIO: float = 0.75
CONFIDENCE_THRESHOLD: int = 10
TRAIN_RATIO: float = 0.6


def _configure_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )


def _discover_turtle_ids() -> Tuple[str, ...]:
    """``DATASET_ROOT/IMAGES_SUBDIR`` dizinini tarar ve en fazla
    ``MAX_TURTLES`` adet kaplumbağa kimliği döndürür.

    Geçerli kaplumbağa dizinleri, büyük/küçük harf duyarlılığı olmadan
    ``t<rakamlar>`` desenine uyan alt klasörlerdir. Sonuçlar deterministik
    olması için alfabetik sıralanır ve ``[:MAX_TURTLES]`` ile kesin olarak
    dilimlenir.

    Raises:
        FileNotFoundError: ``images`` dizini yoksa.
        RuntimeError:      Hiç geçerli kaplumbağa klasörü bulunamadıysa.
        ValueError:        ``MAX_TURTLES`` pozitif tamsayı değilse.
    """
    if not isinstance(MAX_TURTLES, int) or MAX_TURTLES <= 0:
        raise ValueError(f"MAX_TURTLES pozitif int olmalı; alınan: {MAX_TURTLES!r}")

    images_dir = Path(DATASET_ROOT) / IMAGES_SUBDIR
    if not images_dir.is_dir():
        raise FileNotFoundError(f"Images dizini bulunamadı: {images_dir}")

    excluded_lower = {x.lower() for x in EXCLUDED_TURTLE_IDS}
    candidates = sorted(
        p.name for p in images_dir.iterdir()
        if p.is_dir()
        and TURTLE_DIR_PATTERN.match(p.name)
        and p.name.lower() not in excluded_lower
    )
    if not candidates:
        raise RuntimeError(
            f"{images_dir} içinde 't<rakamlar>' desenine uyan klasör yok"
        )

    # MAX_TURTLES modül sabiti ile KESİN dilimleme.
    selected: Tuple[str, ...] = tuple(candidates[:MAX_TURTLES])

    if len(candidates) < MAX_TURTLES:
        logging.warning(
            "İstenen MAX_TURTLES=%d ancak yalnızca %d kaplumbağa klasörü "
            "mevcut; tümü kullanılıyor.",
            MAX_TURTLES,
            len(candidates),
        )

    logging.info(
        "%d kaplumbağa klasörü bulundu (hariç tutulanlar=%s); "
        "MAX_TURTLES=%d -> kullanılan %d: %s",
        len(candidates),
        sorted(EXCLUDED_TURTLE_IDS),
        MAX_TURTLES,
        len(selected),
        list(selected),
    )
    return selected


def main() -> int:
    _configure_logging()

    try:
        # 0. Veri kümesinden dinamik olarak kaplumbağa kimliklerini keşfet.
        allowed_turtle_ids = _discover_turtle_ids()

        # 1. Veri ajanı
        data_agent = DataAgent(
            dataset_root=DATASET_ROOT,
            allowed_turtle_ids=allowed_turtle_ids,
            target_size=TARGET_SIZE,
        )

        # 2. Özellik ajanı (SIFT enjekte edilir)
        feature_agent = FeatureAgent(extractor=SIFTExtractor())

        # 3. Eşleştirici ajan (FLANN + Lowe oranı enjekte edilir)
        matcher_agent = MatcherAgent(
            matcher=FLANNMatcher(ratio=LOWE_RATIO),
            confidence_threshold=CONFIDENCE_THRESHOLD,
        )

        # 4. Koordinatör (hattı orkestre eder)
        coordinator = CoordinatorAgent(
            data_agent=data_agent,
            feature_agent=feature_agent,
            matcher_agent=matcher_agent,
        )

        coordinator.run_evaluation_pipeline(train_ratio=TRAIN_RATIO)
        return 0

    except FileNotFoundError as exc:
        logging.error("Veri kümesi yapılandırma hatası: %s", exc)
        return 2
    except Exception as exc:  # noqa: BLE001 - en üst seviye güvenlik ağı
        logging.exception("Hat beklenmeyen bir hata ile başarısız oldu: %s", exc)
        return 1


if __name__ == "__main__":
    sys.exit(main())
