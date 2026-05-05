"""
matcher_agent.py
================

Kaplumbağa yüz tanıma çoklu ajan sisteminin Eşleştirici Ajanı (MatcherAgent).

Sorumluluk (SRP - Tek Sorumluluk Prensibi):
    1. Kayıtlı ("bilinen") :class:`FeatureSample` nesnelerini bellekteki
       veri tabanında tutmak.
    2. Bir sorgu :class:`FeatureSample` için, takılabilir bir
       :class:`IMatcher` kullanarak veri tabanındaki tüm örneklere karşı
       iyi eşleşmeleri saymak ve bir tahmin döndürmek.

    Özellik çıkarma, G/Ç veya ön işleme yapmaz.

Tasarım (OCP & DIP):
    Eşleştirme işlemi :class:`IMatcher` arayüzüne devredilir. Somut
    stratejiler (:class:`FLANNMatcher`, :class:`BFMatcher`) kurucu
    aracılığıyla :class:`MatcherAgent` içine enjekte edilir. Yeni
    stratejiler (ör. cross-check, GMS), ajan kodu değiştirilmeden
    eklenebilir.

Lowe Oran Testi:
    Her iki somut eşleştirici de ``knnMatch(k=2)`` sonuçları üzerine
    Lowe oran testini (varsayılan 0.75) uygular. Yalnızca testi geçen
    eşleşmeler sayılır.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional

import cv2
import numpy as np

from src.feature_agent import FeatureSample
from src.interfaces import IMatcher


logger = logging.getLogger(__name__)


# --------------------------------------------------------------------------- #
# Güven düzeyi (Confidence) etiketleri
# --------------------------------------------------------------------------- #
class ConfidenceStatus:
    """:meth:`MatcherAgent.predict` tarafından döndürülen sembolik etiketler."""

    HIGH: str = "HIGH"
    LOW: str = "LOW"
    UNKNOWN: str = "UNKNOWN"  # Betimleyici yok / veri tabanı boş


# --------------------------------------------------------------------------- #
# Somut eşleştiriciler tarafından paylaşılan yardımcılar
# --------------------------------------------------------------------------- #
def _apply_lowe_ratio_test(
    knn_matches: Iterable, ratio: float
) -> int:
    """En iyi / ikinci en iyi mesafe oranı ``ratio`` altında kalan knn
    çiftlerinin sayısını döndürür.

    Args:
        knn_matches: ``knnMatch(k=2)`` ile elde edilen eşleşme çiftleri.
        ratio:       Lowe oran eşiği (tipik olarak 0.7..0.8).

    Returns:
        Testten geçen çiftlerin sayısı.
    """
    good: int = 0
    for pair in knn_matches:
        # OpenCV, yalnızca tek bir komşu bulunduğunda tek bir eşleşme
        # döndürebilir; bu durumda oran testi anlamsız olur.
        if len(pair) < 2:
            continue
        m, n = pair[0], pair[1]
        if m.distance < ratio * n.distance:
            good += 1
    return good


def _descriptors_valid(
    query: Optional[np.ndarray], train: Optional[np.ndarray]
) -> bool:
    """Her iki betimleyici matrisi de boş olmayan 2B dizilerse True döner."""
    if query is None or train is None:
        return False
    if query.ndim != 2 or train.ndim != 2:
        return False
    # knn(k=2) için en az 2 eğitim betimleyicisi gereklidir.
    if query.shape[0] < 1 or train.shape[0] < 2:
        return False
    return True


# --------------------------------------------------------------------------- #
# Somut eşleştiriciler
# --------------------------------------------------------------------------- #
class FLANNMatcher(IMatcher):
    """Lowe oran testi uygulayan, SIFT için uygun FLANN tabanlı eşleştirici."""

    def __init__(
        self,
        ratio: float = 0.75,
        trees: int = 5,
        checks: int = 50,
    ) -> None:
        if not 0.0 < ratio < 1.0:
            raise ValueError(f"ratio (0, 1) aralığında olmalı; alınan: {ratio}")
        self._ratio: float = ratio
        index_params = dict(algorithm=1, trees=trees)  # FLANN_INDEX_KDTREE = 1
        search_params = dict(checks=checks)
        self._matcher = cv2.FlannBasedMatcher(index_params, search_params)

    @property
    def name(self) -> str:
        return "FLANN"

    def match(
        self,
        query_descriptors: Optional[np.ndarray],
        train_descriptors: Optional[np.ndarray],
    ) -> int:
        if not _descriptors_valid(query_descriptors, train_descriptors):
            return 0
        # FLANN float32 türünde betimleyici bekler.
        q = query_descriptors.astype(np.float32, copy=False)
        t = train_descriptors.astype(np.float32, copy=False)
        try:
            knn = self._matcher.knnMatch(q, t, k=2)
        except cv2.error as exc:
            logger.warning("FLANN knnMatch başarısız: %s", exc)
            return 0
        return _apply_lowe_ratio_test(knn, self._ratio)


class BFMatcher(IMatcher):
    """Lowe oran testi ile kaba kuvvet (brute-force) eşleştirici.

    Varsayılan norm ``cv2.NORM_L2`` olup SIFT/SURF için doğrudur. ORB veya
    BRIEF gibi ikili (binary) betimleyiciler için ``cv2.NORM_HAMMING``
    kullanılmalıdır.
    """

    def __init__(
        self,
        ratio: float = 0.75,
        norm_type: int = cv2.NORM_L2,
    ) -> None:
        if not 0.0 < ratio < 1.0:
            raise ValueError(f"ratio (0, 1) aralığında olmalı; alınan: {ratio}")
        self._ratio: float = ratio
        # knnMatch için crossCheck mutlaka False olmalıdır.
        self._matcher = cv2.BFMatcher(normType=norm_type, crossCheck=False)

    @property
    def name(self) -> str:
        return "BFMatcher"

    def match(
        self,
        query_descriptors: Optional[np.ndarray],
        train_descriptors: Optional[np.ndarray],
    ) -> int:
        if not _descriptors_valid(query_descriptors, train_descriptors):
            return 0
        try:
            knn = self._matcher.knnMatch(query_descriptors, train_descriptors, k=2)
        except cv2.error as exc:
            logger.warning("BFMatcher knnMatch başarısız: %s", exc)
            return 0
        return _apply_lowe_ratio_test(knn, self._ratio)


# --------------------------------------------------------------------------- #
# Tahmin sonucu
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class PredictionResult:
    """:meth:`MatcherAgent.predict` tarafından döndürülen yapılanmış tahmin.

    Spesifikasyon gereği :meth:`as_dict` ile sözlük olarak da kullanılabilir.
    """

    predicted_turtle_id: Optional[str]
    best_match_count: int
    confidence_status: str
    per_turtle_best: Dict[str, int]

    def as_dict(self) -> Dict[str, object]:
        return {
            "predicted_turtle_id": self.predicted_turtle_id,
            "best_match_count": self.best_match_count,
            "confidence_status": self.confidence_status,
            "per_turtle_best": dict(self.per_turtle_best),
        }


# --------------------------------------------------------------------------- #
# MatcherAgent
# --------------------------------------------------------------------------- #
class MatcherAgent:
    """Özellik örneklerini kaydeder ve sorgu için kaplumbağa kimliği tahmini yapar."""

    DEFAULT_CONFIDENCE_THRESHOLD: int = 10

    def __init__(
        self,
        matcher: IMatcher,
        confidence_threshold: int = DEFAULT_CONFIDENCE_THRESHOLD,
    ) -> None:
        """Ajanı başlatır.

        Args:
            matcher:              :class:`IMatcher` arayüzünü uygulayan nesne.
            confidence_threshold: Bir tahmini ``HIGH`` güven düzeyinde
                                  etiketlemek için gereken minimum iyi
                                  eşleşme sayısı.

        Raises:
            TypeError:  ``matcher`` :class:`IMatcher` arayüzünü uygulamıyorsa.
            ValueError: ``confidence_threshold`` negatif ise.
        """
        if not isinstance(matcher, IMatcher):
            raise TypeError(
                "matcher IMatcher arayüzünü uygulamalıdır; "
                f"alınan tür: {type(matcher).__name__}"
            )
        if confidence_threshold < 0:
            raise ValueError(
                f"confidence_threshold >= 0 olmalı; alınan: {confidence_threshold}"
            )

        self._matcher: IMatcher = matcher
        self._threshold: int = confidence_threshold
        self._database: List[FeatureSample] = []

    # ------------------------------------------------------------------ #
    # Genel API
    # ------------------------------------------------------------------ #
    @property
    def matcher_name(self) -> str:
        return self._matcher.name

    @property
    def database_size(self) -> int:
        return len(self._database)

    def enroll(self, samples: Iterable[FeatureSample]) -> int:
        """Özellik örneklerini bellekteki veri tabanına ekler.

        ``None`` veya boş betimleyiciye sahip örnekler bir uyarı ile atlanır.

        Args:
            samples: :class:`FeatureSample` koleksiyonu.

        Returns:
            Veri tabanına gerçekten eklenen örnek sayısı.
        """
        added: int = 0
        for s in samples:
            if s.descriptors is None or s.descriptors.size == 0:
                logger.warning(
                    "Boş betimleyici, kayıt atlanıyor (turtle=%s image_id=%s).",
                    s.turtle_id,
                    s.image_id,
                )
                continue
            self._database.append(s)
            added += 1
        logger.info(
            "MatcherAgent[%s]: %d örnek kaydedildi (veri tabanı boyutu: %d).",
            self._matcher.name,
            added,
            len(self._database),
        )
        return added

    def clear_database(self) -> None:
        """Tüm kayıtlı örnekleri siler."""
        self._database.clear()

    def predict(self, query_sample: FeatureSample) -> Dict[str, object]:
        """Tek bir sorgu için kaplumbağa kimliğini tahmin eder.

        Tahmin, sorguya karşı en yüksek sayıda iyi eşleşme üreten kayıtlı
        örneğin ait olduğu kaplumbağa kimliğidir.

        Args:
            query_sample: Tanımlanacak :class:`FeatureSample`.

        Returns:
            Anahtarlar:
                - ``predicted_turtle_id`` (Optional[str])
                - ``best_match_count`` (int)
                - ``confidence_status`` (str: HIGH / LOW / UNKNOWN)
                - ``per_turtle_best`` (Dict[str, int]) — her kaplumbağa için
                  en iyi eşleşme sayısı
        """
        if not self._database:
            logger.warning("predict() boş veri tabanı üzerinde çağrıldı.")
            return PredictionResult(
                predicted_turtle_id=None,
                best_match_count=0,
                confidence_status=ConfidenceStatus.UNKNOWN,
                per_turtle_best={},
            ).as_dict()

        if (
            query_sample.descriptors is None
            or query_sample.descriptors.size == 0
        ):
            logger.warning(
                "Sorgunun betimleyicisi yok (turtle=%s image_id=%s).",
                query_sample.turtle_id,
                query_sample.image_id,
            )
            return PredictionResult(
                predicted_turtle_id=None,
                best_match_count=0,
                confidence_status=ConfidenceStatus.UNKNOWN,
                per_turtle_best={},
            ).as_dict()

        per_turtle_best: Dict[str, int] = {}
        best_count: int = 0
        best_turtle: Optional[str] = None

        for enrolled in self._database:
            count = self._matcher.match(
                query_sample.descriptors, enrolled.descriptors
            )
            prev = per_turtle_best.get(enrolled.turtle_id, 0)
            if count > prev:
                per_turtle_best[enrolled.turtle_id] = count
            if count > best_count:
                best_count = count
                best_turtle = enrolled.turtle_id

        confidence = (
            ConfidenceStatus.HIGH
            if best_count >= self._threshold
            else ConfidenceStatus.LOW
        )

        return PredictionResult(
            predicted_turtle_id=best_turtle,
            best_match_count=best_count,
            confidence_status=confidence,
            per_turtle_best=per_turtle_best,
        ).as_dict()


# --------------------------------------------------------------------------- #
# CLI duman testi
# --------------------------------------------------------------------------- #
if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )

    from src.data_agent import DataAgent
    from src.feature_agent import FeatureAgent, SIFTExtractor

    # ---------- 1. Veri ---------- #
    data_agent = DataAgent(dataset_root="data")
    data_agent.load()
    grouped_samples = data_agent.get_samples_by_turtle()

    # ---------- 2. Özellikler ---------- #
    feature_agent = FeatureAgent(extractor=SIFTExtractor())
    grouped_features: Dict[str, List[FeatureSample]] = {}
    for tid, samples in grouped_samples.items():
        grouped_features[tid] = feature_agent.process_samples(samples)

    # ---------- 3. Eğitim/test ayırımı: ilk 4 kayıt, 5.'si sorgu ---------- #
    train_set: List[FeatureSample] = []
    test_set: List[FeatureSample] = []
    for tid, fsamples in grouped_features.items():
        if len(fsamples) < 5:
            print(f"[atlandı] {tid} kaplumbağasının yalnızca {len(fsamples)} örneği var")
            continue
        train_set.extend(fsamples[:4])
        test_set.append(fsamples[4])

    # ---------- 4. MatcherAgent ---------- #
    matcher_agent = MatcherAgent(matcher=FLANNMatcher(ratio=0.75),
                                 confidence_threshold=10)
    matcher_agent.enroll(train_set)

    # ---------- 5. Tahmin ---------- #
    print("\n" + "=" * 78)
    print(f"Matcher: {matcher_agent.matcher_name} | "
          f"DB size: {matcher_agent.database_size}")
    print("=" * 78)

    correct: int = 0
    for query in test_set:
        result = matcher_agent.predict(query)
        ok = result["predicted_turtle_id"] == query.turtle_id
        correct += int(ok)
        print(
            f"true={query.turtle_id} | "
            f"pred={result['predicted_turtle_id']} | "
            f"matches={result['best_match_count']:>4} | "
            f"conf={result['confidence_status']:<7} | "
            f"per_turtle={result['per_turtle_best']} | "
            f"{'OK' if ok else 'WRONG'}"
        )
    if test_set:
        print("-" * 78)
        print(f"Accuracy: {correct}/{len(test_set)} = "
              f"{100.0 * correct / len(test_set):.1f}%")
