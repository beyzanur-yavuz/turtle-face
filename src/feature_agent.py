"""
feature_agent.py
================

Kaplumbağa yüz tanıma çoklu ajan sisteminin Özellik Ajanı (FeatureAgent).

Sorumluluk (SRP - Tek Sorumluluk Prensibi):
    :class:`DataAgent` tarafından üretilen önişlenmiş gri tonlamalı kafa
    kırpıntılarından yerel özellikleri (anahtar nokta + betimleyici)
    çıkarmak. Eşleştirme, sınıflandırma veya günlükleme dışında G/Ç
    işlemleri yapmaz.

Tasarım (OCP & DIP):
    Ajan, somut bir OpenCV sınıfına değil, ``src.interfaces`` modülünde
    tanımlı soyut :class:`IFeatureExtractor` arayüzüne bağımlıdır. Burada
    somut bir :class:`SIFTExtractor` sağlanır; ileride bir ORBExtractor
    (veya başka bir uygulama) :class:`FeatureAgent` sınıfı değiştirilmeden
    eklenebilir.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Iterable, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from src.data_agent import ProcessedSample
from src.interfaces import IFeatureExtractor


logger = logging.getLogger(__name__)


# --------------------------------------------------------------------------- #
# Veri kapsayıcıları
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class FeatureSample:
    """Tek bir kafa kırpıntısından çıkarılmış yerel özellikler.

    Öznitelikler:
        turtle_id:    Kaplumbağanın kimlik etiketi (ör. "t001").
        image_id:     Orijinal COCO görüntü kimliği.
        keypoints:    Kırpıntıda tespit edilen :class:`cv2.KeyPoint` çoklusu.
        descriptors:  (N x D) boyutlu float/uint8 betimleyici matrisi. Asla
                      ``None`` değildir; betimleyicisi olmayan örnekler
                      üst akışta filtrelenir.
    """

    turtle_id: str
    image_id: int
    keypoints: Tuple[cv2.KeyPoint, ...]
    descriptors: np.ndarray


# --------------------------------------------------------------------------- #
# Somut özellik çıkarıcılar
# --------------------------------------------------------------------------- #
class SIFTExtractor(IFeatureExtractor):
    """``cv2.SIFT_create`` kullanan SIFT tabanlı özellik çıkarıcı."""

    def __init__(
        self,
        n_features: int = 0,
        n_octave_layers: int = 3,
        contrast_threshold: float = 0.04,
        edge_threshold: float = 10.0,
        sigma: float = 1.6,
    ) -> None:
        """Altta yatan SIFT dedektörünü yapılandırır.

        Parametreler :func:`cv2.SIFT_create` ile birebir aynıdır; varsayılan
        değerler OpenCV varsayılanlarıyla eşleşir. ``n_features=0`` tüm
        özelliklerin korunması anlamına gelir.
        """
        self._sift = cv2.SIFT_create(
            nfeatures=n_features,
            nOctaveLayers=n_octave_layers,
            contrastThreshold=contrast_threshold,
            edgeThreshold=edge_threshold,
            sigma=sigma,
        )

    @property
    def name(self) -> str:
        return "SIFT"

    def extract(
        self, image: np.ndarray
    ) -> Tuple[Sequence[cv2.KeyPoint], Optional[np.ndarray]]:
        if image is None or image.size == 0:
            return [], None
        if image.ndim != 2:
            raise ValueError(
                "SIFTExtractor 2 boyutlu (gri tonlamalı) görüntü bekler; "
                f"alınan şekil: {image.shape}"
            )
        keypoints, descriptors = self._sift.detectAndCompute(image, None)
        return keypoints, descriptors


# --------------------------------------------------------------------------- #
# FeatureAgent
# --------------------------------------------------------------------------- #
class FeatureAgent:
    """:class:`ProcessedSample` listesinden özellikleri çıkaran ajan.

    Somut çıkarıcı kurucu (constructor) aracılığıyla enjekte edilerek
    Bağımlılığın Tersine Çevrilmesi (DIP) prensibi sağlanır.
    """

    def __init__(self, extractor: IFeatureExtractor) -> None:
        """Ajanı başlatır.

        Args:
            extractor: :class:`IFeatureExtractor` arayüzünü uygulayan herhangi
                       bir nesne.

        Raises:
            TypeError: ``extractor`` :class:`IFeatureExtractor` arayüzünü
                       uygulamıyorsa.
        """
        if not isinstance(extractor, IFeatureExtractor):
            raise TypeError(
                "extractor IFeatureExtractor arayüzünü uygulamalıdır; "
                f"alınan tür: {type(extractor).__name__}"
            )
        self._extractor: IFeatureExtractor = extractor

    @property
    def extractor_name(self) -> str:
        """Sarmalanmış çıkarıcının adı (günlükleme/raporlama için)."""
        return self._extractor.name

    def process_samples(
        self, samples: Iterable[ProcessedSample]
    ) -> List[FeatureSample]:
        """Her önişlenmiş örnek için özellikleri çıkarır.

        Çıkarıcının betimleyici döndüremediği örnekler bir uyarı ile
        atlanır; tek bir bozuk görüntü hattın çökmesine yol açmaz.

        Args:
            samples: DataAgent'tan gelen :class:`ProcessedSample` koleksiyonu.

        Returns:
            Başarıyla işlenen her giriş için bir :class:`FeatureSample`
            içeren liste.
        """
        results: List[FeatureSample] = []
        skipped: int = 0

        for sample in samples:
            feature_sample = self._process_one(sample)
            if feature_sample is None:
                skipped += 1
                continue
            results.append(feature_sample)

        logger.info(
            "FeatureAgent[%s]: %d örnekten özellik çıkarıldı (%d atlandı).",
            self._extractor.name,
            len(results),
            skipped,
        )
        return results

    # ------------------------------------------------------------------ #
    # Dahili yardımcılar
    # ------------------------------------------------------------------ #
    def _process_one(self, sample: ProcessedSample) -> Optional[FeatureSample]:
        """Tek bir örnek üzerinde çıkarıcıyı tam hata yakalama ile çalıştırır."""
        try:
            keypoints, descriptors = self._extractor.extract(sample.image)
        except cv2.error as exc:
            logger.warning(
                "%s çıkarılırken OpenCV hatası (turtle=%s image_id=%d): %s",
                self._extractor.name,
                sample.turtle_id,
                sample.image_id,
                exc,
            )
            return None
        except Exception as exc:  # noqa: BLE001 - son güvenlik ağı
            logger.warning(
                "%s çıkarılırken beklenmeyen hata (turtle=%s image_id=%d): %s",
                self._extractor.name,
                sample.turtle_id,
                sample.image_id,
                exc,
            )
            return None

        if descriptors is None or len(keypoints) == 0:
            logger.warning(
                "Betimleyici bulunamadı (turtle=%s image_id=%s file=%s) - atlanıyor.",
                sample.turtle_id,
                sample.image_id,
                sample.file_name,
            )
            return None

        return FeatureSample(
            turtle_id=sample.turtle_id,
            image_id=sample.image_id,
            keypoints=tuple(keypoints),
            descriptors=descriptors,
        )


# --------------------------------------------------------------------------- #
# CLI duman testi
# --------------------------------------------------------------------------- #
if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )

    from src.data_agent import DataAgent

    data_agent = DataAgent(dataset_root="data")
    data_agent.load()
    all_samples = data_agent.get_samples()

    # Hızlı bir duman testi için yalnızca birkaç örnek kullanılır.
    sample_subset = all_samples[:5]
    print(f"{len(sample_subset)} örnek üzerinde duman testi çalıştırılıyor...")

    feature_agent = FeatureAgent(extractor=SIFTExtractor())
    feature_samples = feature_agent.process_samples(sample_subset)

    print(f"\nExtractor: {feature_agent.extractor_name}")
    print(f"Successfully processed: {len(feature_samples)}/{len(sample_subset)}")
    print("-" * 60)
    for fs in feature_samples:
        print(
            f"turtle={fs.turtle_id:<6} image_id={fs.image_id:<5} "
            f"keypoints={len(fs.keypoints):<5} "
            f"descriptors.shape={fs.descriptors.shape} "
            f"dtype={fs.descriptors.dtype}"
        )
