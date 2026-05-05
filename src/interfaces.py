"""
interfaces.py
=============

Çoklu Ajan kaplumbağa yüz tanıma sisteminin tüm soyut arayüzlerini
(abstract interfaces) tek bir merkezi modülde toplar.

Tasarım Gerekçesi (SOLID):
    - Bağımlılığın Tersine Çevrilmesi (DIP): Yüksek seviyeli ajanlar
      (FeatureAgent, MatcherAgent) somut sınıflara değil, bu modüldeki
      soyutlamalara bağımlıdır.
    - Açık/Kapalı (OCP): Yeni özellik çıkarıcılar (ORB, AKAZE) veya
      eşleştiriciler (BFMatcher, GMS) eklendiğinde mevcut ajan kodlarına
      dokunulmasına gerek yoktur; yalnızca bu arayüzler uygulanır.
    - Arayüz Ayrımı (ISP): Her arayüz minimal ve odaklıdır.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Optional, Sequence, Tuple

import cv2
import numpy as np


# --------------------------------------------------------------------------- #
# Özellik (Feature) Çıkarıcı Arayüzü
# --------------------------------------------------------------------------- #
class IFeatureExtractor(ABC):
    """Yerel özellik (local feature) çıkarıcı için soyut arayüz.

    Uygulayan sınıflar tek bir gri tonlamalı görüntüden
    (anahtar nokta, betimleyici) çiftini üretmelidir. ``descriptors``
    değerinin ``None`` döndürülmesi "özellik bulunamadı" anlamına gelir
    ve çağıran taraf bu durumu ele almakla yükümlüdür.
    """

    @abstractmethod
    def extract(
        self, image: np.ndarray
    ) -> Tuple[Sequence[cv2.KeyPoint], Optional[np.ndarray]]:
        """Verilen görüntüden anahtar nokta ve betimleyicileri hesaplar.

        Args:
            image: Gri tonlamalı görüntü (H x W, uint8).

        Returns:
            ``(keypoints, descriptors)`` çifti. Hiç özellik bulunamazsa
            ``descriptors`` değeri ``None`` olabilir.
        """

    @property
    @abstractmethod
    def name(self) -> str:
        """Çıkarıcının okunabilir adı (ör. ``"SIFT"``)."""


# --------------------------------------------------------------------------- #
# Eşleştirici (Matcher) Arayüzü
# --------------------------------------------------------------------------- #
class IMatcher(ABC):
    """Betimleyici (descriptor) eşleştirici için soyut arayüz.

    Uygulayan sınıflar, sorgu (query) ve eğitim (train) betimleyici
    matrisleri arasında, Lowe oran testinden geçen *iyi* eşleşme
    sayısını döndürmelidir.
    """

    @abstractmethod
    def match(
        self,
        query_descriptors: Optional[np.ndarray],
        train_descriptors: Optional[np.ndarray],
    ) -> int:
        """Lowe oran testinden geçen iyi eşleşme sayısını döndürür."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Eşleştiricinin okunabilir adı (ör. ``"FLANN"``)."""
