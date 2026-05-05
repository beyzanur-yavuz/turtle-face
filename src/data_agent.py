"""
data_agent.py
=============

Kaplumbağa yüz tanıma çoklu ajan sisteminin Veri Ajanı (DataAgent).

Sorumluluk (SRP - Tek Sorumluluk Prensibi):
    Bu modül yalnızca şu işlerden sorumludur:
        1. COCO biçimindeki annotations JSON dosyasını yüklemek.
        2. Annotation'ları kategoriye ("head") ve istenen kaplumbağa
           kimlikleri alt kümesine göre (ör. t001..t005) filtrelemek.
        3. İlgili görüntüleri diskten yüklemek.
        4. Sınırlayıcı kutu (bounding box) ile kafa bölgesini kırpmak.
        5. Kırpıntıyı gri tonlamaya çevirip standart bir boyuta yeniden
           boyutlandırmak.
        6. İşlenmiş örnekleri alt akan ajanlara (ör. FeatureAgent) sunmak.

    Özellik çıkarma, eşleştirme veya sınıflandırma YAPMAZ.
"""

from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Tuple

import cv2
import numpy as np


logger = logging.getLogger(__name__)


# --------------------------------------------------------------------------- #
# Veri kapsayıcıları
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class ProcessedSample:
    """Alt akan ajanlar için hazır, önişlenmiş tek bir kafa kırpıntısı.

    Öznitelikler:
        turtle_id:   Kaplumbağanın kimlik etiketi (ör. "t001").
        image_id:    Orijinal COCO görüntü kimliği.
        file_name:   Kaynak görüntünün JSON'daki göreli yolu.
        image:       Önişlenmiş gri tonlamalı kafa kırpıntısı (H x W, uint8).
        bbox:        Kaynak piksellerde orijinal sınırlayıcı kutu (x, y, w, h).
    """

    turtle_id: str
    image_id: int
    file_name: str
    image: np.ndarray
    bbox: Tuple[int, int, int, int]


# --------------------------------------------------------------------------- #
# DataAgent
# --------------------------------------------------------------------------- #
class DataAgent:
    """Bir COCO veri kümesinden annotation'lı kaplumbağa kafa kırpıntılarını
    yükler ve önişler.

    Ajan, veri kümesi kökü ve annotation dosyası yolu ile başlatılır.
    Önce :meth:`load` bir kez çağrılır (ayrıştırma + ön işleme); ardından
    sonuçlara :meth:`get_samples` veya :meth:`get_samples_by_turtle`
    üzerinden erişilir.

    Örnek:
        >>> agent = DataAgent(dataset_root="data",
        ...                   annotations_path="data/annotations.json",
        ...                   allowed_turtle_ids={"t001", "t002", "t003",
        ...                                       "t004", "t005"})
        >>> agent.load()
        >>> samples = agent.get_samples()
    """

    HEAD_CATEGORY_NAME: str = "head"
    DEFAULT_TARGET_SIZE: Tuple[int, int] = (256, 256)
    DEFAULT_ALLOWED_IDS: Tuple[str, ...] = ("t001", "t002", "t003", "t004", "t005")

    def __init__(
        self,
        dataset_root: str = "data",
        annotations_path: Optional[str] = None,
        allowed_turtle_ids: Optional[Iterable[str]] = None,
        target_size: Tuple[int, int] = DEFAULT_TARGET_SIZE,
    ) -> None:
        """DataAgent'ı başlatır.

        Args:
            dataset_root:       ``images/`` klasörünü içeren veri kümesi
                                kökünün yolu.
            annotations_path:   COCO ``annotations.json`` yolu. ``None`` ise
                                varsayılan ``<dataset_root>/annotations.json``
                                kullanılır.
            allowed_turtle_ids: Korunacak kaplumbağa kimliklerinin koleksiyonu.
                                ``None`` ise varsayılan t001..t005'tir.
            target_size:        Her kırpıntının yeniden boyutlandırılacağı
                                (genişlik, yükseklik) çifti.

        Raises:
            FileNotFoundError:  ``dataset_root`` veya ``annotations_path``
                                mevcut değilse.
            ValueError:         ``target_size`` pozitif 2 elemanlı bir tuple
                                değilse.
        """
        if not os.path.isdir(dataset_root):
            raise FileNotFoundError(f"Veri kümesi kökü bulunamadı: {dataset_root}")

        self._dataset_root: str = dataset_root
        self._annotations_path: str = (
            annotations_path
            if annotations_path is not None
            else os.path.join(dataset_root, "annotations.json")
        )
        if not os.path.isfile(self._annotations_path):
            raise FileNotFoundError(
                f"Annotation dosyası bulunamadı: {self._annotations_path}"
            )

        if (
            not isinstance(target_size, tuple)
            or len(target_size) != 2
            or target_size[0] <= 0
            or target_size[1] <= 0
        ):
            raise ValueError(
                "target_size pozitif int değerlerden oluşan (w, h) tuple olmalı; "
                f"alınan: {target_size!r}"
            )
        self._target_size: Tuple[int, int] = target_size

        ids = (
            set(allowed_turtle_ids)
            if allowed_turtle_ids is not None
            else set(self.DEFAULT_ALLOWED_IDS)
        )
        self._allowed_turtle_ids: frozenset = frozenset(ids)

        self._samples: List[ProcessedSample] = []
        self._loaded: bool = False

    # ------------------------------------------------------------------ #
    # Genel API
    # ------------------------------------------------------------------ #
    def load(self) -> List[ProcessedSample]:
        """Annotation'ları ayrıştırır ve önişlenmiş örnek listesini oluşturur.

        Returns:
            Başarıyla yüklenen ve önişlenen :class:`ProcessedSample`
            nesnelerinin listesi.
        """
        logger.info("Annotation'lar yükleniyor: %s", self._annotations_path)
        coco = self._read_json(self._annotations_path)

        head_cat_id = self._find_head_category_id(coco.get("categories", []))
        logger.info("'%s' kategori kimliği çözüldü: %d",
                    self.HEAD_CATEGORY_NAME, head_cat_id)

        id_to_image = self._index_allowed_images(coco.get("images", []))
        logger.info(
            "İzin verilen kaplumbağa kimliklerine ait %d görüntü tutuldu: %s",
            len(id_to_image),
            sorted(self._allowed_turtle_ids),
        )

        head_annotations = self._filter_head_annotations(
            coco.get("annotations", []), head_cat_id, id_to_image
        )
        logger.info("İzin verilen kaplumbağalar için %d kafa annotation'ı bulundu",
                    len(head_annotations))

        self._samples = self._build_samples(head_annotations, id_to_image)
        self._loaded = True
        logger.info("%d örnek başarıyla önişlendi", len(self._samples))
        return self._samples

    def get_samples(self) -> List[ProcessedSample]:
        """İşlenmiş tüm örnekleri döndürür.

        Raises:
            RuntimeError: :meth:`load` henüz çağrılmadıysa.
        """
        self._ensure_loaded()
        return list(self._samples)

    def get_samples_by_turtle(self) -> Dict[str, List[ProcessedSample]]:
        """İşlenmiş örnekleri kaplumbağa kimliğine göre gruplandırıp döndürür.

        Raises:
            RuntimeError: :meth:`load` henüz çağrılmadıysa.
        """
        self._ensure_loaded()
        grouped: Dict[str, List[ProcessedSample]] = {}
        for sample in self._samples:
            grouped.setdefault(sample.turtle_id, []).append(sample)
        return grouped

    def __len__(self) -> int:
        return len(self._samples)

    # ------------------------------------------------------------------ #
    # Dahili yardımcılar
    # ------------------------------------------------------------------ #
    def _ensure_loaded(self) -> None:
        if not self._loaded:
            raise RuntimeError(
                "Örneklere erişmeden önce DataAgent.load() çağrılmalıdır."
            )

    @staticmethod
    def _read_json(path: str) -> dict:
        """Bir JSON dosyasını UTF-8 kodlamasıyla okur."""
        try:
            with open(path, "r", encoding="utf-8") as fh:
                return json.load(fh)
        except (OSError, json.JSONDecodeError) as exc:
            raise RuntimeError(f"JSON dosyası okunamadı {path}: {exc}") from exc

    def _find_head_category_id(self, categories: List[dict]) -> int:
        """'head' kategorisinin tam sayı kimliğini çözer."""
        for cat in categories:
            if str(cat.get("name", "")).lower() == self.HEAD_CATEGORY_NAME:
                return int(cat["id"])
        raise ValueError(
            f"Annotation'larda '{self.HEAD_CATEGORY_NAME}' kategorisi bulunamadı."
        )

    def _index_allowed_images(self, images: List[dict]) -> Dict[int, dict]:
        """İzin verilen kaplumbağalar için image_id -> image_record eşlemesi döndürür."""
        allowed: Dict[int, dict] = {}
        for img in images:
            identity = img.get("identity")
            if identity in self._allowed_turtle_ids:
                allowed[int(img["id"])] = img
        return allowed

    @staticmethod
    def _filter_head_annotations(
        annotations: List[dict],
        head_cat_id: int,
        id_to_image: Dict[int, dict],
    ) -> List[dict]:
        """Yalnızca izin verilen görüntüler için 'head' kategori annotation'larını tutar."""
        return [
            ann
            for ann in annotations
            if int(ann.get("category_id", -1)) == head_cat_id
            and int(ann.get("image_id", -1)) in id_to_image
        ]

    def _build_samples(
        self,
        head_annotations: List[dict],
        id_to_image: Dict[int, dict],
    ) -> List[ProcessedSample]:
        """Annotation'lı her kafa bölgesini yükler, kırpar, gri tonlar ve
        yeniden boyutlandırır."""
        samples: List[ProcessedSample] = []
        for ann in head_annotations:
            image_rec = id_to_image[int(ann["image_id"])]
            sample = self._process_single(ann, image_rec)
            if sample is not None:
                samples.append(sample)
        return samples

    def _process_single(
        self,
        annotation: dict,
        image_record: dict,
    ) -> Optional[ProcessedSample]:
        """Tek bir (annotation, image) çiftini işler. Hata durumunda None döner."""
        file_name: str = image_record["file_name"]
        turtle_id: str = image_record["identity"]
        image_id: int = int(image_record["id"])
        abs_path: str = os.path.join(self._dataset_root, file_name)

        if not os.path.isfile(abs_path):
            logger.warning("Görüntü dosyası yok, atlanıyor: %s", abs_path)
            return None

        image = cv2.imread(abs_path, cv2.IMREAD_COLOR)
        if image is None:
            logger.warning("Görüntü çözülemedi, atlanıyor: %s", abs_path)
            return None

        bbox_raw = annotation.get("bbox")
        bbox = self._sanitize_bbox(bbox_raw, image.shape[:2])
        if bbox is None:
            logger.warning(
                "Geçersiz bbox %r (görüntü: %s), atlanıyor.", bbox_raw, abs_path
            )
            return None

        try:
            processed = self._crop_and_preprocess(image, bbox)
        except cv2.error as exc:
            logger.warning("OpenCV hatası (%s): %s", abs_path, exc)
            return None

        return ProcessedSample(
            turtle_id=turtle_id,
            image_id=image_id,
            file_name=file_name,
            image=processed,
            bbox=bbox,
        )

    @staticmethod
    def _sanitize_bbox(
        bbox: Optional[List[float]],
        image_hw: Tuple[int, int],
    ) -> Optional[Tuple[int, int, int, int]]:
        """COCO bbox'ını görüntü sınırlarına kırpar ve doğrular.

        Args:
            bbox:     COCO'dan gelen [x, y, w, h] float listesi.
            image_hw: Kaynak görüntünün (yükseklik, genişlik) değeri.

        Returns:
            Görüntü sınırlarına kırpılmış tamsayı (x, y, w, h); geçersizse None.
        """
        if bbox is None or len(bbox) != 4:
            return None
        h_img, w_img = image_hw
        x, y, w, h = bbox
        x1 = max(0, int(round(float(x))))
        y1 = max(0, int(round(float(y))))
        x2 = min(w_img, int(round(float(x) + float(w))))
        y2 = min(h_img, int(round(float(y) + float(h))))
        if x2 <= x1 or y2 <= y1:
            return None
        return (x1, y1, x2 - x1, y2 - y1)

    def _crop_and_preprocess(
        self,
        image: np.ndarray,
        bbox: Tuple[int, int, int, int],
    ) -> np.ndarray:
        """bbox'a kırpar, gri tonlamaya çevirir ve ``target_size``'a yeniden
        boyutlandırır."""
        x, y, w, h = bbox
        crop = image[y : y + h, x : x + w]
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        resized = cv2.resize(gray, self._target_size, interpolation=cv2.INTER_AREA)
        return resized


# --------------------------------------------------------------------------- #
# CLI duman testi
# --------------------------------------------------------------------------- #
if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    agent = DataAgent(dataset_root="data")
    agent.load()
    grouped = agent.get_samples_by_turtle()
    print(f"İşlenen toplam örnek sayısı: {len(agent)}")
    for tid in sorted(grouped):
        print(f"  {tid}: {len(grouped[tid])} kafa kırpıntısı")
