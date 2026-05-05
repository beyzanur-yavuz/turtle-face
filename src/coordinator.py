"""
coordinator.py
==============

Kaplumbağa yüz tanıma çoklu ajan sisteminin Koordinatör Ajanı
(CoordinatorAgent).

Sorumluluk (SRP - Tek Sorumluluk Prensibi):
    Tüm hattı (pipeline) orkestre eder:

        DataAgent -> FeatureAgent -> MatcherAgent -> Değerlendirme raporu.

    Koordinatör kendi başına görüntü yüklemez, özellik çıkarmaz ve
    betimleyici eşleştirmesi yapmaz. Yalnızca ajanları birbirine bağlar,
    özellikleri kayıt/test kümelerine ayırır, döngüyü sürükler ve
    değerlendirme metriklerini toplar.

Tasarım:
    Enjekte edilen üç ajanın üzerine bir Cephe (Facade) deseni uygular.
    Kurucu enjeksiyonu (DIP), koordinatörün sahte (mock) ajanlarla
    kolayca test edilebilmesini sağlar.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Dict, List, Tuple

from tqdm import tqdm

from src.data_agent import DataAgent, ProcessedSample
from src.feature_agent import FeatureAgent, FeatureSample
from src.matcher_agent import MatcherAgent


logger = logging.getLogger(__name__)


# --------------------------------------------------------------------------- #
# Sonuç kapsayıcıları
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class PredictionRecord:
    """Değerlendirme raporundaki tek bir satır."""

    true_turtle_id: str
    predicted_turtle_id: str
    best_match_count: int
    confidence_status: str
    correct: bool


@dataclass
class EvaluationReport:
    """Hattın birleştirilmiş sonuçları."""

    total: int = 0
    correct: int = 0
    per_turtle_total: Dict[str, int] = field(default_factory=dict)
    per_turtle_correct: Dict[str, int] = field(default_factory=dict)
    records: List[PredictionRecord] = field(default_factory=list)

    @property
    def accuracy(self) -> float:
        return (self.correct / self.total) if self.total else 0.0

    def per_turtle_accuracy(self) -> Dict[str, float]:
        return {
            tid: (self.per_turtle_correct.get(tid, 0) / total)
            for tid, total in self.per_turtle_total.items()
            if total > 0
        }


# --------------------------------------------------------------------------- #
# CoordinatorAgent
# --------------------------------------------------------------------------- #
class CoordinatorAgent:
    """Uçtan uca tanıma + değerlendirme hattını çalıştıran Cephe (Facade)."""

    def __init__(
        self,
        data_agent: DataAgent,
        feature_agent: FeatureAgent,
        matcher_agent: MatcherAgent,
    ) -> None:
        """İşbirlikçi üç ajanı enjekte eder.

        Raises:
            TypeError: Argümanlardan herhangi biri yanlış türdeyse.
        """
        if not isinstance(data_agent, DataAgent):
            raise TypeError("data_agent bir DataAgent örneği olmalıdır")
        if not isinstance(feature_agent, FeatureAgent):
            raise TypeError("feature_agent bir FeatureAgent örneği olmalıdır")
        if not isinstance(matcher_agent, MatcherAgent):
            raise TypeError("matcher_agent bir MatcherAgent örneği olmalıdır")

        self._data_agent: DataAgent = data_agent
        self._feature_agent: FeatureAgent = feature_agent
        self._matcher_agent: MatcherAgent = matcher_agent

    # ------------------------------------------------------------------ #
    # Genel API
    # ------------------------------------------------------------------ #
    def run_evaluation_pipeline(
        self, train_ratio: float = 0.6
    ) -> EvaluationReport:
        """Tüm hattı çalıştırır ve bir :class:`EvaluationReport` döndürür.

        Args:
            train_ratio: Her kaplumbağanın özellik örneklerinden kayıt için
                         kullanılacak (0, 1) aralığındaki oran. Geri kalanı
                         test kümesi olarak kullanılır.

        Raises:
            ValueError: ``train_ratio`` (0, 1) aralığında değilse.
        """
        if not 0.0 < train_ratio < 1.0:
            raise ValueError(
                f"train_ratio (0, 1) aralığında olmalı; alınan: {train_ratio}"
            )

        # 1. Yükleme + ön işleme
        logger.info("[Coordinator] Adım 1/4 - DataAgent: örnekler yükleniyor")
        self._data_agent.load()
        grouped_samples: Dict[str, List[ProcessedSample]] = (
            self._data_agent.get_samples_by_turtle()
        )

        # 2. Özellik çıkarma
        logger.info("[Coordinator] Adım 2/4 - FeatureAgent: özellikler çıkarılıyor")
        grouped_features: Dict[str, List[FeatureSample]] = {
            tid: self._feature_agent.process_samples(samples)
            for tid, samples in grouped_samples.items()
        }

        # 3. Eğitim / test ayırımı
        logger.info(
            "[Coordinator] Adım 3/4 - Özellikleri ayır (train_ratio=%.2f)",
            train_ratio,
        )
        train_set, test_set = self._split_features(
            grouped_features, train_ratio
        )

        # 4. Kayıt + tahmin
        logger.info(
            "[Coordinator] Adım 4/4 - MatcherAgent: enroll(%d) + predict(%d)",
            len(train_set),
            len(test_set),
        )
        self._matcher_agent.clear_database()
        self._matcher_agent.enroll(train_set)

        report = self._evaluate(test_set)
        self._print_report(report, train_ratio)
        return report

    # ------------------------------------------------------------------ #
    # Dahili yardımcılar
    # ------------------------------------------------------------------ #
    @staticmethod
    def _split_features(
        grouped_features: Dict[str, List[FeatureSample]],
        train_ratio: float,
    ) -> Tuple[List[FeatureSample], List[FeatureSample]]:
        """Kaplumbağa bazında deterministik ayırım: ilk ``train_ratio`` kayıt,
        kalan kısım test.

        2'den az özellik örneği olan kaplumbağalar atlanır (bölünemez).
        """
        train: List[FeatureSample] = []
        test: List[FeatureSample] = []
        for tid, fsamples in grouped_features.items():
            n = len(fsamples)
            if n < 2:
                logger.warning(
                    "%s kaplumbağasının yalnızca %d özellik örneği var; "
                    "ayırım atlanıyor.",
                    tid,
                    n,
                )
                continue
            n_train = max(1, min(n - 1, int(round(n * train_ratio))))
            train.extend(fsamples[:n_train])
            test.extend(fsamples[n_train:])
        return train, test

    def _evaluate(self, test_set: List[FeatureSample]) -> EvaluationReport:
        """Her test örneğine :meth:`MatcherAgent.predict` uygular ve birleştirir."""
        report = EvaluationReport()
        progress = tqdm(
            test_set,
            desc="Predicting Turtles",
            unit="img",
            total=len(test_set),
            dynamic_ncols=True,
        )
        for query in progress:
            result = self._matcher_agent.predict(query)
            predicted = result.get("predicted_turtle_id") or "<none>"
            count = int(result.get("best_match_count", 0))
            confidence = str(result.get("confidence_status", ""))
            is_correct = predicted == query.turtle_id

            report.total += 1
            report.per_turtle_total[query.turtle_id] = (
                report.per_turtle_total.get(query.turtle_id, 0) + 1
            )
            if is_correct:
                report.correct += 1
                report.per_turtle_correct[query.turtle_id] = (
                    report.per_turtle_correct.get(query.turtle_id, 0) + 1
                )
            report.records.append(
                PredictionRecord(
                    true_turtle_id=query.turtle_id,
                    predicted_turtle_id=predicted,
                    best_match_count=count,
                    confidence_status=confidence,
                    correct=is_correct,
                )
            )
            progress.set_postfix(
                acc=f"{(report.correct / report.total) * 100:.1f}%",
                refresh=False,
            )
        progress.close()
        return report

    def _print_report(
        self, report: EvaluationReport, train_ratio: float
    ) -> None:
        """Standart çıktıya temiz, profesyonel bir değerlendirme raporu yazar."""
        bar = "=" * 78
        sep = "-" * 78

        print("\n" + bar)
        print(" KAPLUMBAĞA YÜZ TANIMA - DEĞERLENDİRME RAPORU")
        print(bar)
        print(f" Çıkarıcı           : {self._feature_agent.extractor_name}")
        print(f" Eşleştirici       : {self._matcher_agent.matcher_name}")
        print(f" Veri tabanı boyutu: {self._matcher_agent.database_size}")
        print(f" Eğitim oranı      : {train_ratio:.2f}")
        print(sep)

        # Tahmin bazında tablo
        print(
            f" {'GERÇEK':<8}{'TAHMİN':<8}{'EŞL.':>9}  "
            f"{'GÜVEN':<8}{'SONUÇ':<8}"
        )
        print(sep)
        for r in report.records:
            print(
                f" {r.true_turtle_id:<8}{r.predicted_turtle_id:<8}"
                f"{r.best_match_count:>9}  "
                f"{r.confidence_status:<8}"
                f"{('DOĞRU' if r.correct else 'YANLIŞ'):<8}"
            )
        print(sep)

        # Özet
        print(f" Toplam test örneği : {report.total}")
        print(f" Doğru tahmin       : {report.correct}")
        print(f" Genel doğruluk     : {report.accuracy * 100:.2f}%")
        print(sep)
        print(" Kaplumbağa Bazında Doğruluk:")
        for tid in sorted(report.per_turtle_total):
            total = report.per_turtle_total[tid]
            correct = report.per_turtle_correct.get(tid, 0)
            acc = (correct / total * 100.0) if total else 0.0
            print(f"   {tid:<6} {correct:>3}/{total:<3}  {acc:6.2f}%")
        print(bar + "\n")
