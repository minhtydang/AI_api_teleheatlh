import math
import random
from dataclasses import dataclass
from typing import Callable, Dict, List, Tuple

import numpy as np


@dataclass
class GOAConfig:
    population_size: int = 5
    max_iterations: int = 5
    learning_rate_range: Tuple[float, float] = (0.0001, 0.1)
    batch_size_range: Tuple[int, int] = (8, 256)
    dropout_range: Tuple[float, float] = (0.1, 0.8)
    hidden_units_range: Tuple[int, int] = (32, 256)
    seed: int = 42


def _initialize_population(cfg: GOAConfig) -> np.ndarray:
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    pop = []
    for _ in range(cfg.population_size):
        lr = np.random.uniform(*cfg.learning_rate_range)
        batch = int(np.random.uniform(*cfg.batch_size_range))
        dropout = np.random.uniform(*cfg.dropout_range)
        hidden = int(np.random.uniform(*cfg.hidden_units_range))
        pop.append([lr, batch, dropout, hidden])
    return np.array(pop, dtype=float)


def _clip(individual: np.ndarray, cfg: GOAConfig) -> np.ndarray:
    lr = np.clip(individual[0], *cfg.learning_rate_range)
    batch = np.clip(individual[1], *cfg.batch_size_range)
    dropout = np.clip(individual[2], *cfg.dropout_range)
    hidden = np.clip(individual[3], *cfg.hidden_units_range)
    return np.array([lr, batch, dropout, hidden], dtype=float)


def goa_optimize(
    evaluate_fn: Callable[[Dict[str, float]], float],
    cfg: GOAConfig,
) -> Dict[str, float]:
    """
    GOA tối ưu hóa hyperparameters.
    evaluate_fn: nhận dict hyperparams, trả về fitness (cao hơn tốt hơn).
    Trả về best params.
    """
    pop = _initialize_population(cfg)
    fitness = np.array(
        [
            evaluate_fn(
                {
                    "learning_rate": ind[0],
                    "batch_size": int(ind[1]),
                    "dropout_rate": ind[2],
                    "hidden_units": int(ind[3]),
                }
            )
            for ind in pop
        ]
    )

    best_idx = int(np.argmax(fitness))
    best = pop[best_idx].copy()

    # Các hằng số cho hành vi (giản lược, vẫn tuân 4 phương trình)
    for t in range(cfg.max_iterations):
        R = 2 - 2 * (t / cfg.max_iterations)  # giảm dần

        # m_G: best toàn cục, G_BH: trung bình
        m_G = best.copy()
        G_BH = np.mean(pop, axis=0)

        new_pop = []
        for i, x in enumerate(pop):
            # Các hệ số ngẫu nhiên
            r = np.random.rand(7)
            # v_r, v_1r: vector ngẫu nhiên [-1,1]
            v_r = (np.random.rand(4) * 2 - 1)
            v_1r = (np.random.rand(4) * 2 - 1)
            D = np.random.rand(4)
            L = np.array([cfg.learning_rate_range[0], cfg.batch_size_range[0], cfg.dropout_range[0], cfg.hidden_units_range[0]])
            U = np.array([cfg.learning_rate_range[1], cfg.batch_size_range[1], cfg.dropout_range[1], cfg.hidden_units_range[1]])

            # 4 hành vi:
            # 1) TSM
            G_TSM = m_G - np.abs(r[0] * G_BH - r[1] * x) * R * v_r
            # 2) MH
            G_MH = (G_BH + v_1r) + (r[2] * m_G - r[3] * x) * v_1r
            # 3) BMH
            G_BMH = (x - D) + (r[4] * m_G - r[5] * G_BH) * v_r
            # 4) MSF
            G_MSF = (U - L) * r[6] + L

            # Hợp nhất tuyến tính có trọng số (giản lược, có thể điều chỉnh)
            new_x = (G_TSM + G_MH + G_BMH + G_MSF) / 4.0

            # Clip để nằm trong bounds
            new_x = _clip(new_x, cfg)
            new_pop.append(new_x)

        pop = np.array(new_pop)

        # Đánh giá
        fitness = np.array(
            [
                evaluate_fn(
                    {
                        "learning_rate": ind[0],
                        "batch_size": int(ind[1]),
                        "dropout_rate": ind[2],
                        "hidden_units": int(ind[3]),
                    }
                )
                for ind in pop
            ]
        )

        # Cập nhật best
        best_idx = int(np.argmax(fitness))
        if fitness[best_idx] > evaluate_fn(
            {
                "learning_rate": best[0],
                "batch_size": int(best[1]),
                "dropout_rate": best[2],
                "hidden_units": int(best[3]),
            }
        ):
            best = pop[best_idx].copy()

    return {
        "learning_rate": float(best[0]),
        "batch_size": int(best[1]),
        "dropout_rate": float(best[2]),
        "hidden_units": int(best[3]),
    }


