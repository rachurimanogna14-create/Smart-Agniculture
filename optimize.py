"""
OptiCrop Optimization Engine.

Given fixed, uncontrollable environmental context for a field (crop type,
soil pH, soil moisture, temperature, rainfall, humidity, area), this module
searches over the *controllable* input variables (nitrogen, phosphorus,
potassium, fertilizer amount, irrigation amount) to find the combination
that maximizes estimated net profit, using the trained ML model as the
objective function inside a global optimizer (differential evolution).

This turns a purely predictive model into a prescriptive decision-support
tool: "given my field conditions, what should I actually apply?"
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import differential_evolution

from src.predict import load_model
from src.utils import get_logger, load_config

logger = get_logger(__name__)

CONTROLLABLE_VARS = [
    "nitrogen",
    "phosphorus",
    "potassium",
    "fertilizer_amount",
    "irrigation_amount",
]


@dataclass
class FieldContext:
    """Fixed, uncontrollable conditions describing a field at decision time."""

    crop_type: str
    soil_ph: float
    soil_moisture: float
    temperature: float
    rainfall: float
    humidity: float
    sunlight_hours: float
    area_hectares: float


def _default_price(crop_type: str, config: dict) -> float:
    prices = config["optimize"]["crop_price_per_kg"]
    return prices.get(crop_type, 0.25)


def _net_profit_objective(
    x: np.ndarray,
    context: FieldContext,
    pipeline,
    cost_per_unit: Dict[str, float],
    price_per_kg: float,
) -> float:
    """Negative net profit (since scipy minimizes) for a candidate input vector x."""
    nitrogen, phosphorus, potassium, fertilizer_amount, irrigation_amount = x

    row = {
        "crop_type": context.crop_type,
        "soil_ph": context.soil_ph,
        "soil_moisture": context.soil_moisture,
        "temperature": context.temperature,
        "rainfall": context.rainfall,
        "humidity": context.humidity,
        "nitrogen": nitrogen,
        "phosphorus": phosphorus,
        "potassium": potassium,
        "fertilizer_amount": fertilizer_amount,
        "irrigation_amount": irrigation_amount,
        "sunlight_hours": context.sunlight_hours,
        "area_hectares": context.area_hectares,
    }
    df = pd.DataFrame([row])
    predicted_yield_per_ha = pipeline.predict(df)[0]

    revenue = predicted_yield_per_ha * price_per_kg * context.area_hectares
    cost = (
        nitrogen * cost_per_unit["nitrogen"]
        + phosphorus * cost_per_unit["phosphorus"]
        + potassium * cost_per_unit["potassium"]
        + fertilizer_amount * cost_per_unit["fertilizer_amount"]
        + irrigation_amount * cost_per_unit["irrigation_amount"]
    ) * context.area_hectares

    net_profit = revenue - cost
    return -net_profit  # minimize negative profit == maximize profit


def optimize_inputs(
    context: FieldContext,
    price_per_kg: float | None = None,
    max_iter: int | None = None,
    population_size: int | None = None,
    seed: int = 42,
) -> Dict:
    """Run the optimization engine and return the recommended input plan."""
    config = load_config()
    opt_cfg = config["optimize"]
    pipeline = load_model()

    bounds_cfg = opt_cfg["bounds"]
    bounds: List[Tuple[float, float]] = [tuple(bounds_cfg[v]) for v in CONTROLLABLE_VARS]

    cost_per_unit = opt_cfg["cost_per_unit"]
    price = price_per_kg or _default_price(context.crop_type, config)

    result = differential_evolution(
        func=_net_profit_objective,
        bounds=bounds,
        args=(context, pipeline, cost_per_unit, price),
        maxiter=max_iter or opt_cfg["max_iter"],
        popsize=population_size or opt_cfg["population_size"],
        seed=seed,
        polish=True,
        tol=1e-6,
    )

    best_x = result.x
    best_profit = -result.fun

    recommended = dict(zip(CONTROLLABLE_VARS, [float(round(v, 2)) for v in best_x]))

    row = {
        "crop_type": context.crop_type,
        "soil_ph": context.soil_ph,
        "soil_moisture": context.soil_moisture,
        "temperature": context.temperature,
        "rainfall": context.rainfall,
        "humidity": context.humidity,
        "sunlight_hours": context.sunlight_hours,
        "area_hectares": context.area_hectares,
        **recommended,
    }
    predicted_yield_per_ha = float(pipeline.predict(pd.DataFrame([row]))[0])

    return {
        "crop_type": context.crop_type,
        "area_hectares": context.area_hectares,
        "recommended_inputs": recommended,
        "predicted_yield_kg_per_ha": round(predicted_yield_per_ha, 2),
        "predicted_total_yield_kg": round(predicted_yield_per_ha * context.area_hectares, 2),
        "estimated_net_profit": round(best_profit, 2),
        "price_per_kg_used": price,
        "converged": bool(result.success),
        "iterations": int(result.nit),
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="OptiCrop input optimization engine")
    parser.add_argument("--crop", dest="crop_type", type=str, required=True)
    parser.add_argument("--soil_ph", type=float, required=True)
    parser.add_argument("--soil_moisture", type=float, required=True)
    parser.add_argument("--temperature", type=float, required=True)
    parser.add_argument("--rainfall", type=float, required=True)
    parser.add_argument("--humidity", type=float, required=True)
    parser.add_argument("--sunlight_hours", type=float, default=7.5)
    parser.add_argument("--area_hectares", type=float, required=True)
    parser.add_argument("--price_per_kg", type=float, default=None)
    return parser


def main():
    parser = build_arg_parser()
    args = parser.parse_args()

    context = FieldContext(
        crop_type=args.crop_type,
        soil_ph=args.soil_ph,
        soil_moisture=args.soil_moisture,
        temperature=args.temperature,
        rainfall=args.rainfall,
        humidity=args.humidity,
        sunlight_hours=args.sunlight_hours,
        area_hectares=args.area_hectares,
    )

    logger.info("Running optimization engine (this may take a few seconds)...")
    result = optimize_inputs(context, price_per_kg=args.price_per_kg)

    logger.info("=== Recommended Input Plan ===")
    for k, v in result["recommended_inputs"].items():
        logger.info(f"  {k}: {v}")
    logger.info(f"Predicted yield: {result['predicted_yield_kg_per_ha']} kg/ha")
    logger.info(f"Predicted total production: {result['predicted_total_yield_kg']} kg")
    logger.info(f"Estimated net profit: ${result['estimated_net_profit']}")


if __name__ == "__main__":
    main()
