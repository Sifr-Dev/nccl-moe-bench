import math

import pytest

from nccl_moe_bench.collectives import planned_iters
from nccl_moe_bench.overlap import _mean, _median
from nccl_moe_bench.run_all import build_parser, parse_float_list, parse_int_list, parse_str_list


def test_planned_iters_scales_for_small_messages():
    assert planned_iters(1.0, 10) == 200
    assert planned_iters(4.0, 10) == 100
    assert planned_iters(32.0, 10) == 30
    assert planned_iters(256.0, 10) == 10
    # base_iters always wins when larger
    assert planned_iters(512.0, 50) == 50
    assert planned_iters(1.0, 500) == 500


def test_parse_helpers():
    assert parse_int_list("4, 8,16") == [4, 8, 16]
    assert parse_float_list("1, 2.5,16") == [1.0, 2.5,16.0]
    assert parse_str_list("float16, float32") == ["float16", "float32"]
    assert parse_int_list("") == []


def test_build_parser_defaults_and_overrides():
    parser = build_parser()
    args = parser.parse_args([])
    assert args.mode == "auto"
    assert args.world_size == 2
    assert args.top_k == 2
    assert args.expert_counts == "4,8"
    args2 = parser.parse_args(
        ["--mode", "local", "--sizes-mb", "1,8", "--dtypes", "float32", "--skip-triton"]
    )
    assert args2.mode == "local"
    assert args2.sizes_mb == "1,8"
    assert args2.dtypes == "float32"
    assert args2.skip_triton is True


def test_mean_and_median():
    assert math.isclose(_mean([1.0, 2.0, 3.0]), 2.0)
    assert math.isclose(_median([3.0, 1.0, 2.0]), 2.0)
    assert math.isclose(_median([4.0, 1.0, 3.0, 2.0]), 2.5)
    assert math.isclose(_mean([5.0]), 5.0)
