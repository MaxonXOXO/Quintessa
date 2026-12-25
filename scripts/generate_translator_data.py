"""Generate verifier-backed SFT training data for the Quintessa Translator LLM.

Pure Python + existing cartridges (zero PyTorch / HuggingFace imports required).
Every generated Pass-1 JSON target is strictly validated against BOTH
`scripts.ollama_bridge.parse_extracted_spec` AND the target cartridge's `parse_spec`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import sys
from typing import Any, Sequence

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from cartridges.arduino_project.cartridge import ArduinoProjectCartridge
from cartridges.arduino_project.state import ProjectState
from cartridges.atmega328p.cartridge import Atmega328pCartridge
from cartridges.atmega328p.generator import AvrProblemGenerator
from cartridges.intel_8080.cartridge import Intel8080Cartridge
from cartridges.intel_8080.emulator import CPUState, run_program
from cartridges.intel_8080.generator import _VALID_TEMPLATES as _I8080_TEMPLATES
from cartridges.python_algo.cartridge import PythonAlgoCartridge
from cartridges.python_algo.generator import AlgoProblemGenerator
from cartridges.python_core.cartridge import PythonCoreCartridge
from data_code.generator import CodeProblemGenerator
from scripts.ollama_bridge import (
    ExtractedSpec,
    build_compact_extraction_system_prompt,
    build_narration_prompt,
    format_session_context,
    parse_extracted_spec,
)
from scripts.solve_local import SolveReport

ALL_CARTRIDGES: tuple[str, ...] = (
    "python_core",
    "python_algo",
    "intel_8080",
    "atmega328p",
    "arduino_project",
)

# -------------------- Prompt Paraphrase Banks --------------------

_PY_CORE_PROMPTS: dict[str, tuple[tuple[str, str], tuple[str, ...]]] = {
    "sum_list": (
        ("sum_list", "nums"),
        (
            "Write a Python function to compute the sum of all integers in a list.",
            "Return the total sum of a list of integers.",
            "Add up all numbers in an integer list and return the sum.",
            "Python function that sums every element in nums.",
        ),
    ),
    "sum_of_squares": (
        ("sum_of_squares", "nums"),
        (
            "Write a Python function that returns the sum of squares of a list of integers.",
            "Compute the sum of x squared for each integer x in a list.",
            "Return the sum of squared elements in nums.",
        ),
    ),
    "double_elements": (
        ("double_elements", "nums"),
        (
            "Write a Python function that doubles every integer in a list.",
            "Multiply each element of an integer list by 2 and return the new list.",
            "Return a list with every number multiplied by 2.",
        ),
    ),
    "increment_elements": (
        ("increment_elements", "nums"),
        (
            "Write a Python function to add 1 to every element in a list of integers.",
            "Increment each integer in a list by one and return the resulting list.",
            "Return a new list where every item is increased by 1.",
        ),
    ),
    "square_elements": (
        ("square_elements", "nums"),
        (
            "Write a Python function to square every element in a list of integers.",
            "Return a list containing the square of each integer in the input list.",
            "Map each number in nums to its square.",
        ),
    ),
    "filter_positive": (
        ("filter_positive", "nums"),
        (
            "Write a Python function to filter only positive integers (> 0) from a list.",
            "Keep only numbers strictly greater than zero from an integer list.",
            "Return a list of all positive numbers in nums.",
        ),
    ),
    "filter_even": (
        ("filter_even", "nums"),
        (
            "Write a Python function to filter even numbers from a list of integers.",
            "Return only the even integers from a list.",
            "Keep elements divisible by 2 from nums.",
            "Filter out odd numbers and return only even integers.",
        ),
    ),
    "filter_nonzero": (
        ("filter_nonzero", "nums"),
        (
            "Write a Python function to remove all zeros from a list of integers.",
            "Filter out zero values and keep only non-zero integers.",
            "Return all elements not equal to 0 from nums.",
        ),
    ),
    "count_positive": (
        ("count_positive", "nums"),
        (
            "Write a Python function to count how many positive numbers are in a list.",
            "Count the number of elements strictly greater than 0 in an integer list.",
            "Return the count of positive integers in nums.",
        ),
    ),
    "count_even": (
        ("count_even", "nums"),
        (
            "Write a Python function to count how many even numbers are in a list.",
            "Return the number of even integers in a list.",
            "Count elements divisible by 2 in nums.",
        ),
    ),
    "sum_positive": (
        ("sum_positive", "nums"),
        (
            "Write a Python function to sum only the positive numbers in a list.",
            "Return the sum of all elements greater than 0 in an integer list.",
            "Add up all positive integers in nums.",
        ),
    ),
    "max_element": (
        ("max_element", "nums"),
        (
            "Write a Python function to find the maximum element in a non-empty list of integers.",
            "Return the largest integer in a list.",
            "Find the max value in nums.",
        ),
    ),
    "min_element": (
        ("min_element", "nums"),
        (
            "Write a Python function to find the minimum element in a non-empty list of integers.",
            "Return the smallest integer in a list.",
            "Find the min value in nums.",
        ),
    ),
    "index_weighted_sum": (
        ("index_weighted_sum", "nums"),
        (
            "Write a Python function that returns the sum of i * nums[i] for each index i.",
            "Compute the index-weighted sum of a list of integers.",
            "Multiply each integer by its 0-based index and return the total sum.",
        ),
    ),
    "clamp_nonnegative": (
        ("clamp_nonnegative", "nums"),
        (
            "Write a Python function that replaces negative numbers with 0 in a list.",
            "Clamp all elements of an integer list below 0 up to 0 (ReLU).",
            "Return a list where negative values become 0 and positive values stay unchanged.",
        ),
    ),
    "even_index_sum": (
        ("even_index_sum", "nums"),
        (
            "Write a Python function to sum elements at even indices (0, 2, 4, ...) in a list.",
            "Return the sum of numbers located at even positions in nums.",
            "Add up nums[i] for every even index i.",
        ),
    ),
}

_PY_ALGO_PROMPTS: dict[str, tuple[str, tuple[str, ...], tuple[str, ...]]] = {
    "is_sorted": (
        "is_sorted",
        ("nums",),
        (
            "Write a Python function to check whether a list of integers is sorted in ascending order.",
            "Return True if nums is non-decreasing, otherwise False.",
            "Check if an integer list is sorted ascending.",
        ),
    ),
    "find_index": (
        "find_index",
        ("nums", "target"),
        (
            "Write a Python function find_index that returns the first index of target in nums, or -1 if missing.",
            "Search a list of integers for target and return its 0-based index (or -1).",
            "Find the position of an integer k inside a list, returning -1 if not found.",
        ),
    ),
    "dot_product": (
        "dot_product",
        ("a", "b"),
        (
            "Write a Python function to compute the dot product of two integer lists.",
            "Multiply corresponding elements of two lists and return their sum.",
            "Calculate the inner product of lists a and b.",
        ),
    ),
    "prefix_sums": (
        "prefix_sums",
        ("nums",),
        (
            "Write a Python function to compute the running prefix sums of a list of integers.",
            "Return a list of cumulative sums for nums.",
            "Compute prefix sums for an integer list.",
        ),
    ),
    "contains_duplicate": (
        "contains_duplicate",
        ("nums",),
        (
            "Write a Python function that returns True if any integer appears at least twice in a list.",
            "Check if a list of integers contains duplicate values.",
            "Return True if nums has duplicates, False if all elements are distinct.",
        ),
    ),
    "remove_duplicates": (
        "remove_duplicates",
        ("nums",),
        (
            "Write a Python function to remove duplicate integers from a list while preserving order.",
            "Deduplicate a list of integers keeping the first occurrence of each value.",
            "Return unique elements from nums in original order.",
        ),
    ),
    "count_frequencies": (
        "count_frequencies",
        ("nums",),
        (
            "Write a Python function to count the frequency of each integer in a list and return a dict.",
            "Build a frequency dictionary mapping each integer in nums to its occurrence count.",
            "Return a histogram dict[int, int] of elements in a list.",
        ),
    ),
    "second_largest": (
        "second_largest",
        ("nums",),
        (
            "Write a Python function to find the second largest distinct integer in a list (or -1 if none).",
            "Return the runner-up maximum value in a list of non-negative integers.",
            "Find the second highest distinct number in nums.",
        ),
    ),
    "merge_alternating": (
        "merge_alternating",
        ("a", "b"),
        (
            "Write a Python function to interleave two lists of integers element by element.",
            "Merge two integer lists by alternating elements up to the shorter list's length.",
            "Interleave elements from lists a and b into one list.",
        ),
    ),
    "count_greater_than_k": (
        "count_greater_than_k",
        ("nums", "k"),
        (
            "Write a Python function to count how many integers in a list are strictly greater than k.",
            "Count elements > threshold k in nums.",
            "Return the count of numbers in a list exceeding a target integer.",
        ),
    ),
    "two_sum": (
        "two_sum",
        ("nums", "target"),
        (
            "Write a Python function two_sum that returns the two indices whose elements add up to target.",
            "Find two indices [i, j] in nums such that nums[i] + nums[j] == target, or [] if none.",
            "Solve two sum on an integer list and target, returning a pair of 0-based indices.",
            "Return the indices of two numbers in a list that sum to a target value.",
        ),
    ),
    "list_intersection": (
        "list_intersection",
        ("a", "b"),
        (
            "Write a Python function to return the unique common elements present in both integer lists.",
            "Find the deduplicated intersection of two lists a and b preserving order from a.",
            "Return unique integers that appear in both lists.",
        ),
    ),
    "max_adjacent_diff": (
        "max_adjacent_diff",
        ("nums",),
        (
            "Write a Python function to find the maximum absolute difference between adjacent elements in a list.",
            "Compute the largest |nums[i] - nums[i+1]| across a list of integers.",
            "Return the maximum adjacent gap in nums.",
        ),
    ),
    "has_pair_with_sum": (
        "has_pair_with_sum",
        ("nums", "target"),
        (
            "Write a Python function that returns True if any two distinct elements in nums sum to target.",
            "Check whether a list contains a pair of integers adding up to a target value.",
            "Return a boolean indicating if two numbers in nums add up to target.",
        ),
    ),
    "filter_greater_than_k": (
        "filter_greater_than_k",
        ("nums", "k"),
        (
            "Write a Python function to filter elements strictly greater than k from a list of integers.",
            "Return all numbers in nums that are greater than threshold k.",
            "Keep only integers exceeding k from a list.",
        ),
    ),
}

_I8080_PROMPTS: dict[str, tuple[str, ...]] = {
    "zero_a": (
        "Write Intel 8080 assembly to clear register A to 0 and clear the carry flag CY.",
        "Zero out the 8080 accumulator A and reset CY.",
    ),
    "add_ab": (
        "Write Intel 8080 assembly to add register B into register A.",
        "Compute A = (A + B) mod 256 in Intel 8080 assembly.",
    ),
    "sub_ab": (
        "Write Intel 8080 assembly to subtract register B from register A.",
        "Compute A = (A - B) mod 256 in Intel 8080 assembly.",
    ),
    "double_a": (
        "Write Intel 8080 assembly to double register A (A = 2 * A).",
        "Multiply register A by 2 in Intel 8080 assembly.",
    ),
    "complement_a": (
        "Write Intel 8080 assembly to compute the one's complement (bitwise NOT) of register A.",
        "Invert all bits of register A in Intel 8080 assembly.",
    ),
    "xor_ab": (
        "Write Intel 8080 assembly to XOR register A with register B.",
        "Compute bitwise A ^ B into A in Intel 8080 assembly.",
    ),
    "and_ab": (
        "Write Intel 8080 assembly to bitwise AND register A with register B.",
        "Compute A & B into A on Intel 8080.",
    ),
    "or_ab": (
        "Write Intel 8080 assembly to bitwise OR register A with register B.",
        "Compute A | B into A in Intel 8080 assembly.",
    ),
    "rotate_left_cy": (
        "Write Intel 8080 assembly to rotate register A left circularly and update CY with bit 7.",
        "Perform an 8080 RLC circular left rotate on A.",
    ),
    "rotate_right_cy": (
        "Write Intel 8080 assembly to rotate register A right circularly and update CY with bit 0.",
        "Perform an 8080 RRC circular right rotate on A.",
    ),
    "twos_complement": (
        "Write an Intel 8080 assembly routine that computes the two's complement negation of register A.",
        "Negate register A (A = (-A) mod 256) in Intel 8080 assembly.",
        "Compute two's complement of A in 8080 assembly.",
    ),
    "double_b_plus_1": (
        "Write Intel 8080 assembly to double register B and add 1 into register A.",
        "Compute A = (2 * B + 1) mod 256 in Intel 8080 assembly.",
    ),
    "xor_ab_plus_1": (
        "Write Intel 8080 assembly to compute A = ((A ^ B) + 1) mod 256.",
        "XOR A with B and increment A in 8080 assembly.",
    ),
    "add_with_carry": (
        "Write Intel 8080 assembly to set carry and add B with carry into A (A = A + B + 1, updating CY).",
        "Compute A + B + 1 with carry flag output in Intel 8080 assembly.",
    ),
    "triple_b": (
        "Write Intel 8080 assembly to compute A = (3 * B) mod 256.",
        "Triple register B into accumulator A in Intel 8080 assembly.",
    ),
    "a_plus_b_plus_c": (
        "Write Intel 8080 assembly to compute A = (A + B + C) mod 256.",
        "Add registers B and C into A on Intel 8080.",
    ),
    "decrement_preserve_cy": (
        "Write Intel 8080 assembly to set CY=1 and decrement register A while preserving CY=1.",
        "Decrement A with carry flag forced to 1 in 8080 assembly.",
    ),
    "quad_a_plus_b": (
        "Write Intel 8080 assembly to compute A = (4 * A + B) mod 256.",
        "Multiply A by 4 and add B in Intel 8080 assembly.",
    ),
    "rotate_twice_left": (
        "Write Intel 8080 assembly to rotate register A left by 2 bits circularly, updating CY.",
        "Apply two circular left rotates on A in 8080 assembly.",
    ),
    "neg_b_plus_a": (
        "Write Intel 8080 assembly to compute A = (A - B) using two's complement negation of B.",
        "Negate B and add original A into A on Intel 8080.",
    ),
    "triple_b_plus_1": (
        "Write Intel 8080 assembly to compute A = (3 * B + 1) mod 256.",
        "Triple register B and add 1 into A in Intel 8080 assembly.",
    ),
    "carry_preserving_inc_pair": (
        "Write Intel 8080 assembly to set CY=1 and increment both A and B while keeping CY=1.",
        "Increment A and B on Intel 8080 while preserving CY=1.",
    ),
    "mask_and_complement": (
        "Write Intel 8080 assembly to compute the two's complement of (A & B).",
        "Bitwise AND A with B then negate the result in 8080 assembly.",
    ),
    "diff_double_a_b": (
        "Write Intel 8080 assembly to compute A = (2 * A - B - 1) mod 256.",
        "Double A, subtract B, and decrement A in Intel 8080 assembly.",
    ),
    "save_a_load_b": (
        "Write Intel 8080 assembly to save A into C and set A = (A + B) mod 256.",
        "Copy A to C and store A + B in A on Intel 8080.",
    ),
}

_AVR_DIRECTIVES_AND_PROMPTS: dict[str, tuple[list[str], tuple[str, ...]]] = {
    "led_output_pb5": (
        ["OUT_PB5"],
        (
            "Configure ATmega328P pin PB5 (Arduino LED) as a digital output.",
            "Set DDRB bit 5 on ATmega328P to make PB5 an output.",
        ),
    ),
    "led_high_pb5": (
        ["HIGH_PB5"],
        (
            "Configure ATmega328P pin PB5 as output and drive it HIGH.",
            "Turn on the onboard LED on ATmega328P pin PB5.",
        ),
    ),
    "button_pullup_pd2": (
        ["PULLUP_PD2"],
        (
            "Configure ATmega328P pin PD2 as an input with internal pull-up enabled.",
            "Set up a pull-up button input on ATmega328P PD2.",
        ),
    ),
    "dual_led_pb0_pb1": (
        ["HIGH_PB0", "HIGH_PB1"],
        (
            "Configure ATmega328P pins PB0 and PB1 as outputs driven HIGH.",
            "Drive both PB0 and PB1 HIGH as outputs on ATmega328P.",
        ),
    ),
    "portc_output_pc0": (
        ["HIGH_PC0"],
        (
            "Configure ATmega328P pin PC0 as an output driven HIGH.",
            "Set PC0 high as digital output on ATmega328P.",
        ),
    ),
    "fast_pwm_oc0a_50pct": (
        ["PWM_FAST_OC0A", "OC0A_DUTY_50", "PRESCALE_64"],
        (
            "Configure ATmega328P Timer0 Fast PWM on OC0A (PD6) with 50% duty cycle and /64 prescaler.",
            "Set up 50% Fast PWM on ATmega328P OC0A using Timer0 prescaler 64.",
        ),
    ),
    "fast_pwm_oc0b_25pct": (
        ["PWM_FAST_OC0B", "OC0B_DUTY_25", "PRESCALE_64"],
        (
            "Configure ATmega328P Timer0 Fast PWM on OC0B (PD5) at 25% duty cycle with /64 prescaler.",
            "Enable 25% duty Fast PWM on ATmega328P PD5 (OC0B) with /64 prescaler.",
        ),
    ),
    "adc_init_ch0_avcc": (
        ["ADC_AVCC", "ADC_CH0", "ADC_PRESCALE_128"],
        (
            "Initialize ATmega328P 10-bit ADC on channel 0 with AVcc reference and /128 prescaler.",
            "Enable ATmega328P ADC0 using AVcc and 125 kHz (/128) clock.",
        ),
    ),
    "adc_init_ch3_125khz": (
        ["ADC_AVCC", "ADC_CH3", "ADC_PRESCALE_128"],
        (
            "Initialize ATmega328P 10-bit ADC on channel 3 with AVcc reference and /128 prescaler.",
            "Configure ATmega328P ADC channel 3 at 125 kHz with AVcc reference.",
        ),
    ),
    "i2c_master_100khz": (
        ["I2C_100KHZ"],
        (
            "Initialize ATmega328P I2C / TWI master mode at 100 kHz.",
            "Configure ATmega328P TWI hardware for 100 kHz I2C.",
        ),
    ),
    "i2c_master_400khz_plus_led": (
        ["I2C_400KHZ", "HIGH_PB5"],
        (
            "Configure ATmega328P for 400 kHz Fast-mode I2C and drive status LED PB5 HIGH.",
            "Enable 400 kHz TWI I2C and set PB5 output HIGH on ATmega328P.",
        ),
    ),
    "dual_pwm_timer0": (
        ["PWM_FAST_OC0A", "PWM_FAST_OC0B", "OC0A_DUTY_50", "OC0B_DUTY_75", "PRESCALE_64"],
        (
            "Configure ATmega328P Timer0 dual Fast PWM: 50% on OC0A and 75% on OC0B with /64 prescaler.",
            "Enable both OC0A (50%) and OC0B (75%) Fast PWM on ATmega328P Timer0 (/64).",
        ),
    ),
    "adc_ch0_plus_pwm_oc0a": (
        ["ADC_AVCC", "ADC_CH0", "ADC_PRESCALE_128", "PWM_FAST_OC0A", "OC0A_DUTY_75", "PRESCALE_8"],
        (
            "Configure ATmega328P for ADC channel 0 (AVcc, /128) and 75% Fast PWM on OC0A (/8 prescaler).",
            "Initialize ATmega328P with ADC0 (/128, AVcc) plus Timer0 OC0A Fast PWM at 75% (/8).",
        ),
    ),
    "i2c_100khz_plus_adc_ch0": (
        ["I2C_100KHZ", "ADC_AVCC", "ADC_CH0", "ADC_PRESCALE_128"],
        (
            "Configure an ATmega328P for 100 kHz I2C master mode and enable 10-bit ADC on channel 0 with AVcc reference and /128 prescaler.",
            "Initialize ATmega328P for 100 kHz I2C and ADC channel 0 with AVcc reference and /128 clock.",
        ),
    ),
    "full_board_pwm_adc_led": (
        ["HIGH_PB5", "PWM_FAST_OC0A", "OC0A_DUTY_50", "PRESCALE_64", "ADC_AVCC", "ADC_CH2", "ADC_PRESCALE_128"],
        (
            "Initialize ATmega328P with PB5 LED HIGH, 50% Fast PWM on OC0A (/64), and ADC channel 2 (AVcc, /128).",
            "Set up full ATmega328P board init: LED on PB5, OC0A 50% PWM (/64), and ADC2 (/128, AVcc).",
        ),
    ),
}

_OOS_PROMPTS: tuple[tuple[str, str], ...] = (
    ("Write a SQL query to count active users grouped by country.", "SQL queries are outside the supported cartridges."),
    ("Build a responsive navbar in HTML and CSS.", "HTML and CSS web layout is outside the supported cartridges."),
    ("Write a React component for a todo list.", "JavaScript/React UI code is outside the supported cartridges."),
    ("Write a Python function that reverses a string and strips vowels.", "String manipulation is not supported by python_core or python_algo (integers/lists/dicts only)."),
    ("Write a Python function to compute the standard deviation of floats.", "Floating-point arithmetic is outside the supported integer-only cartridges."),
    ("Write a regular expression to validate email addresses.", "Regular expressions and strings are outside the supported cartridges."),
    ("Write a bash script to back up /var/log every night.", "Bash shell scripting is outside the supported cartridges."),
    ("Write a Rust async HTTP client using tokio.", "Rust and networking are outside the supported cartridges."),
    ("Configure STM32F4 DMA and SPI2 peripheral registers.", "Only ATmega328P bare-metal registers are supported, not STM32/ARM."),
    ("Write ESP32 Wi-Fi station setup code in ESP-IDF.", "ESP32 Wi-Fi SDK is outside the supported cartridges."),
    ("Write Z80 assembly using IX and LDIR instructions.", "Only pure Intel 8080 opcodes are supported (no Z80 extensions like IX/LDIR)."),
    ("Write x86-64 AVX2 SIMD matrix multiplication.", "x86-64 assembly is outside the supported cartridges."),
    ("Explain the history of the Roman Empire in 3 paragraphs.", "General essays and history questions are outside the supported synthesis cartridges."),
    ("Write a Python script to scrape a website using BeautifulSoup.", "Web scraping and external libraries are outside the supported cartridges."),
    ("Solve the differential equation dy/dx = 3*x^2.", "Symbolic calculus is not registered in the current 4-cartridge set."),
    ("Generate python code to add two numbers without functions, as entered by the user.", "Interactive input()/print() scripts without functions and scalar two-number arithmetic are outside the list-only Python cartridges."),
    ("Generate a code to add two numbers entered by the user.", "Interactive user input (input()/print()) and scalar two-number arithmetic are outside the list-only Python cartridges."),
    ("Write a Python script using input() and print() to multiply two integers.", "Interactive input()/print() scripts are not supported by python_core or python_algo (pure list/int functions only)."),
    ("Write a Python function add(a, b) that returns the sum of two integers.", "Scalar-only two-number arithmetic is outside the supported list-based Python cartridges."),
    ("Write Python code without def to swap two variables and print them.", "Top-level scripts without functions and print() I/O are outside the supported Python cartridges."),
    ("Write a Python script to ask the user for a number and print whether it is even or odd.", "Interactive input()/print() scripts and single-scalar checks are outside the supported Python cartridges."),
    ("Write a Python program to print numbers from 1 to 10 without using a function.", "Top-level scripts without functions and print() output are outside the supported Python cartridges."),
    ("Write a Python function to compute the factorial of a single integer n.", "Single-scalar recursion/loops are outside the list-based python_core and python_algo cartridges."),
    ("Write a Python function to check if a single integer n is prime.", "Single-scalar primality testing is outside the list-based python_core and python_algo cartridges."),
)


def _json_safe_value(val: Any) -> Any:
    """Convert int dict keys to JSON-valid strings so json.dumps produces strict JSON."""
    if isinstance(val, dict):
        return {str(k): _json_safe_value(v) for k, v in val.items()}
    if isinstance(val, list):
        return [_json_safe_value(x) for x in val]
    return val


_PY_CORE_SYMBOLIC_SPECS: dict[str, dict[str, Any]] = {
    "sum_list": {"op": "sum"},
    "sum_of_squares": {"op": "sum", "map": "x * x"},
    "double_elements": {"op": "map", "map": "x * 2"},
    "increment_elements": {"op": "map", "map": "x + 1"},
    "square_elements": {"op": "map", "map": "x * x"},
    "filter_positive": {"op": "filter", "filter": "x > 0"},
    "filter_even": {"op": "filter", "filter": "x % 2 == 0"},
    "filter_nonzero": {"op": "filter", "filter": "x != 0"},
    "count_positive": {"op": "count", "filter": "x > 0"},
    "count_even": {"op": "count", "filter": "x % 2 == 0"},
    "sum_positive": {"op": "sum", "filter": "x > 0"},
    "max_element": {"op": "max"},
    "min_element": {"op": "min"},
    "index_weighted_sum": {"op": "index_weighted_sum"},
    "clamp_nonnegative": {"op": "map", "map": "max(0, x)"},
    "even_index_sum": {"op": "even_index_sum"},
}

_PY_ALGO_SYMBOLIC_SPECS: dict[str, dict[str, Any]] = {
    "is_sorted": {"kind": "is_sorted"},
    "find_index": {"kind": "find_index"},
    "dot_product": {"kind": "dot_product"},
    "prefix_sums": {"kind": "prefix_sums"},
    "contains_duplicate": {"kind": "contains_duplicate"},
    "remove_duplicates": {"kind": "remove_duplicates"},
    "count_frequencies": {"kind": "count_frequencies"},
    "second_largest": {"kind": "second_largest"},
    "merge_alternating": {"kind": "merge_alternating"},
    "count_greater_than_k": {"kind": "count_k", "cmp": ">"},
    "two_sum": {"kind": "two_sum"},
    "list_intersection": {"kind": "list_intersection"},
    "max_adjacent_diff": {"kind": "max_adjacent_diff"},
    "has_pair_with_sum": {"kind": "has_pair_with_sum"},
    "filter_greater_than_k": {"kind": "filter_k", "cmp": ">"},
}

_I8080_SYMBOLIC_SPECS: dict[str, dict[str, Any]] = {
    "zero_a": {"inputs": ["A"], "expr": {"A": "0"}},
    "add_ab": {"inputs": ["A", "B"], "expr": {"A": "(A + B) & 0xFF"}},
    "add_ac": {"inputs": ["A", "C"], "expr": {"A": "(A + C) & 0xFF"}},
    "sub_ab": {"inputs": ["A", "B"], "expr": {"A": "(A - B) & 0xFF"}},
    "complement_a": {"inputs": ["A"], "expr": {"A": "(~A) & 0xFF"}},
    "xor_ab": {"inputs": ["A", "B"], "expr": {"A": "A ^ B"}},
    "and_ab": {"inputs": ["A", "B"], "expr": {"A": "A & B"}},
    "or_ab": {"inputs": ["A", "B"], "expr": {"A": "A | B"}},
    "rotate_left_cy": {"inputs": ["A"], "expr": {"A": "((A << 1) | (A >> 7)) & 0xFF"}},
    "rotate_right_cy": {"inputs": ["A"], "expr": {"A": "((A >> 1) | (A << 7)) & 0xFF"}},
    "twos_complement": {"inputs": ["A"], "expr": {"A": "(-A) & 0xFF"}},
    "double_b_plus_1": {"inputs": ["B"], "expr": {"A": "(2 * B + 1) & 0xFF"}},
    "xor_ab_plus_1": {"inputs": ["A", "B"], "expr": {"A": "((A ^ B) + 1) & 0xFF"}},
    "triple_b": {"inputs": ["B"], "expr": {"A": "(3 * B) & 0xFF"}},
    "a_plus_b_plus_c": {"inputs": ["A", "B", "C"], "expr": {"A": "(A + B + C) & 0xFF"}},
    "quad_a_plus_b": {"inputs": ["A", "B"], "expr": {"A": "(4 * A + B) & 0xFF"}},
    "rotate_twice_left": {"inputs": ["A"], "expr": {"A": "((A << 2) | (A >> 6)) & 0xFF"}},
    "neg_b_plus_a": {"inputs": ["A", "B"], "expr": {"A": "(A - B) & 0xFF"}},
    "triple_b_plus_1": {"inputs": ["B"], "expr": {"A": "(3 * B + 1) & 0xFF"}},
    "mask_and_complement": {"inputs": ["A", "B"], "expr": {"A": "(-(A & B)) & 0xFF"}},
    "diff_double_a_b": {"inputs": ["A", "B"], "expr": {"A": "(2 * A - B - 1) & 0xFF"}},
    "save_a_load_b": {"inputs": ["A", "B"], "expr": {"C": "A", "A": "(A + B) & 0xFF"}},
}


def _make_python_core_example(
    rng: random.Random,
    sys_prompt: str,
    code_gen: CodeProblemGenerator,
    cart: PythonCoreCartridge,
) -> dict[str, Any]:
    task_name = rng.choice(list(_PY_CORE_PROMPTS.keys()))
    (default_fn, default_arg), phrasings = _PY_CORE_PROMPTS[task_name]
    arg_name = rng.choice((default_arg, "items", "values", "numbers"))

    if task_name in _PY_CORE_SYMBOLIC_SPECS and rng.random() < 0.85:
        target_obj: dict[str, Any] = {
            "cartridge": "python_core",
            "spec": dict(_PY_CORE_SYMBOLIC_SPECS[task_name]),
            "fn_name": default_fn,
            "arg_name": arg_name,
        }
        assistant_json = json.dumps(target_obj)
        spec = parse_extracted_spec(assistant_json, ALL_CARTRIDGES)
        cart.parse_spec(json.dumps(spec.io_spec))
        return {
            "task_type": "pass1",
            "cartridge": "python_core",
            "messages": [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": rng.choice(phrasings)},
                {"role": "assistant", "content": assistant_json},
            ],
        }

    prob = code_gen.generate_problem(task_name=task_name, num_examples=rng.randint(3, 4))

    io_spec: list[list[Any]] = []
    has_empty = False
    for (inp_list,), out in prob.io_examples:
        if inp_list == []:
            has_empty = True
        io_spec.append([inp_list, out])

    if isinstance(prob.io_examples[0][1], list) and not has_empty:
        io_spec.append([[], []])
    rng.shuffle(io_spec)

    target_obj = {
        "cartridge": "python_core",
        "io_spec": io_spec,
        "fn_name": default_fn,
        "arg_name": arg_name,
    }
    assistant_json = json.dumps(target_obj)

    spec = parse_extracted_spec(assistant_json, ALL_CARTRIDGES)
    cart.parse_spec(json.dumps(spec.io_spec))

    return {
        "task_type": "pass1",
        "cartridge": "python_core",
        "messages": [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": rng.choice(phrasings)},
            {"role": "assistant", "content": assistant_json},
        ],
    }


def _make_python_algo_example(
    rng: random.Random,
    sys_prompt: str,
    algo_gen: AlgoProblemGenerator,
    cart: PythonAlgoCartridge,
) -> dict[str, Any]:
    task_name = rng.choice(list(_PY_ALGO_PROMPTS.keys()))
    fn_name, arg_names, phrasings = _PY_ALGO_PROMPTS[task_name]

    if task_name in _PY_ALGO_SYMBOLIC_SPECS and rng.random() < 0.85:
        target_obj: dict[str, Any] = {
            "cartridge": "python_algo",
            "spec": dict(_PY_ALGO_SYMBOLIC_SPECS[task_name]),
            "fn_name": fn_name,
            "arg_names": list(arg_names),
        }
        assistant_json = json.dumps(target_obj)
        spec = parse_extracted_spec(assistant_json, ALL_CARTRIDGES)
        cart.parse_spec(json.dumps(spec.io_spec))
        return {
            "task_type": "pass1",
            "cartridge": "python_algo",
            "messages": [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": rng.choice(phrasings)},
                {"role": "assistant", "content": assistant_json},
            ],
        }

    prob = algo_gen.generate_problem(task_name=task_name, rng=rng)
    io_spec = [
        {
            "inputs": [_json_safe_value(a) for a in args],
            "output": _json_safe_value(out),
        }
        for args, out in prob.io_examples
    ]
    target_obj = {
        "cartridge": "python_algo",
        "arg_types": list(prob.arg_types),
        "return_type": prob.return_type,
        "fn_name": fn_name,
        "arg_names": list(arg_names),
        "io_spec": io_spec,
    }
    assistant_json = json.dumps(target_obj)

    spec = parse_extracted_spec(assistant_json, ALL_CARTRIDGES)
    cart.parse_spec(
        json.dumps(
            {
                "io_examples": spec.io_spec,
                "arg_types": list(spec.arg_types),
                "return_type": spec.return_type,
            }
        )
    )

    return {
        "task_type": "pass1",
        "cartridge": "python_algo",
        "messages": [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": rng.choice(phrasings)},
            {"role": "assistant", "content": assistant_json},
        ],
    }


def _make_intel_8080_example(
    rng: random.Random,
    sys_prompt: str,
    cart: Intel8080Cartridge,
) -> dict[str, Any]:
    template = rng.choice(_I8080_TEMPLATES)
    phrasings = _I8080_PROMPTS.get(
        template.name, (f"Write Intel 8080 assembly for {template.name}.",)
    )

    if template.name in _I8080_SYMBOLIC_SPECS and rng.random() < 0.85:
        target_obj: dict[str, Any] = {
            "cartridge": "intel_8080",
            "spec": dict(_I8080_SYMBOLIC_SPECS[template.name]),
        }
        assistant_json = json.dumps(target_obj)
        spec = parse_extracted_spec(assistant_json, ALL_CARTRIDGES)
        cart.parse_spec(json.dumps(spec.io_spec))
        return {
            "task_type": "pass1",
            "cartridge": "intel_8080",
            "messages": [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": rng.choice(phrasings)},
                {"role": "assistant", "content": assistant_json},
            ],
        }

    num_pairs = rng.randint(3, 4)
    io_spec: list[list[dict[str, int]]] = []
    seen: set[tuple[tuple[str, int], ...]] = set()
    while len(io_spec) < num_pairs:
        in_map = {
            reg: (rng.randint(0, 1) if reg == "CY" else rng.randint(0, 255))
            for reg in template.input_regs
        }
        key = tuple(sorted(in_map.items()))
        if key in seen:
            continue
        seen.add(key)
        final_cpu = run_program(template.opcodes, CPUState.from_dict(in_map))
        out_map = {reg: final_cpu.get(reg) for reg in template.output_regs}
        io_spec.append([in_map, out_map])

    target_obj = {
        "cartridge": "intel_8080",
        "io_spec": io_spec,
    }
    assistant_json = json.dumps(target_obj)

    spec = parse_extracted_spec(assistant_json, ALL_CARTRIDGES)
    cart.parse_spec(json.dumps(spec.io_spec))

    return {
        "task_type": "pass1",
        "cartridge": "intel_8080",
        "messages": [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": rng.choice(phrasings)},
            {"role": "assistant", "content": assistant_json},
        ],
    }


def _make_atmega328p_example(
    rng: random.Random,
    sys_prompt: str,
    avr_gen: AvrProblemGenerator,
    cart: Atmega328pCartridge,
) -> dict[str, Any]:
    task_name = rng.choice(list(_AVR_DIRECTIVES_AND_PROMPTS.keys()))
    directives, phrasings = _AVR_DIRECTIVES_AND_PROMPTS[task_name]
    target_obj = {
        "cartridge": "atmega328p",
        "io_spec": {"directives": list(directives)},
    }
    assistant_json = json.dumps(target_obj)

    spec = parse_extracted_spec(assistant_json, ALL_CARTRIDGES)
    parsed = cart.parse_spec(json.dumps(spec.io_spec))
    # Confirm exact register byte parity with non-zero ground-truth constraints
    ref = avr_gen.generate_problem(task_name=task_name)
    parsed_map = {r: v for r, _m, v in parsed.constraints if v != 0}
    ref_map = {r: v for r, _m, v in ref.constraints if v != 0}
    if parsed_map != ref_map:
        raise RuntimeError(
            f"AVR directive mismatch for {task_name}: {parsed_map} != {ref_map}"
        )

    return {
        "task_type": "pass1",
        "cartridge": "atmega328p",
        "messages": [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": rng.choice(phrasings)},
            {"role": "assistant", "content": assistant_json},
        ],
    }


def _make_arduino_project_example(
    rng: random.Random,
    sys_prompt: str,
    ard_cart: ArduinoProjectCartridge,
) -> dict[str, Any]:
    """Generate a self-validated Turn 1/2/3, conflict, or reset arduino_project SFT row."""
    t1_led_state = ProjectState(
        board="arduino:avr:uno",
        occupied_pins=(("D13", "LED_OUT"),),
        globals_ast=("const int LED_PIN = 13;", "unsigned long lastBlinkMs = 0;", "bool ledState = false;"),
        setup_stmts=("pinMode(LED_PIN, OUTPUT);",),
        loop_stmts=("unsigned long nowMs = millis();\nif (nowMs - lastBlinkMs >= 500UL) { lastBlinkMs = nowMs; ledState = !ledState; digitalWrite(LED_PIN, ledState); }",),
        turn=1,
    )
    t2_dht_state = t1_led_state.next_state(
        includes=("DHT.h",),
        add_pins=(("D2", "DHT_DATA"),),
        add_globals=("const int DHT_PIN = 2;", "DHT dht(DHT_PIN, DHT22);"),
        add_setup=("dht.begin();", "Serial.begin(9600);"),
        add_loop=("float tempC = dht.readTemperature();",),
        turn=2,
    )
    t1_pwm_state = ProjectState(
        board="arduino:avr:uno",
        occupied_pins=(("D9", "LED_PWM"),),
        globals_ast=("const int LED_PWM_PIN = 9;",),
        setup_stmts=("pinMode(LED_PWM_PIN, OUTPUT);",),
        turn=1,
    )
    t2_pot_state = t1_pwm_state.next_state(
        add_pins=(("A0", "POT_ADC"),),
        add_globals=("const int POT_PIN = A0;",),
        add_setup=("Serial.begin(9600);",),
        add_loop=("int potRaw = analogRead(POT_PIN);",),
        turn=2,
    )

    scenarios: list[tuple[ProjectState | None, tuple[str, ...], dict[str, Any]]] = [
        # Turn 1: fresh Arduino sketches
        (
            None,
            (
                "Create an Arduino Uno sketch that blinks the LED on pin 13 non-blocking using millis().",
                "Write an Arduino .ino setup()/loop() sketch to blink D13 LED with millis() (no delay).",
                "Build a non-blocking Arduino Uno LED blinker on pin 13.",
            ),
            {
                "cartridge": "arduino_project",
                "io_spec": {
                    "board": "arduino:avr:uno",
                    "turn": 1,
                    "requirements": {
                        "roles": ["LED_OUT"],
                        "pin_assignments": {"D13": "LED_OUT"},
                        "loop_contains": ["millis()"],
                        "nonblocking": True,
                    },
                    "pin_overrides": {"LED_OUT": "D13"},
                    "features": ["LED", "BLINK_NONBLOCKING"],
                },
            },
        ),
        (
            None,
            (
                "Create an Arduino Uno sketch with a push button using INPUT_PULLUP that controls an LED and opens Serial.",
                "Write an Arduino .ino sketch connecting an INPUT_PULLUP button to an LED with Serial.begin(9600).",
            ),
            {
                "cartridge": "arduino_project",
                "io_spec": {
                    "board": "arduino:avr:uno",
                    "turn": 1,
                    "requirements": {
                        "roles": ["LED_OUT", "BUTTON_IN"],
                        "setup_contains": ["Serial.begin(9600);", "INPUT_PULLUP"],
                        "loop_contains": ["digitalRead(BUTTON_PIN)"],
                    },
                    "features": ["LED", "BUTTON", "SERIAL"],
                },
            },
        ),
        (
            None,
            (
                "Create an Arduino Uno sketch for a PWM LED on pin 9.",
                "Set up a dimmable LED on Arduino pin D9 in setup()/loop().",
            ),
            {
                "cartridge": "arduino_project",
                "io_spec": {
                    "board": "arduino:avr:uno",
                    "turn": 1,
                    "requirements": {"roles": ["LED_PWM"], "pin_assignments": {"D9": "LED_PWM"}},
                    "pin_overrides": {"LED_PWM": "D9"},
                    "features": ["PWM_LED"],
                },
            },
        ),
        # Turn 2: follow-up delta edits with [SESSION ...] header
        (
            t1_led_state,
            (
                "now add a DHT22 sensor on pin 2 and initialize Serial.",
                "Add a DHT22 using DHT.h on D2 and start Serial logging while keeping the LED on D13.",
                "extend this sketch with a DHT22 temperature sensor on D2 and Serial.",
            ),
            {
                "cartridge": "arduino_project",
                "io_spec": {
                    "board": "arduino:avr:uno",
                    "turn": 2,
                    "requirements": {
                        "includes": ["DHT.h"],
                        "roles": ["LED_OUT", "DHT_DATA"],
                        "preserve_pins": [["D13", "LED_OUT"]],
                        "pin_assignments": {"D2": "DHT_DATA"},
                        "setup_contains": ["dht.begin();", "Serial.begin(9600);"],
                        "loop_contains": ["dht.readTemperature()"],
                        "nonblocking": True,
                    },
                    "pin_overrides": {"DHT_DATA": "D2"},
                    "dht_type": "DHT22",
                    "features": ["LED", "BLINK_NONBLOCKING", "DHT", "SERIAL"],
                },
            },
        ),
        (
            t1_led_state,
            (
                "now add an HC-SR04 ultrasonic sensor and a servo using Servo.h.",
                "Add an ultrasonic range sensor and servo motor, keeping the D13 LED intact.",
            ),
            {
                "cartridge": "arduino_project",
                "io_spec": {
                    "board": "arduino:avr:uno",
                    "turn": 2,
                    "requirements": {
                        "includes": ["Servo.h"],
                        "roles": ["LED_OUT", "US_TRIG", "US_ECHO", "SERVO_PWM"],
                        "preserve_pins": [["D13", "LED_OUT"]],
                        "loop_contains": ["pulseIn(", "servo.write("],
                    },
                    "features": ["LED", "ULTRASONIC", "SERVO", "LINK_MAP"],
                },
            },
        ),
        (
            t1_pwm_state,
            (
                "now add a potentiometer on A0 and start Serial.",
                "Add an analog potentiometer on pin A0 and enable Serial.begin(9600).",
            ),
            {
                "cartridge": "arduino_project",
                "io_spec": {
                    "board": "arduino:avr:uno",
                    "turn": 2,
                    "requirements": {
                        "roles": ["LED_PWM", "POT_ADC"],
                        "preserve_pins": [["D9", "LED_PWM"]],
                        "setup_contains": ["Serial.begin(9600);"],
                        "loop_contains": ["analogRead(POT_PIN);"],
                    },
                    "pin_overrides": {"POT_ADC": "A0"},
                    "features": ["PWM_LED", "POT", "SERIAL"],
                },
            },
        ),
        # Turn 3: pronoun / wiring follow-ups
        (
            t2_dht_state,
            (
                "now wire the dht22 temperature reading to turn the led on above 28C and log to serial.",
                "wire it to the led so it turns on when tempC >= 28 and print readings over Serial.",
                "link the sensor threshold to the D13 LED and add Serial.println.",
            ),
            {
                "cartridge": "arduino_project",
                "io_spec": {
                    "board": "arduino:avr:uno",
                    "turn": 3,
                    "requirements": {
                        "includes": ["DHT.h"],
                        "roles": ["LED_OUT", "DHT_DATA"],
                        "preserve_pins": [["D13", "LED_OUT"], ["D2", "DHT_DATA"]],
                        "loop_contains": ["// sensor threshold -> LED", "Serial.println(tempC);"],
                        "nonblocking": True,
                    },
                    "features": ["LED", "DHT", "SERIAL", "LINK_THRESHOLD"],
                },
            },
        ),
        (
            t2_pot_state,
            (
                "map it to the pwm led brightness and log the value to serial.",
                "wire the potentiometer to control the D9 PWM LED and print potRaw.",
            ),
            {
                "cartridge": "arduino_project",
                "io_spec": {
                    "board": "arduino:avr:uno",
                    "turn": 3,
                    "requirements": {
                        "roles": ["LED_PWM", "POT_ADC"],
                        "preserve_pins": [["D9", "LED_PWM"], ["A0", "POT_ADC"]],
                        "loop_contains": ["analogWrite(LED_PWM_PIN, pwmVal);", "Serial.println(potRaw);"],
                    },
                    "features": ["PWM_LED", "POT", "SERIAL", "LINK_MAP"],
                },
            },
        ),
        # Pin-conflict prompt: faithfully emit conflicting pin so verifier reports it
        (
            t1_led_state,
            (
                "add a DHT22 sensor on pin 13.",
                "put the DHT22 data line on D13.",
            ),
            {
                "cartridge": "arduino_project",
                "io_spec": {
                    "board": "arduino:avr:uno",
                    "turn": 2,
                    "requirements": {
                        "includes": ["DHT.h"],
                        "roles": ["LED_OUT", "DHT_DATA"],
                        "pin_assignments": {"D13": "DHT_DATA"},
                    },
                    "pin_overrides": {"DHT_DATA": "D13"},
                    "dht_type": "DHT22",
                    "features": ["DHT"],
                },
            },
        ),
        # Reset project prompt
        (
            t2_dht_state,
            (
                "start over with a new Arduino project.",
                "reset the circuit and start fresh on Arduino Uno.",
                "clear the current project so we can start a fresh Arduino sketch.",
            ),
            {
                "cartridge": "arduino_project",
                "reset_project": True,
                "io_spec": {
                    "board": "arduino:avr:uno",
                    "turn": 1,
                    "requirements": {},
                    "features": [],
                },
            },
        ),
    ]

    proj_state, phrasings, target_obj = rng.choice(scenarios)
    prompt = rng.choice(phrasings)
    user_content = f"{format_session_context(proj_state)}\nUser: {prompt}" if proj_state is not None else prompt
    assistant_json = json.dumps(target_obj)

    # Strict self-validation against both bridge and cartridge parsers
    extracted = parse_extracted_spec(assistant_json, ALL_CARTRIDGES)
    ard_cart.parse_spec(json.dumps(extracted.io_spec))

    return {
        "task_type": "pass1",
        "cartridge": "arduino_project",
        "messages": [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": user_content},
            {"role": "assistant", "content": assistant_json},
        ],
    }


def _make_oos_example(rng: random.Random, sys_prompt: str) -> dict[str, Any]:
    prompt, reason = rng.choice(_OOS_PROMPTS)
    target_obj = {"cartridge": "none", "reason": reason}
    assistant_json = json.dumps(target_obj)
    parse_extracted_spec(assistant_json, ALL_CARTRIDGES)
    return {
        "task_type": "pass1",
        "cartridge": "none",
        "messages": [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": assistant_json},
        ],
    }


def _make_pass3_example(rng: random.Random) -> dict[str, Any]:
    samples: list[tuple[str, ExtractedSpec, SolveReport, float, str]] = [
        (
            "Filter even numbers from a list.",
            ExtractedSpec("python_core", [], fn_name="filter_even", arg_name="nums"),
            SolveReport(
                True,
                "def filter_even(nums):\n    results = []\n    for item in nums:\n        if item % 2 == 0:\n            results.append(item)\n    return results",
                4,
                4,
                42,
                180.5,
            ),
            0.4,
            "Verified `filter_even(nums)` passed all 4/4 I/O pairs in 42 MCTS simulations (180.5 ms). It iterates over `nums` and appends each integer divisible by 2 into `results`.",
        ),
        (
            "Find two indices adding up to target.",
            ExtractedSpec("python_algo", [], fn_name="two_sum", arg_names=("nums", "target")),
            SolveReport(
                True,
                "def two_sum(nums, target):\n    for i in range(len(nums)):\n        for j in range(i + 1, len(nums)):\n            if nums[i] + nums[j] == target:\n                return [i, j]\n    return []",
                4,
                4,
                13,
                420.0,
            ),
            12.5,
            "Verified `two_sum(nums, target)` passed all 4/4 I/O pairs in 13 MCTS simulations (420.0 ms). It checks all index pairs `(i, j)` with `j > i` and returns `[i, j]` on the first match, or `[]` if none exists.",
        ),
        (
            "Compute two's complement of register A in Intel 8080.",
            ExtractedSpec("intel_8080", []),
            SolveReport(True, "CMA\nINR A\nHLT\n; 16 T-states", 3, 3, 4, 85.2),
            11.0,
            "Verified the Intel 8080 routine passed all 3/3 register specs in 4 MCTS simulations (85.2 ms) using 16 T-states. `CMA` inverts all bits of `A` and `INR A` adds 1 to form the 8-bit two's complement before halting.",
        ),
        (
            "Configure ATmega328P for 100 kHz I2C and ADC channel 0.",
            ExtractedSpec("atmega328p", {}),
            SolveReport(
                True,
                "#include <avr/io.h>\n\nvoid avr_init(void) {\n    TWBR = 72;\n    TWCR |= (1 << TWEN);\n    ADMUX |= (1 << REFS0);\n    ADMUX = (ADMUX & 0xF0) | 0;\n    ADCSRA |= (1 << ADEN);\n    ADCSRA |= (1 << ADPS2) | (1 << ADPS1) | (1 << ADPS0);\n}",
                4,
                4,
                7,
                130.0,
            ),
            14.2,
            "Verified `avr_init()` passed all 4/4 ATmega328P register constraints in 7 MCTS simulations (130.0 ms) with zero pin conflicts. It configures 100 kHz TWI (`TWBR = 72`, `TWEN`) alongside 10-bit ADC channel 0 using AVcc and a /128 prescaler.",
        ),
        (
            "Synthesize an unsolvable custom task.",
            ExtractedSpec("python_algo", []),
            SolveReport(
                False, None, 0, 4, 256, 4120.0, "No verified program found within the search budget"
            ),
            15.0,
            "Verification failed (0/4 I/O pairs passed after 256 MCTS simulations). Quintessa did not find a verified implementation within the allocated search budget.",
        ),
    ]
    user_p, spec, rep, swap_ms, narration = rng.choice(samples)
    msgs = build_narration_prompt(user_p, spec, rep, swap_ms)
    return {
        "task_type": "pass3",
        "cartridge": spec.cartridge,
        "messages": msgs + [{"role": "assistant", "content": narration}],
    }


def generate_translator_dataset(
    num_per_cartridge: int = 1000,
    num_oos: int = 400,
    num_pass3: int = 400,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Build a verified, shuffled SFT dataset covering all 5 cartridges + OOS + Pass 3."""
    rng = random.Random(seed)
    sys_prompt = build_compact_extraction_system_prompt(ALL_CARTRIDGES)

    py_core_cart = PythonCoreCartridge()
    py_algo_cart = PythonAlgoCartridge()
    i8080_cart = Intel8080Cartridge()
    avr_cart = Atmega328pCartridge()
    ard_cart = ArduinoProjectCartridge()

    code_gen = CodeProblemGenerator(seed=seed)
    algo_gen = AlgoProblemGenerator(seed=seed + 1, randomize_io=True)
    avr_gen = AvrProblemGenerator(seed=seed + 2)

    rows: list[dict[str, Any]] = []
    for _ in range(num_per_cartridge):
        rows.append(_make_python_core_example(rng, sys_prompt, code_gen, py_core_cart))
        rows.append(_make_python_algo_example(rng, sys_prompt, algo_gen, py_algo_cart))
        rows.append(_make_intel_8080_example(rng, sys_prompt, i8080_cart))
        rows.append(_make_atmega328p_example(rng, sys_prompt, avr_gen, avr_cart))
        rows.append(_make_arduino_project_example(rng, sys_prompt, ard_cart))
    for _ in range(num_oos):
        rows.append(_make_oos_example(rng, sys_prompt))
    for _ in range(num_pass3):
        rows.append(_make_pass3_example(rng))

    rng.shuffle(rows)
    return rows


def write_jsonl(rows: Sequence[dict[str, Any]], path: str | Path) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    return out


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Generate Quintessa Translator SFT JSONL dataset")
    p.add_argument("--train-out", type=Path, default=Path("data/translator_sft_train.jsonl"))
    p.add_argument("--val-out", type=Path, default=Path("data/translator_sft_val.jsonl"))
    p.add_argument("--num-per-cartridge", type=int, default=1000)
    p.add_argument("--num-oos", type=int, default=400)
    p.add_argument("--num-pass3", type=int, default=400)
    p.add_argument("--val-fraction", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    rows = generate_translator_dataset(
        num_per_cartridge=args.num_per_cartridge,
        num_oos=args.num_oos,
        num_pass3=args.num_pass3,
        seed=args.seed,
    )
    n_val = max(1, int(len(rows) * args.val_fraction))
    val_rows = rows[:n_val]
    train_rows = rows[n_val:]
    write_jsonl(train_rows, args.train_out)
    write_jsonl(val_rows, args.val_out)
    print(
        f"Generated {len(rows)} verified translator SFT examples "
        f"(train={len(train_rows)} -> {args.train_out}, val={len(val_rows)} -> {args.val_out})"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
