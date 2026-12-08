"""Fixed calibration and unseen validation tasks, defined before weight search."""


def code_task(name, description, cases, split):
    return {"id": name, "kind": "code", "split": split, "function": name,
            "prompt": f"Write Python function {name}{description}. "
            "Use only Python built-ins, no imports. Return only the function code.",
            "cases": cases}


def reasoning(name, prompt, answer, split):
    return {"id": name, "kind": "reasoning", "split": split,
            "prompt": prompt + " Answer with only the integer.", "answer": answer}


TASKS = [
    code_task("balanced", "(s) checking properly nested (), [] and {}; ignore other characters",
              [[["([]){}"], True], [["([)]"], False], [[""], True], [["a(b)c"], True],
               [["]"], False], [["(("], False]], "calibration"),
    code_task("dedup", "(xs) removing duplicates while preserving their first occurrence order",
              [[[[3, 1, 3, 2, 1]], [3, 1, 2]], [[[]], []], [[[0, 0]], [0]]], "calibration"),
    code_task("binary_search", "(xs, target) returning the target's index in a sorted list or -1",
              [[[[1, 3, 7, 9], 7], 2], [[[], 1], -1], [[[2], 2], 0], [[[1, 3], 2], -1]], "calibration"),
    code_task("max_subarray", "(xs) returning the maximum sum of a nonempty contiguous subarray; xs is nonempty",
              [[[[-2, 1, -3, 4, -1, 2, 1, -5, 4]], 6], [[[-5, -2, -8]], -2], [[[3]], 3]], "calibration"),
    code_task("merge_intervals", "(intervals) merging overlapping closed intervals; return sorted lists [start, end]",
              [[[[[1, 3], [2, 6], [8, 10]]], [[1, 6], [8, 10]]], [[[]], []],
               [[[[4, 5], [1, 4]]], [[1, 5]]]], "calibration"),
    code_task("gcd", "(a, b) returning the nonnegative greatest common divisor of two integers, including zero",
              [[[54, 24], 6], [[0, 7], 7], [[-12, 8], 4], [[0, 0], 0]], "calibration"),
    reasoning("machines", "5 machines make 5 parts in 5 minutes. How many minutes do 100 machines need to make 100 parts?", 5, "calibration"),
    reasoning("bat_ball", "A bat and ball cost 110 cents total. The bat costs 100 cents more than the ball. What is the ball price in cents?", 5, "calibration"),
    reasoning("remainder", "What is the smallest positive integer n for which n modulo 3 is 2 and n modulo 5 is 4?", 14, "calibration"),
    reasoning("ru_work", "Три одинаковых насоса заполняют бак за 12 часов. За сколько часов заполнят его два таких насоса?", 18, "calibration"),
    code_task("two_sum", "(xs, target) returning indices [i,j] with i<j and xs[i]+xs[j]==target, or [] if no pair exists; each test has at most one pair",
              [[[[2, 7, 11, 15], 9], [0, 1]], [[[3, 3], 6], [0, 1]], [[[1, 2], 9], []]], "validation"),
    code_task("longest_unique", "(s) returning the length of the longest substring containing no repeated characters",
              [[["abcabcbb"], 3], [["bbbbb"], 1], [[""], 0], [["abba"], 2], [["pwwkew"], 3]], "validation"),
    code_task("rotate", "(xs, k) returning a new list rotated right by nonnegative k places; handle empty lists",
              [[[[1, 2, 3, 4], 1], [4, 1, 2, 3]], [[[], 5], []], [[[1, 2], 4], [1, 2]]], "validation"),
    code_task("lower_bound", "(xs, target) returning the first index i with xs[i]>=target in a sorted list, or len(xs) if absent",
              [[[[1, 2, 2, 4], 2], 1], [[[], 1], 0], [[[1, 2], 3], 2], [[[2, 3], 1], 0]], "validation"),
    code_task("transpose", "(matrix) returning the transpose of a rectangular list of lists; [] becomes []",
              [[[[[1, 2, 3], [4, 5, 6]]], [[1, 4], [2, 5], [3, 6]]], [[[]], []], [[[[1]]], [[1]]]], "validation"),
    code_task("flatten", "(xs) returning a flat list of all non-list elements of arbitrarily nested lists, in order",
              [[[[1, [2, [3]], [], 4]], [1, 2, 3, 4]], [[[]], []], [[[[[]]]], []]], "validation"),
    reasoning("ru_discount", "Цена 200 рублей. Её сначала повысили на 20%, затем снизили на 20%. Какова итоговая цена в рублях?", 192, "validation"),
    reasoning("age", "A father is 36 and his son is 6. In how many years will the father be three times the son's age?", 9, "validation"),
    reasoning("pigeonhole", "A drawer contains 10 red and 10 blue socks. How many socks must you draw without looking to guarantee a same-color pair?", 3, "validation"),
    reasoning("ru_sequence", "Найди следующее число: 2, 6, 12, 20, 30, ...", 42, "validation"),
]
