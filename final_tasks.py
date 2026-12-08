"""Fresh holdout fixed after the first unsuccessful batch, before batch two."""
from tasks import code_task, reasoning

FINAL_TASKS = [
    code_task("product_except_self", "(xs) returning a list where element i is the product of every input element except xs[i]; handle zeros; no division",
              [[[[1, 2, 3, 4]], [24, 12, 8, 6]], [[[0, 2, 3]], [6, 0, 0]],
               [[[0, 0, 2]], [0, 0, 0]], [[[7]], [1]]], "validation"),
    code_task("first_unique", "(s) returning the index of the first character occurring exactly once, or -1",
              [[["leetcode"], 0], [["aabbc"], 4], [["aabb"], -1], [[""], -1]], "validation"),
    code_task("palindrome", "(s) returning whether s is a palindrome, ignoring non-alphanumeric characters and case",
              [[["A man, a plan, a canal: Panama"], True], [["race a car"], False],
               [[""], True], [["0P"], False]], "validation"),
    code_task("count_runs", "(s) returning a list of [character, count] for consecutive equal-character runs, preserving order",
              [[["aaabbca"], [["a", 3], ["b", 2], ["c", 1], ["a", 1]]], [[""], []],
               [["x"], [["x", 1]]]], "validation"),
    code_task("missing_number", "(xs) where xs contains distinct integers from 0 through len(xs) except one; return the missing integer",
              [[[[3, 0, 1]], 2], [[[]], 0], [[[0]], 1], [[[1]], 0]], "validation"),
    code_task("coin_change", "(coins, amount) returning the fewest coins needed to make nonnegative amount, with unlimited positive-denomination coins, or -1 if impossible",
              [[[[1, 2, 5], 11], 3], [[[2], 3], -1], [[[2], 0], 0],
               [[[1, 3, 4], 6], 2]], "validation"),
    reasoning("ru_fraction", "От верёвки длиной 18 метров отрезали треть. Сколько метров осталось?", 12, "validation"),
    reasoning("handshakes", "Six people each shake hands once with every other person. How many handshakes occur?", 15, "validation"),
    reasoning("ru_linear", "Реши уравнение: 3*x + 7 = 34. Чему равен x?", 9, "validation"),
    reasoning("snail", "A snail climbs 3 meters each day and slips 2 meters each night. Starting at the bottom of a 10-meter pole, on which day does it first reach the top?", 8, "validation"),
]
