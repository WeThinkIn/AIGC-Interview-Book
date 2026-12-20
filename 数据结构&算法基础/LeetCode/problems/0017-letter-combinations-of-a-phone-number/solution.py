class Solution:
    def letterCombinations(self, digits: str):
        if not digits:
            return []
        groups = ("", "", "abc", "def", "ghi", "jkl", "mno", "pqrs", "tuv", "wxyz")
        result = [""]
        for digit in digits:
            letters = groups[int(digit)]
            result = [prefix + ch for prefix in result for ch in letters]
        return result
