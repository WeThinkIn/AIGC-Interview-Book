class Solution:
    def fizzBuzz(self, n):
        pattern = (
            "FizzBuzz",
            "",
            "",
            "Fizz",
            "",
            "Buzz",
            "Fizz",
            "",
            "",
            "Fizz",
            "Buzz",
            "",
            "Fizz",
            "",
            "",
        )
        return [pattern[i % 15] or str(i) for i in range(1, n + 1)]
