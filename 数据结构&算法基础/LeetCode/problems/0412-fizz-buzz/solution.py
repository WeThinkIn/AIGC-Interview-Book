class Solution:
    def fizzBuzz(self, n):
        out = []
        for i in range(1, n + 1):
            name = ""
            if i % 3 == 0:
                name = "Fizz"
            if i % 5 == 0:
                name += "Buzz"
            out.append(name or str(i))
        return out
