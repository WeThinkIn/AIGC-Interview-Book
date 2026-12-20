class Solution:
    def multiply(self, num1: str, num2: str) -> str:
        if num1 == "0" or num2 == "0":
            return "0"

        def digits(text):
            blocks, value, factor = [], 0, 1
            for ch in reversed(text):
                value += (ord(ch) - 48) * factor
                factor *= 10
                if factor == 10000:
                    blocks.append(value)
                    value, factor = 0, 1
            if factor != 1:
                blocks.append(value)
            return blocks

        a, b = digits(num1), digits(num2)
        result = [0] * (len(a) + len(b))
        for i, x in enumerate(a):
            carry = 0
            for j, y in enumerate(b):
                carry, result[i + j] = divmod(result[i + j] + x * y + carry, 10000)
            result[i + len(b)] = carry
        if not result[-1]:
            result.pop()
        return str(result[-1]) + "".join(f"{x:04d}" for x in reversed(result[:-1]))
