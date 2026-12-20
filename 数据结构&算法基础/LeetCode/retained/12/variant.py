class Solution:
    def intToRoman(self, num: int) -> str:
        out = []
        for value, symbol in (
            (1000, "M"),
            (900, "CM"),
            (500, "D"),
            (400, "CD"),
            (100, "C"),
            (90, "XC"),
            (50, "L"),
            (40, "XL"),
            (10, "X"),
            (9, "IX"),
            (5, "V"),
            (4, "IV"),
            (1, "I"),
        ):
            if num >= value:
                count, num = divmod(num, value)
                out.append(symbol * count)
                if not num:
                    break
        return "".join(out)
