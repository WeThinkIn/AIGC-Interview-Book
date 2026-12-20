class Solution:
    def romanToInt(self, s: str) -> int:
        values = {"I": 1, "V": 5, "X": 10, "L": 50, "C": 100, "D": 500, "M": 1000}
        total = sum(map(values.__getitem__, s))
        return (
            total
            - 2 * (s.count("IV") + s.count("IX"))
            - 20 * (s.count("XL") + s.count("XC"))
            - 200 * (s.count("CD") + s.count("CM"))
        )
