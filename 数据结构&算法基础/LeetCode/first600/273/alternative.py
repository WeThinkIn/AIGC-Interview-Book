class Solution:
    def numberToWords(self, num):
        small = (
            "Zero",
            "One",
            "Two",
            "Three",
            "Four",
            "Five",
            "Six",
            "Seven",
            "Eight",
            "Nine",
            "Ten",
            "Eleven",
            "Twelve",
            "Thirteen",
            "Fourteen",
            "Fifteen",
            "Sixteen",
            "Seventeen",
            "Eighteen",
            "Nineteen",
        )
        tens = (
            "",
            "",
            "Twenty",
            "Thirty",
            "Forty",
            "Fifty",
            "Sixty",
            "Seventy",
            "Eighty",
            "Ninety",
        )

        def spell(x):
            if x < 20:
                return small[x]
            if x < 100:
                d, r = divmod(x, 10)
                return tens[d] + (" " + small[r] if r else "")
            if x < 1000:
                base, tag = 100, " Hundred"
            elif x < 10**6:
                base, tag = 1000, " Thousand"
            elif x < 10**9:
                base, tag = 10**6, " Million"
            else:
                base, tag = 10**9, " Billion"
            q, r = divmod(x, base)
            return spell(q) + tag + (" " + spell(r) if r else "")

        return spell(num)
