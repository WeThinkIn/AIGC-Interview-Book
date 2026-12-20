class Solution:
    def numberToWords(self, num):
        if num == 0:
            return "Zero"
        small = "Zero One Two Three Four Five Six Seven Eight Nine Ten Eleven Twelve Thirteen Fourteen Fifteen Sixteen Seventeen Eighteen Nineteen".split()
        tens = [
            "",
            "",
        ] + "Twenty Thirty Forty Fifty Sixty Seventy Eighty Ninety".split()
        ans = []
        for div, label in (
            (10**9, "Billion"),
            (10**6, "Million"),
            (1000, "Thousand"),
            (1, ""),
        ):
            group, num = divmod(num, div)
            if group == 0:
                continue
            hundreds, rem = divmod(group, 100)
            if hundreds:
                ans.extend((small[hundreds], "Hundred"))
            if rem >= 20:
                ans.append(tens[rem // 10])
                rem %= 10
            if rem:
                ans.append(small[rem])
            if label:
                ans.append(label)
        return " ".join(ans)
