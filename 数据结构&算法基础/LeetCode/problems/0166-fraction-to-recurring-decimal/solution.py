class Solution:
    def fractionToDecimal(self, numerator, denominator):
        sign = "-" if numerator * denominator < 0 else ""
        d = abs(denominator)
        whole, rest = divmod(abs(numerator), d)
        head = sign + str(whole)
        if not rest:
            return head
        seen, digits = {}, []
        while rest and rest not in seen:
            seen[rest] = len(digits)
            digit, rest = divmod(rest * 10, d)
            digits.append(str(digit))
        if rest:
            digits.insert(seen[rest], "(")
            digits.append(")")
        return head + "." + "".join(digits)
