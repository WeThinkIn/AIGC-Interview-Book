class Solution:
    def fractionToDecimal(self, numerator, denominator):
        if numerator == 0:
            return "0"
        sign = "-" if (numerator < 0) != (denominator < 0) else ""
        base = abs(denominator)
        integer, r = divmod(abs(numerator), base)
        out = [sign, str(integer)]
        if r:
            out.append(".")
        positions = {}
        while r:
            if r in positions:
                out.insert(positions[r], "(")
                out.append(")")
                break
            positions[r] = len(out)
            q, r = divmod(10 * r, base)
            out.append("0123456789"[q])
        return "".join(out)
