class Solution:
    def calculateTax(self, brackets, income):
        tax = last = 0
        for high, rate in brackets:
            tax += (min(income, high) - last) * rate
            if high >= income:
                break
            last = high
        return tax / 100
