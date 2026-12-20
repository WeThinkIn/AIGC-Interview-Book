class Solution:
    def addOperators(self, num, target):
        answer = []

        def search(i, expr, total, term):
            if i == len(num):
                if total == target:
                    answer.append(expr)
                return
            x = 0
            for j in range(i, len(num)):
                if j > i and num[i] == "0":
                    break
                x = x * 10 + ord(num[j]) - 48
                digits = num[i : j + 1]
                if i == 0:
                    search(j + 1, digits, x, x)
                else:
                    search(j + 1, expr + "+" + digits, total + x, x)
                    search(j + 1, expr + "-" + digits, total - x, -x)
                    search(
                        j + 1, expr + "*" + digits, total - term + term * x, term * x
                    )

        search(0, "", 0, 0)
        return answer
