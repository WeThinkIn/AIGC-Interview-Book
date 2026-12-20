class Solution:
    def addOperators(self, num, target):
        n = len(num)
        choices = []
        for i in range(n):
            end = i + 1 if num[i] == "0" else n
            choices.append(
                [(j, int(num[i:j]), num[i:j]) for j in range(i + 1, end + 1)]
            )
        suffix = [int(num[i:]) for i in range(n)]
        ans = []

        def dfs(i, base, last, text):
            rest = suffix[i]
            if abs(target - base) > abs(last) + max(1, abs(last)) * rest:
                return
            for j, x, digits in choices[i]:
                v = base + last
                if j == n:
                    if v + x == target:
                        ans.append(text + "+" + digits)
                    if v - x == target:
                        ans.append(text + "-" + digits)
                    if base + last * x == target:
                        ans.append(text + "*" + digits)
                else:
                    dfs(j, v, x, text + "+" + digits)
                    dfs(j, v, -x, text + "-" + digits)
                    dfs(j, base, last * x, text + "*" + digits)

        for i, x, digits in choices[0]:
            if i < n:
                dfs(i, 0, x, digits)
            elif x == target:
                ans.append(digits)
        return ans
