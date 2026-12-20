class Solution:
    def restoreIpAddresses(self, s: str) -> list[str]:
        result, pieces = [], []
        n = len(s)

        def visit(i, slots):
            if not slots <= n - i <= 3 * slots:
                return
            if not slots:
                result.append(".".join(pieces))
                return
            for end in range(i + 1, min(i + 3, n) + 1):
                part = s[i:end]
                if len(part) == 3 and part > "255":
                    break
                pieces.append(part)
                visit(end, slots - 1)
                pieces.pop()
                if s[i] == "0":
                    break

        visit(0, 4)
        return result
