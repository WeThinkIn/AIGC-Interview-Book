class Solution:
    def splitIntoFibonacci(self, num):
        n = len(num)
        limit = (1 << 31) - 1
        for i in range(1, min(n - 1, 11)):
            if i > 1 and num[0] == "0":
                break
            a = int(num[:i])
            if a > limit:
                break
            for j in range(i + 1, min(n, i + 11)):
                if j > i + 1 and num[i] == "0":
                    break
                b = int(num[i:j])
                if b > limit:
                    break
                seq = [a, b]
                pos = j
                while pos < n:
                    x = seq[-1] + seq[-2]
                    if x > limit:
                        break
                    part = str(x)
                    if not num.startswith(part, pos):
                        break
                    pos += len(part)
                    seq.append(x)
                if pos == n:
                    return seq
        return []
