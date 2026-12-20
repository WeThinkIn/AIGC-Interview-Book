class Solution:
    def countBalls(self, lowLimit, highLimit):
        def prefix(n):
            freq = [0] * 55
            base = 0
            counts = [1]
            for d in range(len(str(n))):
                digit = n % 10
                n //= 10
                base = sum(map(int, str(n)))
                for i in range(digit):
                    for j, c in enumerate(counts):
                        freq[base + i + j] += c
                new = [0] * (len(counts) + 9)
                for j, c in enumerate(counts):
                    for i in range(10):
                        new[i + j] += c
                counts = new
            return freq

        return max(x - y for x, y in zip(prefix(highLimit + 1), prefix(lowLimit)))
