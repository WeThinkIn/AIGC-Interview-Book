class Solution:
    def findIntegers(self, n):
        width = n.bit_length()
        ways = [1, 2]
        for _ in range(2, width):
            ways.append(ways[-1] + ways[-2])
        answer = 0
        prev = 0
        for i in range(width - 1, -1, -1):
            if n & (1 << i):
                answer += ways[i]
                if prev:
                    return answer
                prev = 1
            else:
                prev = 0
        return answer + 1
