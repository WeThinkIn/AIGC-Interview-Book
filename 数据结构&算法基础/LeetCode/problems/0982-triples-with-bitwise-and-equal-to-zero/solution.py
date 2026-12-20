class Solution:
    def countTriplets(self, nums):
        bits = max(nums).bit_length()
        size = 1 << bits
        count = [0] * size
        for x in nums:
            count[x] += 1
        step = 1
        while step < size:
            for start in range(0, size, 2 * step):
                for i in range(start, start + step):
                    count[i] += count[i + step]
            step *= 2
        answer = 0
        for mask, c in enumerate(count):
            if mask.bit_count() % 2:
                answer -= c**3
            else:
                answer += c**3
        return answer
