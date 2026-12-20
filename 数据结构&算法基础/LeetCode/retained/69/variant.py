class Solution:
    def mySqrt(self, x: int) -> int:
        answer = 0
        for i in range((x.bit_length() - 1) // 2, -1, -1):
            trial = answer | (1 << i)
            if trial * trial <= x:
                answer = trial
        return answer
