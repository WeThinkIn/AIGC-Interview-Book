class Solution:
    def circularArrayLoop(self, nums):
        n = len(nums)
        for start in range(n):
            if not nums[start]:
                continue
            sign = nums[start]

            def step(i):
                if i < 0 or nums[i] * sign <= 0:
                    return -1
                j = (i + nums[i]) % n
                return j if j != i else -1

            slow = fast = start
            while True:
                slow = step(slow)
                fast = step(step(fast))
                if slow < 0 or fast < 0:
                    break
                if slow == fast:
                    return True
            i = start
            while nums[i] * sign > 0:
                j = (i + nums[i]) % n
                nums[i] = 0
                i = j
        return False
