# 16. 最接近的三数之和

[返回保留目录](../README.md) · [原有版本与官网成绩](../../first600/16/README.md) · [源码](variant.py) · [本地记录](verification.json)

## 固定最大的数，从两端逼近剩余目标

固定最右元素后，在它前面的有序部分寻找最接近目标差值的一对。若和偏小，当前左端与其他可选右端相配也不可能更好；和偏大时同理。相同的最大数只取最靠右的位置。时间 O(n²)，Python 排序最坏需要 O(n) 辅助空间。

该 Python 3 版本已通过 2 组公开样例和 100 组补充测试。它在本次题单缩小前完成，未提交官网，不参与官网成绩排序。

```python
class Solution:
    def threeSumClosest(self, nums: list[int], target: int) -> int:
        nums.sort()
        best = nums[0] + nums[1] + nums[2]
        gap = abs(target - best)
        for k in range(len(nums) - 1, 1, -1):
            if k + 1 < len(nums) and nums[k] == nums[k + 1]:
                continue
            x = nums[k]
            if x + nums[k - 1] + nums[k - 2] <= target:
                val = x + nums[k - 1] + nums[k - 2]
                return val if target - val < gap else best
            if x + nums[0] + nums[1] >= target:
                val = x + nums[0] + nums[1]
                if val - target < gap:
                    best, gap = val, val - target
                continue
            goal = target - x
            i, j = 0, k - 1
            while i < j:
                diff = nums[i] + nums[j] - goal
                if diff == 0:
                    return target
                if abs(diff) < gap:
                    best, gap = target + diff, abs(diff)
                if diff < 0:
                    i += 1
                else:
                    j -= 1
        return best
```
