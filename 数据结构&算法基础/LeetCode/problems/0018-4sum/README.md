# 18. 四数之和

[力扣中国站原题](https://leetcode.cn/problems/4sum/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0001-0100.md)

[本题判题记录](https://leetcode.cn/problems/4sum/submissions/764033472/)已核对 295/295 个用例。运行时间 11 ms，击败 **99.72%**，内存 19.2 MB，击败 41.69%。 [查看同语言对比](../../官方判题.md)

找出所有和为目标的四元组，要求下标互异且按数值组合去重。

## 固定两项，用双指针找剩余二元组

排序后依次选定第一项和第二项，剩余区间内用双指针求和。每层跳过同级重复值，并利用能取到的最小和与最大和排除不可能区间。

## 为什么成立

指针往右移动只会增大或保持左值，往左移动只会减小或保持右值。命中后，同一端点对应的另一端数值已经唯一确定，所以能同时越过重复段。

## Python 3 实现

```python
class Solution:
    def fourSum(self, nums: list[int], target: int) -> list[list[int]]:
        nums.sort()
        n = len(nums)
        answer = []
        for i in range(n - 3):
            a = nums[i]
            if i and nums[i - 1] == a:
                continue
            if a + nums[i + 1] + nums[i + 2] + nums[i + 3] > target:
                break
            if a + nums[-1] + nums[-2] + nums[-3] < target:
                continue
            for j in range(i + 1, n - 2):
                b = nums[j]
                if j > i + 1 and nums[j - 1] == b:
                    continue
                remaining = target - a - b
                if nums[j + 1] + nums[j + 2] > remaining:
                    break
                if nums[-1] + nums[-2] < remaining:
                    continue
                lo, hi = j + 1, n - 1
                while lo < hi:
                    value = nums[lo] + nums[hi]
                    if value < remaining:
                        lo += 1
                    elif value > remaining:
                        hi -= 1
                    else:
                        x, y = nums[lo], nums[hi]
                        answer.append([a, b, x, y])
                        while lo < hi and nums[lo] == x:
                            lo += 1
                        while lo < hi and nums[hi] == y:
                            hi -= 1
        return answer
```

时间为 O(n³)，辅助空间为 O(n) 排序工作区，不含输出。

## 边界与验证

四个相等的数可以同时出现在结果中。去重只跳过同一层的相同选择，不能先对整个数组去重。

本地通过 2 组公开输入和 100 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

数组 · 双指针 · 排序

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
