# 167. 两数之和 II - 输入有序数组

[力扣中国站原题](https://leetcode.cn/problems/two-sum-ii-input-array-is-sorted/) · 中等 · [主实现](solution.py) · [对照实现](alternative.py) · [同组题目](../../catalog/0101-0200.md)

本次实测优先选用[对照实现](alternative.py)。时间击败百分比更高，这一版的内存击败百分比较低。[本题判题记录](https://leetcode.cn/problems/two-sum-ii-input-array-is-sorted/submissions/764041859/)已核对 26/26 个用例。运行时间 0 ms，击败 **100.00%**，内存 22.4 MB，击败 5.49%。 [查看同语言对比](../../官方判题.md)

在非递减数组中找到两个不同位置，它们的数值和等于目标。返回从一开始的两个下标。

## 利用升序条件从两端排除下标

将最小值与最大值相加。和偏小时移动左端，偏大时移动右端，命中目标时直接返回。

## 为什么成立

和偏小意味着左端与其他任何数配对都达不到目标，同理，和偏大时右端不可能参与可行答案。

## Python 3 实现

```python
class Solution:
    def twoSum(self, numbers, target):
        i, j = 0, len(numbers) - 1
        while i < j:
            total = numbers[i] + numbers[j]
            if total == target:
                return [i + 1, j + 1]
            if total < target:
                i += 1
            else:
                j -= 1
        return []
```

时间为 O(n)，辅助空间为 O(1)。

## 对照实现 · 二分跳过整段无效端点

和太大时，二分找到不超过当前左端所需补数的最右位置。和太小时，对左端做对称处理。

被右端跳过的数连最小的左值都无法相配，更大的左值同样无解。左端跳过的数即使配上右端最大值仍偏小，因此解始终留在区间里。

时间为 O(n log n) 最坏，单次跳跃 O(log n)，辅助空间为 O(1)。使用半开区间保证每轮至少排除一项。跨度很小时重复二分可能不如线性双指针。

```python
from bisect import bisect_left, bisect_right


class Solution:
    def twoSum(self, numbers, target):
        i, j = 0, len(numbers) - 1
        while i < j:
            gap = target - numbers[i]
            if gap == numbers[j]:
                return [i + 1, j + 1]
            if gap < numbers[j]:
                j = bisect_right(numbers, gap, i + 1, j) - 1
            else:
                i = bisect_left(numbers, target - numbers[j], i + 1, j)
        return []
```

## 边界与验证

双指针在数组内采用零基下标，两端命中后都要加一。相同的值也必须来自两个不同位置。

本地通过 3 组公开输入和 95 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

数组 · 双指针 · 二分查找

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
