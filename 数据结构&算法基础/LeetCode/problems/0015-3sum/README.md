# 15. 三数之和

[中国站原题](https://leetcode.cn/problems/3sum/) · 双指针 · 中等 · [主实现](solution.py) · [对照实现](alternative.py) · [题单](../../README.md)

本次实测优先选用[对照实现](alternative.py)。时间击败百分比更高，这一版的内存击败百分比较低。[本题判题记录](https://leetcode.cn/problems/3sum/submissions/764031404/)已核对 316/316 个用例。运行时间 89 ms，击败 **99.97%**，内存 23.6 MB，击败 5.01%。 [查看同语言对比](../../官方判题.md)

找出和为零的所有不同三元组，三个下标不能重复。

## 固定首项，再用左右指针消去候选

排序后枚举第一个值 a。另两个值从剩余区间的两端选取。总和偏小就跳过当前左值，偏大就跳过右值，恰好为零时记下并跳过两侧相同值。

## 为什么成立

由于区间有序，和偏小时换成更小的右值只会更小，所以当前左值不可能再产生答案。对称地可以排除右值。用可达最小和、最大和还可提前终止或跳过这一轮。

## Python 3

```python
class Solution:
    def threeSum(self, nums: list[int]) -> list[list[int]]:
        nums.sort()
        triples = []
        for i in range(len(nums) - 2):
            a = nums[i]
            if i and nums[i - 1] == a:
                continue
            if a + nums[i + 1] + nums[i + 2] > 0:
                break
            if a + nums[-1] + nums[-2] < 0:
                continue
            lo, hi = i + 1, len(nums) - 1
            while lo < hi:
                b, c = nums[lo], nums[hi]
                total = a + b + c
                if total == 0:
                    triples.append([a, b, c])
                if total <= 0:
                    while lo < hi and nums[lo] == b:
                        lo += 1
                if total >= 0:
                    while lo < hi and nums[hi] == c:
                        hi -= 1
        return triples
```

时间为 O(n²)，辅助空间为 O(n) 的排序工作区。

## 对照实现 · 按符号拆分，用不同数值配对

先统计频数，单独处理三个零和带一个零的三元组。其余答案恰有两个同号数。把正、负数各自的绝对值排序，只枚举不超过对侧最大值的同号数对，查表判断另一侧是否有两者的和。

按两个同号数的绝对值从小到大枚举，每个三元组仅归入一组。若两个数相同，再检查出现次数至少为二。

时间为 期望 O(n+u²)，辅助空间为 O(u)。u 为不同数值的个数。与排序双指针相比，这种写法会多建频数表和集合。重复值多时枚举量会明显减少。

```python
from collections import Counter
from bisect import bisect_right


class Solution:
    def threeSum(self, nums):
        freq = Counter(nums)
        out = []
        if freq[0] >= 3:
            out.append([0, 0, 0])
        positive = sorted(x for x in freq if x > 0)
        negative = sorted(-x for x in freq if x < 0)
        if not negative or not positive:
            return out
        if 0 in freq:
            out.extend([-x, 0, x] for x in positive if -x in freq)
        for side, other, sign in ((positive, negative, 1), (negative, positive, -1)):
            sums = set(other)
            limit = other[-1]
            for i, x in enumerate(side):
                if x + x > limit:
                    break
                if freq[sign * x] >= 2 and x + x in sums:
                    out.append([sign * x, sign * x, -sign * (x + x)])
                stop = bisect_right(side, limit - x, i + 1)
                for y in side[i + 1 : stop]:
                    if x + y in sums:
                        out.append([sign * x, sign * y, -sign * (x + y)])
        return out
```

## 边界与验证

要求按值去重。三个零可以构成一个答案，排序前去掉所有重复数字会漏解。代码会修改输入顺序。

本地已核对 3 组公开输入和 45 组补充用例。已核对力扣中国站的判题结果。 [核对记录](verification.json)

[上一题 · 盛最多水的容器](../0011-container-with-most-water/README.md) · [下一题 · 接雨水](../0042-trapping-rain-water/README.md)
