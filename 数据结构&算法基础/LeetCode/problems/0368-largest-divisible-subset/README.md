# 368. 最大整除子集

[力扣中国站原题](https://leetcode.cn/problems/largest-divisible-subset/) · 中等 · [主实现](solution.py) · [对照实现](alternative.py) · [同组题目](../../catalog/0301-0400.md)

本次实测优先选用[主实现](solution.py)。时间击败百分比更高，这一版的内存击败百分比较低。[本题判题记录](https://leetcode.cn/problems/largest-divisible-subset/submissions/764046032/)已核对 49/49 个用例。运行时间 187 ms，击败 **34.03%**，内存 19.3 MB，击败 59.69%。 [查看同语言对比](../../官方判题.md)

从互异正整数中选出尽量多的数，使任意两个数中一个都能整除另一个。

## 整除关系上的最长链与前驱记录

将数组升序排列。对每个数检查所有较小因子，用其中最长的链延长一位，并记下所选前驱。从最长链的末尾逆向恢复。

## 为什么成立

整除关系具有传递性，只要较小链的末项能整除当前数，链上所有数都能整除它。任一合法子集按升序排列也一定是这样的链。

## Python 3 实现

```python
class Solution:
    def largestDivisibleSubset(self, nums):
        nums.sort()
        n = len(nums)
        size = [1] * n
        prev = [-1] * n
        best = 0
        for i, x in enumerate(nums):
            for j in range(i):
                if size[j] >= size[i] and x % nums[j] == 0:
                    size[i] = size[j] + 1
                    prev[i] = j
            if size[i] > size[best]:
                best = i
        path = []
        while best >= 0:
            path.append(nums[best])
            best = prev[best]
        return path[::-1]
```

时间为 O(n²)，辅助空间为 O(n)。

## 对照实现 · 逆序寻找整除前驱并利用已知最长链提前停止

把元素从小到大排列，从相邻的较小元素开始向前找整除前驱。达到此前最长链长度加一时，直接确定当前状态。

整除关系具有传递性，任意合法子集排序后都形成一条链。任何以当前元素结尾的链，删去末项都不能长于此前的最优链，所以达到上界后不必再搜索。

时间为 O(n²)，辅助空间为 O(n)。仅有一个元素或没有可整除的数对时，返回单元素链。答案不唯一，可按从大到小的顺序输出。

```python
class Solution:
    def largestDivisibleSubset(self, nums):
        nums.sort()
        size = [1] * len(nums)
        prev = [-1] * len(nums)
        best = 0
        for i, x in enumerate(nums):
            for j in range(i - 1, -1, -1):
                if size[j] >= size[i] and x % nums[j] == 0:
                    size[i] = size[j] + 1
                    prev[i] = j
                    if size[i] > size[best]:
                        break
            if size[i] > size[best]:
                best = i
        out = []
        while best >= 0:
            out.append(nums[best])
            best = prev[best]
        return out
```

## 边界与验证

出现多个同长最优答案时保留任意一条即可。排序会改写数组。

本地通过 2 组公开输入和 75 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

数组 · 数学 · 动态规划 · 排序

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
