# 384. 打乱数组

[力扣中国站原题](https://leetcode.cn/problems/shuffle-an-array/) · 中等 · [主实现](solution.py) · [对照实现](alternative.py) · [同组题目](../../catalog/0301-0400.md)

本次实测优先选用[主实现](solution.py)。时间击败百分比更高，这一版的内存击败百分比较低。[本题判题记录](https://leetcode.cn/problems/shuffle-an-array/submissions/764046834/)已核对 8/8 个用例。运行时间 28 ms，击败 **34.58%**，内存 22.5 MB，击败 32.92%。 [查看同语言对比](../../官方判题.md)

支持恢复数组的初始顺序，也能返回每种排列等概率出现的随机结果。

## 保存初始顺序并在副本上做均匀洗牌

构造时保留一份原始顺序。每次操作先复制初始数组，需要打乱时调用标准库的 Fisher–Yates 洗牌。

## 为什么成立

从尾部向前依次确定每个位置。在还剩 k 个候选时等概率选择一个放入当前位置，因此任一指定排列的概率都是 1/n!。

## Python 3 实现

```python
from random import shuffle


class Solution:
    def __init__(self, nums):
        self.original = nums.copy()

    def reset(self):
        return self.original.copy()

    def shuffle(self):
        result = self.original.copy()
        shuffle(result)
        return result
```

时间为 每次 O(n)，辅助空间为 保存 O(n)，洗牌额外 O(1) 不计返回数组。

## 对照实现 · 从不可变初始序列中无放回抽样

保存一份不可变的原始顺序。重置时转换为新列表，打乱时按原长度做无放回抽样。

第一位从全部下标等概率选择，之后每位从尚未选中的下标等概率选择，任一排列的概率均为一除以 n 的阶乘。

时间为 每次 O(n)，辅助空间为 O(n)。对返回列表的改写不会影响保存的原始状态。

```python
from random import sample


class Solution:
    def __init__(self, nums):
        self.data = tuple(nums)

    def reset(self):
        return list(self.data)

    def shuffle(self):
        return sample(self.data, len(self.data))
```

## 边界与验证

恢复操作也要返回独立副本，否则调用方改动返回值后会破坏后面的重置结果。

本地通过 1 组公开输入和 46 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

设计 · 数组 · 数学 · 随机化

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
