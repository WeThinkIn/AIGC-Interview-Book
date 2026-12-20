# 398. 随机数索引

[力扣中国站原题](https://leetcode.cn/problems/random-pick-index/) · 中等 · [主实现](solution.py) · [对照实现](alternative.py) · [同组题目](../../catalog/0301-0400.md)

本次实测优先选用[对照实现](alternative.py)。时间和内存两项均不低于另一版，至少一项更高。[本题判题记录](https://leetcode.cn/problems/random-pick-index/submissions/764146739/)已核对 17/17 个用例。运行时间 35 ms，击败 **89.84%**，内存 25.2 MB，击败 96.88%。 [查看同语言对比](../../官方判题.md)

给定一个可能有重复元素的数组，每次等概率返回指定值的某个下标。

## 为每个目标值预先收集出现位置

按值建立倒排表，遍历时把当前位置追加到对应数组。查询只需在目标值所属的下标数组中均匀选一个。

## 为什么成立

每个满足条件的位置出现一次，其余位置都未进入目标数组。若目标值出现 k 次，每个合法下标的概率就是 1/k。

## Python 3 实现

```python
from random import choice


class Solution:
    def __init__(self, nums):
        self.positions = {}
        for i, v in enumerate(nums):
            self.positions.setdefault(v, []).append(i)

    def pick(self, target):
        return choice(self.positions[target])
```

时间为 预处理期望 O(n)，抽样期望 O(1)，辅助空间为 O(n)。

## 对照实现 · 仅在重复时分配下标列表

首次出现只记录整数下标，第二次出现再转成列表。查询时单个下标直接返回，多项才执行均匀抽样。

逐项追加后每个值记录的下标互不重复且没有遗漏。单项的唯一合法概率是 1，多项时每个下标有同等机会。

时间为 预处理期望 O(n)，查询期望 O(1)，辅助空间为 O(n)。零下标合法，需要和查不到的 None 区分。该写法在大量不同值只出现一次时能减少列表开销。

```python
from random import choice


class Solution:
    def __init__(self, nums):
        self.index = {}
        for i, x in enumerate(nums):
            group = self.index.get(x)
            if group is None:
                self.index[x] = i
            elif type(group) is int:
                self.index[x] = [group, i]
            else:
                group.append(i)

    def pick(self, target):
        group = self.index[target]
        return group if type(group) is int else choice(group)
```

## 边界与验证

题目保证目标存在。空间不足时可在每次查询时遍历数组，只对命中的位置做蓄水池抽样。

本地通过 1 组公开输入和 46 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

水塘抽样 · 哈希表 · 数学 · 随机化

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
