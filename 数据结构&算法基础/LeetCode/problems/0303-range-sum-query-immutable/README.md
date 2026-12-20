# 303. 区域和检索 - 数组不可变

[力扣中国站原题](https://leetcode.cn/problems/range-sum-query-immutable/) · 简单 · [主实现](solution.py) · [对照实现](alternative.py) · [同组题目](../../catalog/0301-0400.md)

本次实测优先选用[对照实现](alternative.py)。时间和内存两项均不低于另一版，至少一项更高。[本题判题记录](https://leetcode.cn/problems/range-sum-query-immutable/submissions/764158970/)已核对 15/15 个用例。运行时间 3 ms，击败 **74.87%**，内存 22.3 MB，击败 64.62%。 [查看同语言对比](../../官方判题.md)

数组固定，支持任意闭区间的多次求和。

## 多存一个空前缀

保存前 i 个元素的和，首项留给空前缀。查询时从前 right+1 个元素之和中减去前 left 个元素之和。

## 为什么成立

被减数与减数在左端点之前的贡献完全相同，相减只留下闭区间内的值。

## Python 3 实现

```python
from itertools import accumulate


class NumArray:
    def __init__(self, nums):
        self.sums = list(accumulate(nums, initial=0))

    def sumRange(self, left, right):
        return self.sums[right + 1] - self.sums[left]
```

时间为 初始化 O(n)，查询 O(1)，辅助空间为 O(n)。

## 对照实现 · 把空前缀放到数组末尾

按原下标保存包含当前位置的前缀和，最后追加一个零。区间查询用右端前缀减去左端前一项。

左端大于零时两次查询分别覆盖到右端和左端之前，差值就是区间和。左端为零时，Python 的负一下标正好指向追加的空前缀。

时间为 构建 O(n)，查询 O(1)，辅助空间为 O(n)。这种写法依赖 Python 的负下标语义，移植到其他语言时应改回首部补零。

```python
from itertools import accumulate


class NumArray:
    def __init__(self, nums):
        self.sums = list(accumulate(nums))
        self.sums.append(0)

    def sumRange(self, left, right):
        return self.sums[right] - self.sums[left - 1]
```

## 边界与验证

右端点计入区间，因此要使用后一位前缀。左端点为零也无需分支。

本地通过 1 组公开输入和 75 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

设计 · 数组 · 前缀和

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
