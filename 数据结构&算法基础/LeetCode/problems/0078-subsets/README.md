# 78. 子集

[中国站原题](https://leetcode.cn/problems/subsets/) · 回溯 · 中等 · [主实现](solution.py) · [对照实现](alternative.py) · [题单](../../README.md)

本次实测优先选用[对照实现](alternative.py)。时间和内存两项均不低于另一版，至少一项更高。[本题判题记录](https://leetcode.cn/problems/subsets/submissions/764032251/)已核对 10/10 个用例。运行时间 0 ms，击败 **100.00%**，内存 19.2 MB，击败 52.67%。 [查看同语言对比](../../官方判题.md)

给定互不重复的整数，列出全部子集，包含空集。

## 每读一个元素就把已有子集扩充一份

初始只有空集。读到 x 时先固定现有结果数量，再为每个已有子集追加一份含 x 的新列表。旧子集原样保留。

## 为什么成立

任意子集按是否包含 x 可以唯一分为两类。原来的结果覆盖不含 x 的部分，追加操作一一覆盖含 x 的部分。所有结果总共存放 n·2ⁿ⁻¹ 个元素。

## Python 3

```python
class Solution:
    def subsets(self, nums):
        result = [[]]
        for x in nums:
            size = len(result)
            for i in range(size):
                result.append(result[i] + [x])
        return result
```

时间为 O(n·2ⁿ)，辅助空间为 O(1) 不含输出。

## 对照实现 · 按子集大小枚举组合

遍历要选取的元素个数，对每个大小使用组合迭代器，最后将元组转换成列表。

任一子集有唯一大小和唯一的递增下标序列，因此既无遗漏也无重复。

时间为 O(n·2ⁿ)，辅助空间为 O(n) 不含输出。零个元素的组合恰好产生一次空元组。总时间由所有子集的元素总数决定。

```python
from itertools import combinations


class Solution:
    def subsets(self, nums):
        return [
            list(p) for size in range(len(nums) + 1) for p in combinations(nums, size)
        ]
```

## 边界与验证

不能对正在不断增长的列表直接做无限制迭代。固定原长度可防止本轮新增的集合再次加入同一个 x。

本地已核对 2 组公开输入和 45 组补充用例。已核对力扣中国站的判题结果。 [核对记录](verification.json)

[上一题 · 全排列](../0046-permutations/README.md) · [下一题 · 电话号码的字母组合](../0017-letter-combinations-of-a-phone-number/README.md)
