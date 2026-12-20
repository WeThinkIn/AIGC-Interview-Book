# 77. 组合

[力扣中国站原题](https://leetcode.cn/problems/combinations/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0001-0100.md)

[本题判题记录](https://leetcode.cn/problems/combinations/submissions/764035433/)已核对 27/27 个用例。运行时间 37 ms，击败 **99.04%**，内存 60.3 MB，击败 34.48%。 [查看同语言对比](../../官方判题.md)

从 1 到 n 中选择 k 个不同整数，所有选择不区分顺序。

## 只枚举严格递增的下标序列

调用标准库 combinations 按下标递增顺序枚举长度为 k 的元组，逐个转成列表。底层以候选池和 k 个下标维护当前组合。

## 为什么成立

给每个无序组合排序，能得到唯一的严格递增序列。枚举这些序列恰好覆盖所有组合，转换每个结果需复制 k 项。

## Python 3 实现

```python
from itertools import combinations


class Solution:
    def combine(self, n: int, k: int) -> list[list[int]]:
        return [list(item) for item in combinations(range(1, n + 1), k)]
```

时间为 O(k·C(n,k))，辅助空间为 O(n+k)，不含输出。

## 边界与验证

k 等于 n 时也有一个结果。若要求手写，可用递归维护下一个可选下界，并在剩余候选不足时停止。

本地通过 2 组公开输入和 32 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

回溯

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
