# 60. 排列序列

[力扣中国站原题](https://leetcode.cn/problems/permutation-sequence/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0001-0100.md)

[本题判题记录](https://leetcode.cn/problems/permutation-sequence/submissions/764034920/)已核对 200/200 个用例。运行时间 0 ms，击败 **100.00%**，内存 19.1 MB，击败 64.27%。 [查看同语言对比](../../官方判题.md)

按字典序排列 1 到 n 的所有排列，求第 k 个。

## 用阶乘块直接定位第 k 个排列

先把名次改成从 0 开始。还有 m 个数字时，每个可选首位对应 (m−1)! 种后缀。商给出应该选的数字下标，余数是该块中的新名次。

## 为什么成立

每个首位的排列块大小相同并按首位递增排列。取商选定唯一一块，再对剩余数字重复相同问题。列表删除中间元素需要移动后续项。

## Python 3 实现

```python
from math import factorial


class Solution:
    def getPermutation(self, n: int, k: int) -> str:
        digits = list("123456789"[:n])
        size = factorial(n)
        k -= 1
        result = []
        while digits:
            size //= len(digits)
            pos, k = divmod(k, size)
            result.append(digits.pop(pos))
        return "".join(result)
```

时间为 O(n²)，辅助空间为 O(n)。

## 边界与验证

k 是从 1 开始的。第一个排列的偏移应为 0，最后一个排列的偏移是 n!−1。

本地通过 3 组公开输入和 32 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

递归 · 数学

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
