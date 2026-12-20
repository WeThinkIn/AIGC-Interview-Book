# 605. 种花问题

[力扣中国站原题](https://leetcode.cn/problems/can-place-flowers/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0601-0700.md)

[本题判题记录](https://leetcode.cn/problems/can-place-flowers/submissions/764149292/)已核对 130/130 个用例。运行时间 3 ms，击败 **96.47%**，内存 19.5 MB，击败 32.07%。 [查看同语言对比](../../官方判题.md)

判断不让两株花相邻的前提下能否再种下 n 株。

## 只访问左侧已经可用的候选位置

从左向右检查当前位置。若当前或下一处已有花，直接跳过已有花及它右边的一格。否则立即种下并跳两格。

## 为什么成立

每轮开始时当前位置的左邻一定没有花。两格都空时，把后续方案的第一株移到当前格不会挤占更右侧的位置，所以尽早种下是安全的。

## Python 3 实现

```python
class Solution:
    def canPlaceFlowers(self, flowerbed, n):
        i, m = 0, len(flowerbed)
        while i < m and n:
            if flowerbed[i]:
                i += 2
            elif i + 1 < m and flowerbed[i + 1]:
                i += 3
            else:
                n -= 1
                i += 2
        return n == 0
```

时间为 O(m)，m 为花坛长度，辅助空间为 O(1)。

## 边界与验证

不必修改原数组。最后一格没有右邻，n 为零时直接成功。

本地通过 2 组公开输入和 52 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

贪心 · 数组

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
