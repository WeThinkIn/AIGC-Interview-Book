# 810. 黑板异或游戏

[力扣中国站原题](https://leetcode.cn/problems/chalkboard-xor-game/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0801-0900.md)

轮流移除数字，若操作使剩余异或和归零则输，判断先手能否获胜。

## 利用异或和与元素个数的奇偶性判胜

初始异或和为零时先手按规则获胜。非零时，只需看当前元素数是奇数还是偶数。

## 为什么成立

若有偶数个元素且总异或为非零的 x，不可能每个元素都等于 x，否则总异或是零。故总能删掉一个不等于 x 的值，留下异或非零的奇数局面。奇数方若不立即输，就只能交回非零偶数局面。如此持续到奇数方只剩一个元素。

## Python 3 实现

```python
from functools import reduce
from operator import xor


class Solution:
    def xorGame(self, nums):
        return len(nums) % 2 == 0 or reduce(xor, nums) == 0
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

题目规定轮到某人时异或和为零直接获胜，因此奇数长度也需先判断这一特例。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

位运算 · 脑筋急转弯 · 数组 · 数学

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
