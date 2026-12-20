# LCP 06. 拿硬币

[力扣中国站原题](https://leetcode.cn/problems/na-ying-bi/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/LCP.md)

每次从同一堆拿走一枚或两枚硬币，求拿完所有硬币的最少次数。

## 按堆分别向上取整

一堆 c 枚先每次拿两枚，剩下一枚时再拿一次，所需次数为 c 除以二向上取整。各堆分别累计。

## 为什么成立

单次最多拿两枚，每堆的向上取整值是下界。尽量成对取出能达到每一堆的下界，操作不能跨堆，所以总和最优。

## Python 3 实现

```python
class Solution:
    def minCount(self, coins):
        return sum((c + 1) // 2 for c in coins)
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

两堆各剩一枚也需要两次，不能先汇总硬币再除以二。

本地通过 2 组公开输入和 75 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 数学

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
