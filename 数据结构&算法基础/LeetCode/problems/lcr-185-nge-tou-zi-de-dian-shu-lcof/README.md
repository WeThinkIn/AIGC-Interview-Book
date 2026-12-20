# LCR 185. 统计结果概率

[力扣中国站原题](https://leetcode.cn/problems/nge-tou-zi-de-dian-shu-lcof/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/LCR.md)

掷出指定数量的公平六面骰子，按点数和递增顺序给出各自概率。

## 用宽度六的滑动窗口计算点数分布

把每个骰子的点数先减一，使状态从零开始。新增一枚骰子后，每个新点数和的方案数等于上轮连续六个位置的总和，利用滑动窗口逐项更新。

## 为什么成立

最后一枚骰子有六种互斥结果，对应前一轮六种不同的剩余和。所有投掷序列等概率，最终将各和的整数方案数除以 6ⁿ 即可。

## Python 3 实现

```python
class Solution:
    def statisticsProbability(self, num):
        ways = [1]
        for _ in range(num):
            nxt = [0] * (len(ways) + 5)
            window = 0
            for j in range(len(nxt)):
                if j < len(ways):
                    window += ways[j]
                if j >= 6:
                    window -= ways[j - 6]
                nxt[j] = window
            ways = nxt
        total = 6**num
        return [v / total for v in ways]
```

时间为 O(n²)，辅助空间为 O(n)。

## 边界与验证

输出长度为 5n+1。中间只做整数运算，最终统一除法能减少浮点累计误差。

本地通过 1 组公开输入和 6 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数学 · 动态规划 · 概率与统计

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
