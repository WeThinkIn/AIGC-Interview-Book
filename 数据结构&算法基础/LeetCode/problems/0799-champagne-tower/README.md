# 799. 香槟塔

[力扣中国站原题](https://leetcode.cn/problems/champagne-tower/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0701-0800.md)

给出倒入最顶层的香槟杯数，求香槟塔指定位置最终装满的比例。

## 逐层传递超过杯子容量的部分

数组表示每个杯子实际收到的总量。超过一杯的部分平分给下一层相邻的两个杯子。算到查询行后，把目标值截断到一。

## 为什么成立

每只杯子只会收到上一层至多两个直接父杯的溢出，逐层计算恰好累加了所有来源。r 为从零开始的目标行号。

## Python 3 实现

```python
class Solution:
    def champagneTower(self, poured, query_row, query_glass):
        if poured == 0:
            return 0.0
        row = [float(poured)]
        for i in range(query_row):
            nxt = [0.0] * (len(row) + 1)
            for j, value in enumerate(row):
                if value > 1:
                    flow = (value - 1) * 0.5
                    nxt[j] += flow
                    nxt[j + 1] += flow
            row = nxt
        return min(1.0, row[query_glass])
```

时间为 O((r+1)²)，辅助空间为 O(r+1)。

## 边界与验证

父杯先留下容量一，再平分剩余量。对尚未向下传递的杯子过早截断会丢失溢出的部分。

本地通过 3 组公开输入和 46 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

动态规划

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
