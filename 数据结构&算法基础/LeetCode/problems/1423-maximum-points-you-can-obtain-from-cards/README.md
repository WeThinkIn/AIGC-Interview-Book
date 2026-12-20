# 1423. 可获得的最大点数

[力扣中国站原题](https://leetcode.cn/problems/maximum-points-you-can-obtain-from-cards/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1401-1500.md)

每次只能从牌堆任一端取牌，求恰取 k 张的最高点数。

## 枚举右端取牌数量

从全取左端开始，逐次把左端最靠里的牌替换成右端下一张牌，跟踪最大总分。

## 为什么成立

无论操作如何穿插，最终所取都是一段前缀加一段后缀。右端数量从零到 k 覆盖了全部可能的组合。

## Python 3 实现

```python
class Solution:
    def maxScore(self, cardPoints, k):
        current = sum(cardPoints[i] for i in range(k))
        ans = current
        for j in range(1, k + 1):
            current += cardPoints[-j] - cardPoints[k - j]
            ans = max(ans, current)
        return ans
```

时间为 O(k)，辅助空间为 O(1)。

## 边界与验证

当 k 等于牌数时每次移入移出的牌相同，总分保持不变。

本地通过 3 组公开输入和 82 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 前缀和 · 滑动窗口

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
